import json
import numpy as np
from PIL import Image

# -------------------------------------------------------------------
# Model registry
# -------------------------------------------------------------------

_DEEPGHS_VARIANTS = {
    "deepghs/anime_aesthetic · caformer": {
        "repo":     "deepghs/anime_aesthetic",
        "subfolder": "caformer_s36_v0_ls0.2",
        "img_size": 384,
        "mean": (0.485, 0.456, 0.406),
        "std":  (0.229, 0.224, 0.225),
    },
    "deepghs/anime_aesthetic · swinv2": {
        "repo":     "deepghs/anime_aesthetic",
        "subfolder": "swinv2pv3_v0_448_ls0.2",
        "img_size": 448,
        "mean": (0.485, 0.456, 0.406),
        "std":  (0.229, 0.224, 0.225),
    },
    "deepghs/anime_aesthetic · swinv2-x": {
        "repo":     "deepghs/anime_aesthetic",
        "subfolder": "swinv2pv3_v0_448_ls0.2_x",
        "img_size": 448,
        "mean": (0.485, 0.456, 0.406),
        "std":  (0.229, 0.224, 0.225),
    },
}
_CAFE_KEY = "cafeai/cafe_aesthetic"
MODEL_CHOICES = list(_DEEPGHS_VARIANTS.keys()) + [_CAFE_KEY]

# deepghs 7-tier labels → caption tag
LABEL_TO_TAG = {
    "masterpiece": "masterpiece",
    "best":        "best quality",
    "great":       "high quality",
    "good":        "good quality",
    "normal":      "",
    "low":         "",
    "worst":       "",
    # cafeai binary labels
    "aesthetic":     "high quality",
    "not_aesthetic": "",
}

_model_cache: dict = {}

# -------------------------------------------------------------------
# Internal: load
# -------------------------------------------------------------------

def _load_deepghs(cfg: dict) -> dict:
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort

    onnx_path = hf_hub_download(cfg["repo"], "model.onnx", subfolder=cfg["subfolder"])
    meta_path  = hf_hub_download(cfg["repo"], "meta.json",  subfolder=cfg["subfolder"])
    with open(meta_path) as f:
        meta = json.load(f)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return {
        "type":     "deepghs",
        "sess":     sess,
        "labels":   meta["labels"],
        "img_size": cfg["img_size"],
        "mean":     cfg["mean"],
        "std":      cfg["std"],
    }


def _load_cafe() -> dict:
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    proc  = AutoImageProcessor.from_pretrained(_CAFE_KEY)
    model = AutoModelForImageClassification.from_pretrained(_CAFE_KEY)
    model.eval()
    return {"type": "cafe", "proc": proc, "model": model}


# -------------------------------------------------------------------
# Internal: inference
# -------------------------------------------------------------------

def _preprocess(pil_img: Image.Image, img_size: int, mean: tuple, std: tuple) -> np.ndarray:
    img = pil_img.convert("RGB").resize((img_size, img_size), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return arr.transpose(2, 0, 1)[np.newaxis]  # [1, 3, H, W]


def _infer_deepghs(bundle: dict, pil_img: Image.Image) -> tuple[str, float]:
    x = _preprocess(pil_img, bundle["img_size"], bundle["mean"], bundle["std"])
    logits = bundle["sess"].run(None, {"input": x})[0][0]  # [7]
    # manual softmax
    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    idx = int(np.argmax(probs))
    return bundle["labels"][idx], float(probs[idx])


def _infer_cafe(bundle: dict, pil_img: Image.Image) -> tuple[str, float]:
    import torch
    inputs = bundle["proc"](images=pil_img.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = bundle["model"](**inputs).logits[0]
    probs = torch.softmax(logits, dim=0)
    # label ordering from config: 0=not_aesthetic, 1=aesthetic
    ae_score = probs[1].item()
    if ae_score >= 0.5:
        return "aesthetic", ae_score
    return "not_aesthetic", 1.0 - ae_score


# -------------------------------------------------------------------
# Nodes
# -------------------------------------------------------------------

class AestheticModelLoaderZS:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": (MODEL_CHOICES,),
            }
        }

    RETURN_TYPES = ("AESTHETIC_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "zeuss194/aesthetic"
    DESCRIPTION = (
        "Download and cache an anime aesthetic scoring model. "
        "deepghs variants use ONNX (CPU). cafeai uses BEiT via transformers."
    )

    def load(self, model: str):
        if model not in _model_cache:
            if model in _DEEPGHS_VARIANTS:
                _model_cache[model] = _load_deepghs(_DEEPGHS_VARIANTS[model])
            else:
                _model_cache[model] = _load_cafe()
        return (_model_cache[model],)


class AestheticScorerZS:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("AESTHETIC_MODEL",),
            },
            "optional": {
                "min_score": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Confidence threshold. Below this, quality_tag is empty string.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("quality_tag", "label", "score")
    FUNCTION = "score"
    CATEGORY = "zeuss194/aesthetic"
    DESCRIPTION = (
        "Score an image and return a caption-ready quality tag. "
        "quality_tag is empty when score < min_score or label is normal/low/worst."
    )

    def score(self, image, model, min_score: float = 0.0):
        img_np = (image[0].cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)

        if model["type"] == "deepghs":
            label, conf = _infer_deepghs(model, pil_img)
        else:
            label, conf = _infer_cafe(model, pil_img)

        quality_tag = LABEL_TO_TAG.get(label, "") if conf >= min_score else ""
        return (quality_tag, label, round(conf, 4))


class TextConcatZS:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text_a": ("STRING", {"forceInput": True}),
                "text_b": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "separator": ("STRING", {"default": ", "}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "concat"
    CATEGORY = "zeuss194/text"
    DESCRIPTION = "Join two strings with a separator. Empty parts are skipped, so no leading or trailing separator."

    def concat(self, text_a: str, text_b: str, separator: str = ", ") -> tuple:
        parts = [p.strip() for p in (text_a, text_b) if p and p.strip()]
        return (separator.join(parts),)


# -------------------------------------------------------------------
# Registration
# -------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "zs AestheticModelLoader": AestheticModelLoaderZS,
    "zs AestheticScorer":      AestheticScorerZS,
    "zs TextConcat":           TextConcatZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "zs AestheticModelLoader": "Aesthetic Model Loader (ZS)",
    "zs AestheticScorer":      "Aesthetic Scorer (ZS)",
    "zs TextConcat":           "Text Concat (ZS)",
}
