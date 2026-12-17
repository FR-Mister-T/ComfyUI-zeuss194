"""Per-architecture interop data for ComfyUI-native DF11 files.

These describe the ComfyUI-native DF11 layout used by the files published at
huggingface.co/mingyi456:
  * which modules are compressed blocks (regex fullmatch on module path);
  * the ORDER of the sub-linears inside each block. The order defines
    split_positions, so it must match the file exactly. runtime.attach()
    checks every block's per-split element counts against the module shapes;
  * a few meta-shape hints, so comfy.sd.model_detection recognises the model
    before the compressed weights exist.

Entries are (name, required). Optional names are included only when the
submodule exists. Fibo2 uses that: only a few of its layers have cross-attention.
An empty tuple means the matched module is itself the Linear/Embedding.
"""
import torch

_meta = lambda *shape: torch.empty(shape, device="meta")  # noqa: E731

ARCHS = {
    "QwenImage21": {
        "signature": ["txt_in.text_norm.weight", "modulation.1.sign_mantissa", "img_in.weight", "proj_out.weight"],
        "patterns": {
            r"modulation\.1": (),
            r"transformer_blocks\.\d+": (
                "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                "img_mlp.gate_up", "img_mlp.out",
            ),
        },
        "hints": {
            "modulation.1.weight": (16384, 4096),
            "transformer_blocks.0.img_mlp.gate_up.weight": (24576, 4096),
        },
    },
    "Fibo2": {
        "signature": ["perceiver.latent_queries", "layers.0.sign_mantissa"],
        "patterns": {
            r"noise_refiner\.\d+": (
                "attention.qkv", "attention.out", "feed_forward.w13", "feed_forward.w2", "adaLN_modulation.0",
            ),
            r"perceiver\.layers\.\d+": (
                "cross_attention.to_q", "cross_attention.to_kv", "cross_attention.to_out",
                "self_attention.to_q", "self_attention.to_kv", "self_attention.to_out",
                "ffn.w13", "ffn.w2",
            ),
            r"layers\.\d+": (
                "attention.qkv", "attention.out", "feed_forward.w13", "feed_forward.w2", "adaLN_modulation.0",
                ("cross_attention.to_q", False), ("cross_attention.to_kv", False), ("cross_attention.to_out", False),
            ),
        },
        "hints": {
            "layers.0.feed_forward.w13.weight": (19456, 3584),
            "layers.0.attention.qkv.weight": None,
        },
    },
    "Anima": {
        "signature": ["llm_adapter.blocks.0.sign_mantissa"],
        "patterns": {
            r"t_embedder\.1": ("linear_1", "linear_2"),
            r"blocks\.\d+": (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj",
                "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj",
                "mlp.layer1", "mlp.layer2",
                "adaln_modulation_self_attn.1", "adaln_modulation_self_attn.2",
                "adaln_modulation_cross_attn.1", "adaln_modulation_cross_attn.2",
                "adaln_modulation_mlp.1", "adaln_modulation_mlp.2",
            ),
            r"llm_adapter\.embed": (),
            r"llm_adapter\.blocks\.\d+": (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.o_proj",
                "mlp.0", "mlp.2",
            ),
        },
        "hints": {
            "llm_adapter.blocks.0.cross_attn.q_proj.weight": None,
            "blocks.0.mlp.layer1.weight": None,
        },
    },
    "Krea2": {
        "signature": ["txtfusion.projector.weight", "blocks.0.sign_mantissa"],
        "patterns": {
            r"blocks\.\d+": ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"),
            r"tmlp": ("0", "2"),
            r"txtfusion\.layerwise_blocks\.\d+": ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"),
            r"txtfusion\.refiner_blocks\.\d+": ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"),
            r"txtmlp": ("1", "3"),
            r"tproj": ("1",),
        },
        "hints": {
            "blocks.0.attn.wq.weight": (6144, 6144),
            "blocks.0.attn.wk.weight": (1536, 6144),
        },
    },
}


def detect_arch(keys):
    keys = set(keys)
    for name, spec in ARCHS.items():
        if all(k in keys for k in spec["signature"]):
            return name
    return None


def hint_tensors(arch):
    out = {}
    for k, shape in ARCHS[arch]["hints"].items():
        out[k] = None if shape is None else _meta(*shape)
    return out


def normalize_names(names):
    """-> list of (name, required)"""
    return [(n, True) if isinstance(n, str) else (n[0], bool(n[1])) for n in names]
