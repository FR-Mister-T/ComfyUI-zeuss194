import os
import json
import io as pio
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from aiohttp import web
from server import PromptServer
import folder_paths
from comfy_api.latest import io
from comfy_api.latest._io import ControlAfterGenerate

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _list_images(folder: str) -> list[dict]:
    if not folder or not os.path.isdir(folder):
        return []
    result = []
    for name in sorted(os.listdir(folder)):
        if Path(name).suffix.lower() in IMAGE_EXTS:
            full = os.path.join(folder, name)
            result.append({"name": name, "full_path": full})
    return result


def _load_images_batch(paths: list[str]):
    """Load and stack images + masks. Resize to first image dimensions if needed."""
    imgs, masks = [], []
    for p in paths:
        if not os.path.isfile(p):
            continue
        try:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGBA")
            arr = np.array(img, dtype=np.float32) / 255.0
            imgs.append(torch.from_numpy(arr[:, :, :3]))
            masks.append(1.0 - torch.from_numpy(arr[:, :, 3]))
        except Exception:
            continue

    if not imgs:
        return torch.zeros(1, 64, 64, 3), torch.ones(1, 64, 64)

    h, w = imgs[0].shape[:2]
    out_imgs, out_masks = [], []
    for im, mk in zip(imgs, masks):
        if im.shape[0] != h or im.shape[1] != w:
            im = torch.nn.functional.interpolate(
                im.permute(2, 0, 1).unsqueeze(0), size=(h, w),
                mode="bilinear", align_corners=False
            ).squeeze(0).permute(1, 2, 0)
            mk = torch.nn.functional.interpolate(
                mk.unsqueeze(0).unsqueeze(0), size=(h, w),
                mode="bilinear", align_corners=False
            ).squeeze()
        out_imgs.append(im)
        out_masks.append(mk)

    return torch.stack(out_imgs), torch.stack(out_masks)


# ---------------------------------------------------------------------------
# Server routes
# ---------------------------------------------------------------------------

@PromptServer.instance.routes.get("/zeuss194/folder-images")
async def _route_folder_images(request):
    path = request.query.get("path", "").strip() or folder_paths.get_input_directory()
    if not os.path.isdir(path):
        return web.json_response({"error": "Not a directory"}, status=404)
    return web.json_response(_list_images(path))


@PromptServer.instance.routes.get("/zeuss194/image-thumb")
async def _route_image_thumb(request):
    path = request.query.get("path", "").strip()
    size = max(32, min(int(request.query.get("size", "120")), 512))
    if not path or not os.path.isfile(path):
        return web.Response(status=404)
    try:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        img.thumbnail((size, size), Image.LANCZOS)
        buf = pio.BytesIO()
        img.save(buf, "JPEG", quality=75)
        buf.seek(0)
        return web.Response(body=buf.read(), content_type="image/jpeg",
                            headers={"Cache-Control": "max-age=3600"})
    except Exception as e:
        return web.Response(status=500, text=str(e))


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class LoadImageFolderZS(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="zs LoadImageFolder",
            display_name="Load Image from Folder (ZS)",
            category="zeuss194/Image",
            description="Browse a folder via thumbnail gallery, select images, and output as batch or single with cycling index.",
            inputs=[
                io.String.Input(
                    "folder_path",
                    default="",
                    multiline=False,
                    tooltip="Folder to load images from. Leave blank to use ComfyUI input directory.",
                ),
                io.Combo.Input(
                    "mode",
                    options=["single", "series", "batch"],
                    default="single",
                    tooltip="single: pick one image. series: multi-select, one image per run via index (set index to increment). batch: all selected images at once.",
                ),
                io.Int.Input(
                    "index",
                    default=0,
                    min=0,
                    control_after_generate=ControlAfterGenerate.increment,
                    tooltip="Image index in single mode. Set to 'increment' to cycle through selection each run.",
                ),
                io.String.Input(
                    "selected_files",
                    default="[]",
                    multiline=False,
                    optional=True,
                    tooltip="JSON array of selected full paths — managed by the gallery widget.",
                ),
            ],
            outputs=[
                io.Image.Output("image"),
                io.Mask.Output("mask"),
                io.Int.Output("count"),
                io.String.Output("filename", tooltip="Filename of the active image (no extension). Use in SaveImage filename_prefix to preserve source filenames."),
            ],
        )

    @classmethod
    def validate_inputs(cls, **kwargs) -> bool:
        return True

    @classmethod
    def fingerprint_inputs(cls, folder_path="", mode="single", index=0, selected_files="[]"):
        try:
            selected = json.loads(selected_files) if selected_files else []
        except Exception:
            selected = []
        if not selected:
            return ""
        if mode in ("single", "series"):
            path = selected[index % len(selected)]
            return f"{path}:{index}:{os.path.getmtime(path) if os.path.isfile(path) else 0}"
        # batch
        return ":".join(
            str(os.path.getmtime(p)) if os.path.isfile(p) else "0"
            for p in selected
        )

    @classmethod
    def execute(cls, folder_path="", mode="single", index=0, selected_files="[]"):
        try:
            selected = json.loads(selected_files) if selected_files else []
        except Exception:
            selected = []

        if not selected:
            return io.NodeOutput(
                torch.zeros(1, 64, 64, 3),
                torch.ones(1, 64, 64),
                0,
                "",
            )

        count = len(selected)

        if mode in ("single", "series"):
            paths = [selected[index % count]]
        else:  # batch
            paths = selected

        images, masks = _load_images_batch(paths)
        filename = Path(paths[0]).stem
        return io.NodeOutput(images, masks, count, filename)


NODE_CLASS_MAPPINGS = {
    "zs LoadImageFolder": LoadImageFolderZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "zs LoadImageFolder": "Load Image from Folder (ZS)",
}
