"""Image Cap Megapixels: downscale only when an image is above a pixel budget, keep it otherwise.

Either way the output sides are a multiple of `multiple_of` (16 for MOSS-Image / Flux2 latents),
so the reference, the empty latent and any tile split/merge all agree on the exact size.
"""
import math

import comfy.utils

METHODS = ["lanczos", "area", "bicubic", "bilinear", "nearest-exact"]


class ImageCapMegapixels:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "max_megapixels": ("FLOAT", {"default": 1.5, "min": 0.05, "max": 64.0, "step": 0.05,
                                             "tooltip": "Images above this many megapixels are downscaled to it; smaller images keep their resolution."}),
                "multiple_of": ("INT", {"default": 16, "min": 1, "max": 256, "step": 1,
                                        "tooltip": "Both output sides are a multiple of this (16 for MOSS-Image / Flux2)."}),
                "downscale_method": (METHODS, {"default": "lanczos"}),
                "snap_small": (["crop", "resize"], {"default": "crop",
                                                     "tooltip": "For images under the cap: 'crop' trims the few edge pixels needed to reach the multiple (pixels stay 1:1); 'resize' stretches by those few pixels instead."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "BOOLEAN")
    RETURN_NAMES = ("image", "width", "height", "downscaled")
    FUNCTION = "cap"
    CATEGORY = "zeuss194/image"
    DESCRIPTION = "Downscale to max_megapixels only when the image is bigger, keep the original resolution otherwise; sides snapped to multiple_of."

    def cap(self, image, max_megapixels, multiple_of, downscale_method, snap_small):
        _, h, w, _ = image.shape
        m = max(1, int(multiple_of))
        budget = max_megapixels * 1_000_000

        def floor_m(v):
            return max(m, (int(v) // m) * m)

        if w * h > budget:
            scale = math.sqrt(budget / (w * h))
            nw, nh = floor_m(w * scale), floor_m(h * scale)  # floor keeps the result at or under the budget
            out = comfy.utils.common_upscale(image.movedim(-1, 1), nw, nh, downscale_method, "disabled").movedim(1, -1)
            return (out, nw, nh, True)

        nw, nh = floor_m(w), floor_m(h)
        if (nw, nh) == (w, h):
            return (image, w, h, False)
        if snap_small == "crop":
            x0, y0 = (w - nw) // 2, (h - nh) // 2
            return (image[:, y0:y0 + nh, x0:x0 + nw, :], nw, nh, False)
        out = comfy.utils.common_upscale(image.movedim(-1, 1), nw, nh, downscale_method, "disabled").movedim(1, -1)
        return (out, nw, nh, False)


NODE_CLASS_MAPPINGS = {"ImageCapMegapixels_zs": ImageCapMegapixels}
NODE_DISPLAY_NAME_MAPPINGS = {"ImageCapMegapixels_zs": "Image Cap Megapixels (downscale only)"}
