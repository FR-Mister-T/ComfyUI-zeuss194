import os
import json
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import folder_paths
from comfy.cli_args import args


class SaveImageZS:
    def __init__(self):
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save."}),
                "filename_prefix": ("STRING", {"default": "ComfyUI", "tooltip": "Prefix for saved files. Supports %date:yyyy-MM-dd% and similar tokens."}),
                "output_folder": ("STRING", {"default": "output", "tooltip": "Absolute path or relative subfolder name inside the ComfyUI output directory."}),
            },
            "optional": {
                "caption": ("STRING", {"forceInput": True, "tooltip": "Caption text to save alongside each image. Accepts a single string or a list (one entry per image in the batch)."}),
                "caption_file_extension": ("STRING", {"default": ".txt", "tooltip": "Extension for caption sidecar files."}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename",)
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "zeuss194/Image"
    DESCRIPTION = "Save images with optional per-image caption sidecars. Handles batch caption lists correctly."

    def save_images(self, images, output_folder, filename_prefix="ComfyUI",
                    prompt=None, extra_pnginfo=None,
                    caption=None, caption_file_extension=".txt"):

        filename_prefix += self.prefix_append

        if os.path.isabs(output_folder):
            os.makedirs(output_folder, exist_ok=True)
            full_output_folder = output_folder
            _, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
                filename_prefix, output_folder, images[0].shape[1], images[0].shape[0])
        else:
            self.output_dir = folder_paths.get_output_directory()
            full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
                filename_prefix, self.output_dir, images[0].shape[1], images[0].shape[0])

        results = []
        last_file = None

        for batch_number, image in enumerate(images):
            img = Image.fromarray(
                np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
            )

            metadata = None
            if not args.disable_metadata:
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for k, v in extra_pnginfo.items():
                        metadata.add_text(k, json.dumps(v))

            base_name = f"{filename.replace('%batch_num%', str(batch_number))}_{counter:05}_"
            file = base_name + ".png"
            img.save(os.path.join(full_output_folder, file),
                     pnginfo=metadata, compress_level=self.compress_level)
            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
            last_file = file

            # Write caption sidecar — handles str, list[str], or None
            if caption is not None:
                if isinstance(caption, (list, tuple)):
                    cap_text = str(caption[batch_number]) if batch_number < len(caption) else ""
                else:
                    cap_text = str(caption)

                txt_path = os.path.join(full_output_folder, base_name + caption_file_extension)
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(cap_text)

            counter += 1

        return (last_file,)


NODE_CLASS_MAPPINGS = {
    "zs SaveImage": SaveImageZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "zs SaveImage": "Save Image (ZS)",
}
