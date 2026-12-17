import folder_paths
from comfy_api.latest import io

from . import hip_backend


def _df11_files():
    from .loader import is_df11_file
    out = []
    for name in folder_paths.get_filename_list("diffusion_models"):
        p = folder_paths.get_full_path("diffusion_models", name)
        if p and is_df11_file(p):
            out.append(name)
    return out or ["<no DF11 files in diffusion_models>"]


class DFloat11LoaderZS(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="zs DFloat11Loader",
            display_name="DFloat11 Loader (ZS, ROCm)",
            category="zeuss194/Loaders",
            description="Load a ComfyUI-native DFloat11 (lossless ~70% BF16) diffusion model and decode it on the GPU "
                        "with a HIP kernel. Supports Qwen-Image 2.1, Fibo 2.0, Anima (Krea 2 detection only).",
            inputs=[
                io.Combo.Input("model_name", options=_df11_files()),
                io.Boolean.Input("decode_ahead", default=False,
                                 tooltip="Decode the next block on a second HIP stream while the current one computes. "
                                         "Costs one extra block-sized BF16 buffer of VRAM. Measured no gain on RX 7600 XT "
                                         "(the GPU is already saturated), so off by default."),
                io.Combo.Input("lora_mode", options=["fast", "fastest", "exact"], default="fast",
                               tooltip="How LoRAs are merged into each freshly decoded weight every step. "
                                       "fast: in place, replaying ComfyUI's own LoRA math, so output is bit-identical to "
                                       "BF16+LoRA. fastest: one fused addmm per layer (fp32 accumulate, single rounding); "
                                       "equivalent quality, not bit-identical. exact: ComfyUI's generic per-forward patch "
                                       "path (slowest; DoRA/LoKr/LoHa always use it)."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model_name, decode_ahead=False, lora_mode="fast"):
        if not hip_backend.is_available():
            raise RuntimeError("DFloat11 Loader (ZS) needs a ROCm build of PyTorch with a visible GPU")
        from .loader import load_df11_model
        path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        return io.NodeOutput(load_df11_model(path, decode_ahead=decode_ahead, lora_mode=lora_mode))


def _bf16_files():
    from .loader import is_df11_file
    out = [n for n in folder_paths.get_filename_list("diffusion_models")
           if n.endswith(".safetensors") and not is_df11_file(folder_paths.get_full_path("diffusion_models", n) or "")]
    return out or ["<no safetensors in diffusion_models>"]


class DFloat11CompressZS(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .formats import ARCHS
        return io.Schema(
            node_id="zs DFloat11Compress",
            display_name="DFloat11 Compress (ZS)",
            category="zeuss194/Loaders",
            description="Losslessly compress a BF16 diffusion model to DFloat11 (CPU encode in a subprocess, "
                        "optional bit-exact GPU verification). Writes <name>-DF11.safetensors next to the source.",
            is_output_node=True,
            inputs=[
                io.Combo.Input("bf16_model", options=_bf16_files()),
                io.Combo.Input("arch", options=["auto"] + list(ARCHS), default="auto"),
                io.Int.Input("workers", default=2, min=1, max=16,
                             tooltip="Parallel encode processes. Each needs ~3 GB RAM on 7B-class blocks; "
                                     "the subprocess shares ComfyUI's cgroup memory cap."),
                io.Boolean.Input("verify", default=True,
                                 tooltip="Decode every block on the GPU and compare bit-for-bit with the source. "
                                         "Unloads ComfyUI's models first to make room."),
                io.Boolean.Input("overwrite", default=False),
            ],
            outputs=[io.String.Output("result")],
        )

    @classmethod
    def execute(cls, bf16_model, arch="auto", workers=2, verify=True, overwrite=False):
        import os
        import subprocess
        import sys
        import logging
        import comfy.model_management as mm
        log = logging.getLogger("zs.dfloat11")
        src = folder_paths.get_full_path_or_raise("diffusion_models", bf16_model)
        dst = os.path.splitext(src)[0] + "-DF11.safetensors"
        if os.path.exists(dst) and not overwrite:
            raise FileExistsError(f"{os.path.basename(dst)} already exists (enable overwrite)")
        if verify:
            mm.unload_all_models()
            mm.soft_empty_cache()
        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "df11_compress.py")
        cmd = [sys.executable, tool, src, "-o", dst, "--workers", str(workers)]
        if arch != "auto":
            cmd += ["--arch", arch]
        if verify:
            cmd.append("--verify")
        log.info("DF11 compress: %s", " ".join(cmd))
        lines = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            for line in proc.stdout:
                line = line.rstrip()
                lines.append(line)
                log.info("DF11 compress | %s", line)
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"DF11 compression failed (exit {rc}):\n" + "\n".join(lines[-15:]))
        summary = "\n".join(l for l in lines if l.startswith(("arch ", "done ", "verify")))
        return io.NodeOutput(f"{dst}\n{summary}", ui={"text": [f"{os.path.basename(dst)}\n{summary}"]})


NODE_CLASS_MAPPINGS = {
    "zs DFloat11Loader": DFloat11LoaderZS,
    "zs DFloat11Compress": DFloat11CompressZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "zs DFloat11Loader": "DFloat11 Loader (ZS, ROCm)",
    "zs DFloat11Compress": "DFloat11 Compress (ZS)",
}
