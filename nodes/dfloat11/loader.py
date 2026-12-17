"""Build a ComfyUI model from a ComfyUI-native DF11 single-file checkpoint."""
import json
import logging
import os
import struct

import torch

import comfy.model_detection
import comfy.model_management
import comfy.ops
import comfy.utils

from .formats import ARCHS, detect_arch, hint_tensors
from .patcher import DF11ModelPatcher, install_state_dict_view
from .runtime import DF11Runtime, is_df11_key

log = logging.getLogger("zs.dfloat11")

_probe_cache = {}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 64 * 2**20:
            raise ValueError("implausible safetensors header")
        return json.loads(f.read(n))


def is_df11_file(path):
    try:
        st = os.stat(path)
    except OSError:
        return False
    key = (path, st.st_mtime, st.st_size)
    hit = _probe_cache.get(key)
    if hit is None:
        try:
            hit = path.endswith(".safetensors") and any(k.endswith(".encoded_exponent") for k in read_header(path))
        except Exception:
            hit = False
        _probe_cache[key] = hit
    return hit


class DF11Ops(comfy.ops.disable_weight_init):
    """Linear weights start on `meta`, so nothing is allocated for the compressed
    weights. Uncompressed ones are assigned straight from the checkpoint."""
    class Linear(comfy.ops.disable_weight_init.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Linear.__init__(self, in_features, out_features, bias, device="meta", dtype=dtype)

        def _load_from_state_dict(self, *args, **kwargs):
            return torch.nn.Linear._load_from_state_dict(self, *args, **kwargs)


def load_df11_model(path, decode_ahead=True, lora_mode="fast"):
    sd = comfy.utils.load_torch_file(path)
    if not any(k.endswith(".encoded_exponent") for k in sd):
        raise ValueError(f"{os.path.basename(path)} is not a DFloat11 checkpoint")

    cfg = None
    try:
        meta = read_header(path).get("__metadata__") or {}
        if "dfloat11_config" in meta:
            cfg = json.loads(meta["dfloat11_config"])
    except Exception as e:
        log.warning("DF11: unreadable metadata (%s), falling back to detection", e)

    arch = (cfg or {}).get("arch") or detect_arch(sd.keys())
    if arch is None:
        raise ValueError(f"{os.path.basename(path)}: unsupported DF11 architecture (known: {', '.join(ARCHS)})")

    df = {k: v for k, v in sd.items() if is_df11_key(k)}
    plain = {k: v for k, v in sd.items() if not is_df11_key(k)}

    detect_sd = dict(sd)
    block_subs = None
    if cfg and "shapes" in cfg and "blocks" in cfg:
        # our own files: exact shapes and per-block layout, no hints needed
        for k, shp in cfg["shapes"].items():
            detect_sd[k] = torch.empty(shp, device="meta")
        block_subs = {b: [w[len(b) + 1:-len(".weight")] if w != b + ".weight" else "" for w in info["weights"]]
                      for b, info in cfg["blocks"].items()}
    else:
        detect_sd.update(hint_tensors(arch))
    model_config = comfy.model_detection.model_config_from_unet(detect_sd, "")
    if model_config is None:
        raise ValueError(f"ComfyUI could not detect the model type of {os.path.basename(path)} (DF11 arch {arch})")
    detected = type(model_config).__name__
    if detected != arch:
        log.warning("DF11: file signature says %s but ComfyUI detected %s", arch, detected)
    del detect_sd

    model_config.set_inference_dtype(torch.bfloat16, None)
    model_config.custom_operations = DF11Ops
    model = model_config.get_model(plain, "")
    dm = model.diffusion_model

    missing, unexpected = dm.load_state_dict(plain, strict=False, assign=True)
    runtime = DF11Runtime(decode_ahead=decode_ahead)
    runtime.attach(dm, ARCHS[arch]["patterns"] if arch in ARCHS else {}, df, block_subs=block_subs)
    compressed = set(runtime.compressed_weight_shapes)
    missing = [k for k in missing if k not in compressed]
    if unexpected:
        log.warning("DF11: unexpected keys: %s", unexpected[:20])
    if missing:
        raise ValueError(f"DF11: weights missing from checkpoint: {missing[:20]}")
    still_meta = [n for n, p in dm.named_parameters() if p.is_meta]
    if still_meta:
        raise ValueError(f"DF11: parameters left uninitialised: {still_meta[:20]}")
    dm.requires_grad_(False)
    del sd, plain, df

    model.df11_runtime = runtime
    model.df11_lora_mode = lora_mode
    model.df11_side_handles = []
    install_state_dict_view(model, runtime)

    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    model.to(offload_device)
    patcher = DF11ModelPatcher(model, load_device=load_device, offload_device=offload_device)
    log.info("DF11: %s (%s) ready, %d blocks, %.2f GB resident incl. decode buffers, decode_ahead=%s",
             os.path.basename(path), detected, len(runtime.blocks), patcher.model_size() / 1e9, decode_ahead)
    return patcher
