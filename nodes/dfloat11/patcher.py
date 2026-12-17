"""ModelPatcher for DF11 models.

Compressed linears have no persistent weight, so in-place LoRA patching is not
possible. Patches on those keys go through ComfyUI's native per-forward path
instead (LowVramPatch in m.weight_function, applied by comfy.ops.cast_bias_weight
to a copy of the freshly decoded weight). Patches on uncompressed tensors use the
normal in-place path, with backups.

Loading is all-or-nothing: the compressed model is small enough to sit fully
in VRAM. If ComfyUI asks for partial unloading we unload the whole model.
"""
import logging

import torch

import comfy.float
import comfy.lora
import comfy.memory_management
import comfy.model_management
import comfy.model_patcher
import comfy.utils
from comfy.model_patcher import LowVramPatch, wipe_lowvram_weight
from comfy.patcher_extension import CallbacksMP

log = logging.getLogger("zs.dfloat11")


class DF11LoraPatch(LowVramPatch):
    """Per-forward LoRA on a freshly decoded weight, computed exactly like
    ModelPatcher.patch_weight_to_device: math in lora_compute_dtype(device) (fp16 on
    this GPU), then the same rounding. The result is bit-identical to patching a
    BF16 model."""

    def __call__(self, weight):
        patches = self.prepared_patches if self.prepared_patches is not None else self.patches[self.key]
        temp = weight.to(comfy.model_management.lora_compute_dtype(weight.device), copy=True)
        out = comfy.lora.calculate_weight(patches, temp, self.key)
        return comfy.float.stochastic_rounding(out, weight.dtype, seed=comfy.utils.string_to_seed(self.key))


def _fast_lora_terms(patch_list):
    """[(up, down, coef)] if every patch is a plain LoRA (no DoRA/LoCon mid/reshape,
    offset, function or strength_model), else None. coef is built exactly the way
    comfy.weight_adapter.lora.LoRAAdapter.calculate_weight builds (strength * alpha)."""
    try:
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        return None
    terms = []
    for p in patch_list:
        strength, adapter, strength_model, offset, function = (tuple(p) + (None, None))[:5]
        if not isinstance(adapter, LoRAAdapter) or offset is not None or function is not None or strength_model != 1.0:
            return None
        up, down, alpha, mid, dora, reshape = adapter.weights[:6]
        if mid is not None or dora is not None or reshape is not None or up.dim() != 2 or down.dim() != 2:
            return None
        a = alpha / down.shape[0] if alpha is not None else 1.0
        terms.append((up, down, strength * a))
    return terms


def _make_merge(terms, device, dynamic, approx):
    """In-place LoRA merge applied to each freshly decoded bf16 weight view.

    approx: one fused addmm_ (fp32 accumulate, single rounding); fastest.
    otherwise: replays ComfyUI's own op sequence, so the result is bit-identical to a
    LoRA'd BF16 model in the same mode:
      dynamic VRAM: LowVramPatch -> intermediate bf16:  w += coef * (up @ down)
      classic:      fp16 copy (lora_compute_dtype), fp32 mm/scale, cast fp16, add, round to bf16
    """
    if approx:
        down = torch.cat([d.to(device, torch.float32) for _, d, _ in terms], dim=0)
        up = torch.cat([u.to(device, torch.float32) * float(c) for u, _, c in terms], dim=1)
        up, down = up.to(torch.bfloat16), down.to(torch.bfloat16)
        return lambda w: w.addmm_(up, down)
    if dynamic:
        t = [(u.to(device, torch.bfloat16), d.to(device, torch.bfloat16), c) for u, d, c in terms]

        def merge(w):
            for u, d, c in t:
                w += c * torch.mm(u.flatten(start_dim=1), d.flatten(start_dim=1)).reshape(w.shape)
        return merge
    tmp_dtype = comfy.model_management.lora_compute_dtype(device)
    t = [(u.to(device, torch.float32), d.to(device, torch.float32), c) for u, d, c in terms]

    def merge(w):
        tmp = w.to(tmp_dtype)
        for u, d, c in t:
            tmp += (c * torch.mm(u.flatten(start_dim=1), d.flatten(start_dim=1)).reshape(w.shape)).type(tmp_dtype)
        w.copy_(comfy.float.stochastic_rounding(tmp, torch.bfloat16, seed=0))
    return merge




def install_state_dict_view(base_model, runtime):
    """Make BaseModel.state_dict() also list the compressed `.weight` keys (as meta
    placeholders), so LoRA key mapping (comfy.lora.model_lora_keys_unet) and
    ModelPatcher.add_patches see them."""
    if getattr(base_model, "_df11_sd_view", False):
        return
    orig = base_model.state_dict
    extra = {f"diffusion_model.{k}": shp for k, shp in runtime.compressed_weight_shapes.items()}

    def state_dict(*args, **kwargs):
        sd = orig(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        for k, shp in extra.items():
            sd.setdefault(prefix + k, torch.empty(shp, dtype=torch.bfloat16, device="meta"))
        return sd

    base_model.state_dict = state_dict
    base_model._df11_sd_view = True


class DF11ModelPatcher(comfy.model_patcher.ModelPatcher):
    def _rt(self):
        return self.model.df11_runtime

    def _is_compressed(self, key):
        return key.startswith("diffusion_model.") and key[len("diffusion_model."):] in self._rt().compressed_weight_shapes

    def model_size(self):
        if self.size > 0:
            return self.size
        total = 0
        seen = set()
        for t in list(self.model.parameters()) + list(self.model.buffers()):
            if t is None or t.is_meta or id(t) in seen:
                continue
            seen.add(id(t))
            total += t.nbytes
        self.size = total + self._rt().buffer_bytes()
        return self.size

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        with self.use_ejected():
            self.unpatch_hooks()
            if device_to is not None and not full_load and 0 < lowvram_model_memory < self.model_size():
                log.warning("DF11: only %.0f MB of %.0f MB requested fit; loading fully anyway (no partial DF11 offload)",
                            lowvram_model_memory / 2**20, self.model_size() / 2**20)
            if device_to is not None:
                self.model.to(device_to)

            patch_counter = 0
            fast_counter = 0
            self._remove_side_hooks()
            mode = getattr(self.model, "df11_lora_mode", "fast")
            fast = mode in ("fast", "fastest")
            dtype = torch.bfloat16
            for key in list(self.patches.keys()):
                if self._is_compressed(key):
                    mod_path = key[:-len(".weight")]
                    m = self.model.get_submodule(mod_path)
                    terms = _fast_lora_terms(self.patches[key]) if fast and isinstance(m, torch.nn.Linear) else None
                    if terms is not None:
                        # fast: merged in place into the freshly decoded weight with one fused
                        # addmm_ (fp32 accumulate, single rounding) instead of ComfyUI's
                        # copy + mm + scale + cast + add chain
                        self._rt().lora_merge[m] = _make_merge(terms, device_to, comfy.memory_management.aimdo_enabled,
                                                               approx=(mode == "fastest"))
                        fast_counter += 1
                        continue
                    # match what a BF16 model gets in this ComfyUI: dynamic VRAM patches per
                    # forward in bf16 (plain LowVramPatch), classic loading patches in
                    # lora_compute_dtype (DF11LoraPatch)
                    cls = LowVramPatch if comfy.memory_management.aimdo_enabled else DF11LoraPatch
                    m.weight_function = [cls(key, self.patches)]
                    if not hasattr(m, "prev_comfy_cast_weights"):
                        m.prev_comfy_cast_weights = m.comfy_cast_weights
                    m.comfy_cast_weights = True
                    patch_counter += 1
                else:
                    self.patch_weight_to_device(key, device_to=device_to)

            for key, fns in self.weight_wrapper_patches.items():
                if self._is_compressed(key):
                    m = self.model.get_submodule(key[:-len(".weight")])
                    m.weight_function.extend(fns)

            if comfy.model_management.is_device_cuda(device_to):
                torch.cuda.synchronize()

            self.model.model_lowvram = False
            self.model.lowvram_patch_counter = patch_counter
            self.model.device = device_to
            self.model.model_loaded_weight_memory = self.model_size()
            self.model.model_offload_buffer_memory = 0
            self.model.current_weight_patches_uuid = self.patches_uuid
            log.info("DF11: loaded %.0f MB (compressed %.0f MB + decode buffers %.0f MB), LoRA: %d fast-merged, %d exact-merged",
                     self.model_size() / 2**20, self._rt().compressed_bytes() / 2**20,
                     self._rt().buffer_bytes() / 2**20, fast_counter, patch_counter)

            for callback in self.get_all_callbacks(CallbacksMP.ON_LOAD):
                callback(self, device_to, lowvram_model_memory, force_patch_weights, full_load)
            self.apply_hooks(self.forced_hooks, force_apply=True)

    def _remove_side_hooks(self):
        self._rt().lora_merge.clear()

    def _wipe_df11_functions(self):
        for b in self._rt().blocks:
            for m, _ in b.targets:
                wipe_lowvram_weight(m)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            self._wipe_df11_functions()
            self._remove_side_hooks()
            self.model.lowvram_patch_counter = 0
            if device_to is not None and not comfy.model_management.is_device_cuda(device_to):
                self._rt().release()
        super().unpatch_model(device_to, unpatch_weights)

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        freed = self.model.model_loaded_weight_memory
        if freed <= 0:
            return 0
        self.unpatch_model(device_to, unpatch_weights=True)
        log.info("DF11: unloaded whole model (%.0f MB) to make room", freed / 2**20)
        return freed

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        if self.model.model_loaded_weight_memory > 0 and self.model.current_weight_patches_uuid == self.patches_uuid \
                and not force_patch_weights:
            return 0
        before = self.model.model_loaded_weight_memory
        self.unpatch_model(self.offload_device, unpatch_weights=True)
        self.patch_model(device_to, lowvram_model_memory=0, load_weights=True, force_patch_weights=force_patch_weights)
        return self.model.model_loaded_weight_memory - before
