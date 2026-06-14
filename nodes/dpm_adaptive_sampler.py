import torch
import comfy.samplers
import comfy.k_diffusion.sampling as k_diffusion_sampling
from tqdm import tqdm
from comfy.k_diffusion.sampling import DPMSolver
from nodes import common_ksampler


@torch.no_grad()
def _sample_dpm_adaptive_fixed(model, x, sigma_min, sigma_max, extra_args=None, callback=None, disable=None,
                                order=3, rtol=0.05, atol=0.0078, h_init=0.05, pcoeff=0., icoeff=1., dcoeff=0.,
                                accept_safety=0.81, eta=0., s_noise=1., noise_sampler=None, return_info=False):
    """DPM-Solver adaptive — uses torch.as_tensor() to avoid copy-from-tensor UserWarning."""
    if sigma_min <= 0 or sigma_max <= 0:
        raise ValueError('sigma_min and sigma_max must not be 0')
    with tqdm(disable=disable) as pbar:
        dpm_solver = DPMSolver(model, extra_args, eps_callback=pbar.update)
        if callback is not None:
            dpm_solver.info_callback = lambda info: callback({
                'sigma': dpm_solver.sigma(info['t']),
                'sigma_hat': dpm_solver.sigma(info['t_up']),
                **info
            })
        x, info = dpm_solver.dpm_solver_adaptive(
            x,
            dpm_solver.t(torch.as_tensor(sigma_max)),
            dpm_solver.t(torch.as_tensor(sigma_min)),
            order, rtol, atol, h_init, pcoeff, icoeff, dcoeff, accept_safety, eta, s_noise, noise_sampler
        )
    if return_info:
        return x, info
    return x


k_diffusion_sampling.sample_dpm_adaptive = _sample_dpm_adaptive_fixed


class KSamplerZS:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model":        ("MODEL",),
                "seed":         ("INT",   {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps":        ("INT",   {"default": 20, "min": 1, "max": 10000}),
                "cfg":          ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler":    (comfy.samplers.KSampler.SCHEDULERS,),
                "positive":     ("CONDITIONING",),
                "negative":     ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "denoise":      ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "zeuss194/sampling"

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0):
        return common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=denoise)


NODE_CLASS_MAPPINGS = {
    "KSamplerZS": KSamplerZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KSamplerZS": "KSampler (ZS)",
}
