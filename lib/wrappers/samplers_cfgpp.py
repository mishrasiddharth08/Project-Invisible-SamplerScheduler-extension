import torch
from tqdm.auto import trange

from k_diffusion.sampling import (
    default_noise_sampler,
    get_ancestral_step,
)


@torch.no_grad()
def sample_euler_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0., s_tmin=0., s_tmax=float('inf'), s_noise=1.):
    """Implements Algorithm 2 (Euler steps) from Karras et al. (2022)."""
    extra_args = {} if extra_args is None else extra_args
    model, extra_args = _capture_unconditional(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    if s_churn > 0.0:
        seed = (int(x[0,0,0,0].item()) * 1234567890) % 65536
        generator = torch.Generator(device='cpu').manual_seed(seed)
    else:
        generator = None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = min(s_churn / (len(sigmas) - 1), 2 ** 0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x.add_(eps * (sigma_hat ** 2 - sigmas[i] ** 2) ** 0.5)
        denoised = model(x, sigma_hat * s_in, **extra_args)
        d = model.last_noise_uncond

        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigma_hat, 'denoised': denoised})

        # Euler method
        x = denoised + d * sigmas[i+1]
    return x


class _Rescaler:
    def __init__(self, model, x, mode, **extra_args):
        self.model = model
        self.x = x
        self.mode = mode
        self.extra_args = extra_args
        self.init_latent, self.mask, self.nmask = model.init_latent, model.mask, model.nmask

    def __enter__(self):
        def resized(tensor):
            if tensor is None:
                return None
            data = tensor.unsqueeze(0) if tensor.ndim == 3 else tensor
            result = torch.nn.functional.interpolate(data, size=self.x.shape[-2:], mode=self.mode)
            return result.squeeze(0) if tensor.ndim == 3 else result

        # Finish every interpolation before changing the live denoiser.
        self.model.init_latent, self.model.mask, self.model.nmask = (
            resized(self.init_latent), resized(self.mask), resized(self.nmask)
        )
        return self

    def __exit__(self, type, value, traceback):
        self.model.init_latent, self.model.mask, self.model.nmask = self.init_latent, self.mask, self.nmask

@torch.no_grad()
def dy_sampling_step_cfgpp(x, model, sigma_hat, **extra_args):
    # Only the lower-right pixel of each complete 2x2 block is resampled.
    c = x[:, :, 1::2, 1::2].contiguous()
    if c.numel() == 0:
        return x
    with _Rescaler(model, c, 'nearest-exact', **extra_args) as rescaler:
        denoised = model(c, sigma_hat * c.new_ones([c.shape[0]]), **rescaler.extra_args)
    d = model.last_noise_uncond
    c = denoised + d * sigma_hat

    x = x.clone()
    x[:, :, 1::2, 1::2] = c
    return x

@torch.no_grad()
def smea_sampling_step_cfgpp(x, model, sigma_hat, **extra_args):
    m, n = x.shape[2], x.shape[3]
    x = torch.nn.functional.interpolate(input=x, scale_factor=(1.25, 1.25), mode='nearest-exact')
    with _Rescaler(model, x, 'nearest-exact', **extra_args) as rescaler:
        denoised = model(x, sigma_hat * x.new_ones([x.shape[0]]), **rescaler.extra_args)
    d = model.last_noise_uncond
    x = denoised + d * sigma_hat
    x = torch.nn.functional.interpolate(input=x, size=(m,n), mode='nearest-exact')
    return x


@torch.no_grad()
def sample_euler_dy_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0., s_tmin=0., s_tmax=float('inf'), s_noise=1.):
    """CFG++ version of Euler Dy by KoishiStar."""
    extra_args = {} if extra_args is None else extra_args
    model, extra_args = _capture_unconditional(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    if s_churn > 0.0:
        seed = (int(x[0,0,0,0].item()) * 1234567890) % 65536
        generator = torch.Generator(device='cpu').manual_seed(seed)
    else:
        generator = None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = min(s_churn / (len(sigmas) - 1), 2 ** 0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x .add_(eps * (sigma_hat ** 2 - sigmas[i] ** 2) ** 0.5)
        denoised = model(x, sigma_hat * s_in, **extra_args)
        d = model.last_noise_uncond

        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigma_hat, 'denoised': denoised})

        # Euler method
        x = denoised + d * sigmas[i+1]

        if sigmas[i + 1] > 0:
            if i // 2 == 1:
                x = dy_sampling_step_cfgpp(x, model, sigma_hat, **extra_args)        

    return x


@torch.no_grad()
def sample_euler_smea_dy_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0., s_tmin=0., s_tmax=float('inf'), s_noise=1.):
    """CFG++ version of Euler SMEA Dy by KoishiStar."""
    extra_args = {} if extra_args is None else extra_args
    model, extra_args = _capture_unconditional(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    if s_churn > 0.0:
        seed = (int(x[0,0,0,0].item()) * 1234567890) % 65536
        generator = torch.Generator(device='cpu').manual_seed(seed)
    else:
        generator = None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = min(s_churn / (len(sigmas) - 1), 2 ** 0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x.add_(eps * (sigma_hat ** 2 - sigmas[i] ** 2) ** 0.5)
        denoised = model(x, sigma_hat * s_in, **extra_args)
        d = model.last_noise_uncond

        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigma_hat, 'denoised': denoised})

        # Euler method
        x = denoised + d * sigmas[i+1]
        
        if sigmas[i + 1] > 0:
            if i + 1 // 2 == 1:     #   ??  this is i == 1; why not if i // 2 == 1 same as Euler Dy
                x = dy_sampling_step_cfgpp(x, model, sigma_hat, **extra_args)
            if i + 1 // 2 == 0:     #   ??  this is i == 0
                x = smea_sampling_step_cfgpp(x, model, sigma_hat, **extra_args)        
    return x


@torch.no_grad()
def sample_euler_ancestral_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1., s_noise=1., noise_sampler=None):
    """Ancestral sampling with Euler method steps."""
    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    model, extra_args = _capture_unconditional(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        d = model.last_noise_uncond

        sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i + 1], eta=eta)

        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigmas[i], 'denoised': denoised})

        # Euler method
        x = denoised + d * sigma_down
        if sigmas[i + 1] > 0:
            x = x + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up
    return x


def _capture_unconditional(model, extra_args):
    from backend.patcher.base import set_model_options_post_cfg_function
    class Capture:
        def __init__(self, real):
            self.real = real
        def __getattr__(self, name):
            return getattr(self.real, name)
        def __setattr__(self, name, value):
            if name in {"init_latent", "mask", "nmask"}:
                setattr(self.real, name, value)
            else:
                object.__setattr__(self, name, value)
        def __delattr__(self, name):
            if name in {"init_latent", "mask", "nmask"}:
                delattr(self.real, name)
            else:
                object.__delattr__(self, name)
        def __call__(self, *args, **kwargs):
            return self.real(*args, **kwargs)
    capture = Capture(model)
    def post_cfg(args):
        sigma = args["sigma"]
        sigma = sigma.reshape(sigma.shape + (1,) * (args["input"].ndim - sigma.ndim))
        uncond = args["uncond_denoised"]
        if uncond is None:
            uncond = args["cond_denoised"]
        capture.last_noise_uncond = (args["input"] - uncond) / sigma
        return args["denoised"]
    extra_args = dict(extra_args or {})
    options = dict(extra_args.get("model_options") or {})
    extra_args["model_options"] = set_model_options_post_cfg_function(options, post_cfg, True)
    return capture, extra_args
