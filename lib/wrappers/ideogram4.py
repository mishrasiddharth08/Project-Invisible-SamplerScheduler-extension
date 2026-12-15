"""Comfy Ideogram4Scheduler curve, fixed to the official 4.6 defaults.

Reference: Comfy-Org/ComfyUI comfy_extras/nodes_ideogram4.py,
ideogram4_sigmas. Independently expressed using PyTorch's quantile operations.
Bounded flow sigmas,
not a general-purpose VE schedule for unrelated diffusion architectures.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import warnings

_resolution = ContextVar('pi_ss_ideogram_resolution', default=None)


def set_resolution(width, height):
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError('Ideogram4Scheduler requires positive image dimensions')
    return _resolution.set((width, height))


def reset_resolution(token):
    _resolution.reset(token)


@contextmanager
def resolution_context(width, height):
    token = set_resolution(width, height)
    try:
        yield
    finally:
        reset_resolution(token)


def ideogram4_scheduler(n, sigma_min=None, sigma_max=None, device='cpu',
                       inner_model=None, width=None, height=None):
    """Return n+1 float32 bounded flow sigmas; final zero fully denoises.

    Explicit dimensions win over the captured current Forge request. Without
    either, use Comfy's 1024x1024 defaults and report that fallback. Sigma_min
    and sigma_max are intentionally unused: this model owns its logSNR limits.
    """
    import torch
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError('Ideogram4Scheduler needs a positive integer step count')
    if (width is None) != (height is None):
        raise ValueError('Supply both width and height to Ideogram4Scheduler')
    if width is None:
        size = _resolution.get()
        if size is None:
            warnings.warn('Ideogram4Scheduler: image size unavailable; using 1024x1024', RuntimeWarning, stacklevel=2)
            size = (1024, 1024)
        width, height = size
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError('Ideogram4Scheduler requires positive image dimensions')
    mean = 1.25 + .25 * math.log(width * height / (512 * 512))
    u = torch.linspace(0., 1., n + 1, dtype=torch.float64, device='cpu')
    t = 1. - torch.special.expit(mean + 2.25 * torch.special.ndtri(u))
    t = t.clamp(1. / (1. + math.exp(9.)), 1. / (1. + math.exp(-7.5)))
    sigmas = (1. - t).flip(0)
    sigmas[-1] = 0.
    return sigmas.to(device=device, dtype=torch.float32)
