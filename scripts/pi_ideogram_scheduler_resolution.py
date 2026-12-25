"""Capture request dimensions for the Ideogram and Qwen schedules."""
import importlib.util
from pathlib import Path
import sys


def _curve():
    alias = 'pi_samplerscheduler_lib'
    if alias not in sys.modules:
        directory = Path(__file__).resolve().parents[1] / 'lib'
        spec = importlib.util.spec_from_file_location(alias, directory / '__init__.py',
                    submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    from pi_samplerscheduler_lib.wrappers import ideogram4
    return ideogram4


try:
    from modules import scripts
except ImportError:
    scripts = None

if scripts is not None:
    class Script(scripts.Script):
        def title(self):
            return 'Ideogram scheduler resolution'

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process(self, p, *args):
            p._pi_ss_ideogram_resolution_token = _curve().set_resolution(p.width, p.height)

        def process_before_every_sampling(self, p, *args, **kwargs):
            name = getattr(p, 'hr_scheduler' if getattr(p, 'is_hr_pass', False) else 'scheduler', None)
            if hasattr(p, '_pi_ss_ideogram_resolution_token'):
                hires = getattr(p, 'is_hr_pass', False)
                width = (getattr(p, 'hr_upscale_to_x', None) if hires else None) or p.width
                height = (getattr(p, 'hr_upscale_to_y', None) if hires else None) or p.height
                _curve().set_resolution(width, height)
            if name not in ('Qwen 2.1 Dynamic', 'qwen21_dynamic', 'qwen_image_2_1_dynamic'):
                return
            from modules import sd_schedulers
            from pi_samplerscheduler_lib.wrappers.schedulers import qwen21_scheduler, qwen21_shift
            if getattr(sd_schedulers.schedulers_map.get(name), 'function', None) is not qwen21_scheduler:
                return
            # The linker belongs to a single sampler. Never set state on the shared model.
            linker = getattr(getattr(p, 'sampler', None), 'model_wrap', None)
            latent = kwargs.get('x')
            if linker is None or latent is None or getattr(p, 'sampler_noise_scheduler_override', None):
                return
            tokens = int(latent.shape[-2]) * int(latent.shape[-1])
            linker._pi_qwen21_tokens = tokens
            # Keep the Refiner extension's separate opt-in metadata untouched.
            prefix = 'Hires ' if getattr(p, 'is_hr_pass', False) else ''
            p.extra_generation_params[prefix + 'Qwen 2.1 schedule shift'] = round(qwen21_shift(tokens), 5)

        def postprocess(self, p, processed, *args):
            token = getattr(p, '_pi_ss_ideogram_resolution_token', None)
            if token is not None:
                _curve().reset_resolution(token)
                del p._pi_ss_ideogram_resolution_token
