"""Capture only request dimensions; no generation UI or sampler mutation."""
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

        def postprocess(self, p, processed, *args):
            token = getattr(p, '_pi_ss_ideogram_resolution_token', None)
            if token is not None:
                _curve().reset_resolution(token)
                del p._pi_ss_ideogram_resolution_token
