"""Exercise Forge's real sampler factory and schedule lookup on CPU.

Run with PI_FORGE_ROOT set, using Forge's Python and the --cpu argument.
PI_MATRIX_OUTPUT optionally saves a JSON coverage matrix. No model downloads.
"""
import hashlib
import importlib.util
import inspect
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

root = Path(os.environ["PI_FORGE_ROOT"])
sys.path[:0] = [str(root), str(root / "modules_forge/packages")]
from modules import shared, options, shared_options

shared.options_templates = shared_options.options_templates
shared.opts = options.Options(shared_options.options_templates, shared_options.restricted_opts)
from modules import processing, sd_samplers, sd_samplers_kdiffusion as kd, sd_schedulers

base = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pi_samplerscheduler_lib", base / "lib/__init__.py")
lib = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lib
spec.loader.exec_module(lib)
from pi_samplerscheduler_lib import register
from pi_samplerscheduler_lib.wrappers import ideogram4, schedulers


class Model:
    is_sdxl = False
    calls = 0
    init_latent = mask = nmask = None

    def __init__(self, pred):
        lo, hi = (.001, .999) if pred == "const" else (.0292, 14.61)
        self.predictor = p = NS(
            prediction_type=pred, sigma_min=torch.tensor(lo), sigma_max=torch.tensor(hi),
            sigmas=torch.linspace(lo, hi, 1000), percent_to_sigma=lambda t: torch.tensor(1 - t),
            sigma=lambda t: t, timestep=lambda t: t, noise_scale=1., _pi_qwen21_tokens=4096,
        )
        unet = NS(model_options={}, model=NS(predictor=p))
        self.inner_model = NS(predictor=p, inner_model=NS(device=torch.device("cpu"), forge_objects=NS(unet=unet)))

    def __call__(self, x, sigma, **kwargs):
        self.calls += 1
        den = x / (1 + sigma.reshape(-1, 1, 1, 1)) * .6
        for hook in kwargs.get("model_options", {}).get("sampler_post_cfg_function", []):
            den = hook(dict(denoised=den, uncond_denoised=den * .8, cond_denoised=den,
                            uncond=True, cond=True, input=x, sigma=sigma))
        return den


def create(label, model):
    # Substitute only the checkpoint linker. Keep Forge's real constructor,
    # options, callable resolution, label lookup and get_sigmas implementation.
    with patch.object(kd.CFGDenoiserKDiffusion, "inner_model", model.predictor):
        runner = sd_samplers.create_sampler(label, model)
    assert runner.config.name == label
    return runner


def run(label, prediction, n, scheduler=None, dtype=torch.float32, batch=1):
    seed = 14341
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = Model(prediction)
    p = model.predictor
    runner = create(label, model)
    x = torch.randn(batch, 4, 7, 9, dtype=dtype)
    if scheduler:
        request = NS(scheduler=scheduler.label, is_hr_pass=False,
                     sampler_noise_scheduler_override=None, extra_generation_params={})
        with ideogram4.resolution_context(1024, 1024):
            levels = runner.get_sigmas(request, n)
        assert len(levels) == n + 1 and levels[-1] == 0
        assert torch.all(levels[:-1] > levels[1:])
    else:
        levels = torch.cat([torch.linspace(p.sigma_max.item(), p.sigma_min.item(), n), torch.zeros(1)])
    events = []
    extra = {"seed": seed}
    kwargs = dict(extra_args=extra, callback=lambda d: events.append(int(d["i"])), disable=True)
    params = inspect.signature(runner.func).parameters
    if "sigmas" in params:
        kwargs["sigmas"] = levels
    else:
        # DPM fast/adaptive take endpoints, just as in Forge txt2img.
        kwargs.update(sigma_min=p.sigma_min.item(), sigma_max=p.sigma_max.item())
        if "n" in params:
            kwargs["n"] = n
    if runner.config.options.get("solver_type"):
        kwargs["solver_type"] = runner.config.options["solver_type"]
    result = runner.func(model, x.clone(), **kwargs)
    assert result.shape == x.shape and result.dtype == x.dtype and result.device == x.device
    assert torch.isfinite(result).all(), "nonfinite latent"
    assert extra == {"seed": seed}, "modified caller options"
    if label in register._TWO_STAGE or label in {"SEEDS 3", "Heun++2", "AB3", "Euler Dy CFG++", "Euler SMEA Dy CFG++"}:
        assert model.calls == runner.config.total_steps(n), (model.calls, runner.config.total_steps(n))
    return dict(digest=hashlib.sha256(result.float().contiguous().numpy().tobytes()).hexdigest()[:16],
                calls=model.calls, callbacks=len(events), uses_curve="sigmas" in params)


def main():
    torch.set_num_threads(1)
    labels = register.register_samplers()
    names = register.register_schedulers()
    assert labels and names and not register.report()["refused"], register.report()
    schedules = [sd_schedulers.schedulers_map[k] for k in names]
    assert {s.name for s in schedules} == {row[0] for row in schedulers.SCHEDULER_TABLE}
    cases = [(8, s, torch.float32, 1) for s in schedules]
    cases += [(n, None, torch.float32, 1) for n in (1, 2, 5, 20)]
    cases += [(5, None, dt, 2) for dt in (torch.float16, torch.bfloat16, torch.float32)]
    rows = []
    try:
        for n, sch, dt, batch in cases:
            for pred in ("epsilon", "const"):
                for label in labels:
                    row = dict(label=label, prediction=pred, steps=n, schedule=sch.name if sch else "linear",
                               dtype=str(dt), batch=batch)
                    try:
                        row.update(run(label, pred, n, sch, dt, batch))
                        if n == 5 and batch == 1:
                            row["repeat"] = run(label, pred, n) == {k: row[k] for k in ("digest", "calls", "callbacks", "uses_curve")}
                            assert row["repeat"], "same seed produced a different result"
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__} {exc}"
                    rows.append(row)
            print("Checked", len(rows), "cases", flush=True)
    finally:
        register.unregister_all()
    if os.getenv("PI_MATRIX_OUTPUT"):
        Path(os.environ["PI_MATRIX_OUTPUT"]).write_text(json.dumps(rows, indent=2), encoding="utf8")
    errors = [row for row in rows if "error" in row]
    print(len(labels), "samplers,", len(names), "schedulers,", len(rows), "cases,",
          sum(row.get("repeat", False) for row in rows), "repeats,", len(errors), "failures")
    assert not errors, errors[:5]


if __name__ == "__main__":
    main()
