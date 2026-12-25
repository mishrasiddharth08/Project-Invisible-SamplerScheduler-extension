"""Targeted assertions. Run in its own Forge Python process with --cpu."""
import runpy
from unittest.mock import patch

from forge_matrix import (
    Model, NS, base, create, register, sd_samplers, sd_schedulers, shared, torch,
)
from modules import sd_samplers_common as common
from k_diffusion import sampling
from pi_samplerscheduler_lib.wrappers import (
    comfy_ported, dpmpp_sharp, extra_samplers, ideogram4, res_solver, samplers_cfgpp,
)


def check_registry():
    baseline = list(sd_samplers.all_samplers)
    sched_map = sd_schedulers.schedulers_map
    sched_map["external-key"] = sd_schedulers.schedulers[0]
    old = sched_map.copy()
    register.register_schedulers()
    assert sched_map["external-key"] is old["external-key"]
    register.unregister_all()
    assert sched_map == old and sched_map is sd_schedulers.schedulers_map
    del sched_map["external-key"]
    cand = next(c for c in register.sampler_candidates() if c.label == "SEEDS 2")
    other = type(baseline[0])("Other", baseline[0].constructor, ["sEEdS 2"], {})
    with patch.object(register, "sampler_candidates", return_value=[cand]):
        sd_samplers.add_sampler(other)
        assert not register.register_samplers()
        assert sd_samplers.samplers_map["seeds 2"] == "Other"
        sd_samplers.all_samplers.remove(other)
        sd_samplers.all_samplers_map.pop("Other")
        sd_samplers.set_samplers()
        params = register.host()["sampler_extra_params"]
        before = params.copy()
        with patch.object(sd_samplers, "set_samplers", side_effect=ValueError("injected refresh error")):
            assert not register.register_samplers()
        assert sd_samplers.all_samplers == baseline and params == before
        assert cand.label not in sd_samplers.all_samplers_map
        register.unregister_all()
    register.register_samplers()
    runner = create("SEEDS 2", Model("epsilon"))
    p = NS(rng=None, eta=None, s_churn=0, s_tmin=0, s_tmax=0, s_noise=.42, extra_generation_params={})
    with patch.object(sampling, "torch", sampling.torch), patch.dict(shared.opts.data, s_noise=.42):
        assert runner.initialize(p)["s_noise"] == .42
    register.unregister_all()
    assert sd_samplers.all_samplers == baseline


def check_masks():
    x = torch.arange(35.).reshape(1, 1, 5, 7)
    class MaskModel:
        init_latent = x
        mask = x[0]
        nmask = x
        last_noise_uncond = 0

        def __call__(self, latent, sigma, **kw):
            assert self.init_latent.shape == self.nmask.shape == latent.shape
            assert self.mask.shape == latent.shape[1:]
            return latent + 1

    m = MaskModel()
    wanted = x.clone()
    wanted[:, :, 1::2, 1::2] += 1
    assert torch.equal(samplers_cfgpp.dy_sampling_step_cfgpp(x, m, torch.tensor(1.)), wanted)
    assert m.init_latent is x and m.nmask is x and m.mask is MaskModel.mask
    m.nmask = torch.ones(7)
    try:
        with samplers_cfgpp._Rescaler(m, x[..., :2, :3], "nearest-exact"):
            raise AssertionError("expected invalid mask to fail")
    except (ValueError, RuntimeError):
        assert m.init_latent is x and m.mask is MaskModel.mask


def check_numerics():
    x = torch.ones(1, 4, 7, 9)
    levels = torch.tensor([2., 1., 0.])
    def sigma_field(x, sigma, **kw):
        return torch.ones_like(x) * sigma.reshape(-1, 1, 1, 1)
    for sigmas in (levels, levels[1:], torch.tensor([2., 2., 1., 0.])):
        events = []
        y = res_solver.sample_res_solver(sigma_field, x, sigmas, disable=True, callback=events.append)
        assert torch.equal(y, x) and torch.equal(events[-1]["denoised"], y)
        assert [e["i"] for e in events] == list(range(len(events)))
        assert events[-1]["sigma"].item() == 1.
    draws = []
    def noise(a, b):
        draws.append((float(a), float(b)))
        return torch.zeros_like(x)
    res_solver.sample_res_solver(sigma_field, x, levels, disable=True, noise_sampler=noise)
    assert not draws
    result = res_solver.sample_res_solver(sigma_field, x, levels, disable=True, ita=[0., .5], noise_sampler=noise)
    assert draws == [(1., 0.)] and torch.all(result == 1.5)
    m = Model("epsilon")
    rng = torch.random.get_rng_state()
    comfy_ported.sample_heunpp2(m, x, levels, disable=True)
    assert torch.equal(rng, torch.random.get_rng_state())
    for fn in (comfy_ported.sample_ipndm, comfy_ported.sample_ipndm_v, comfy_ported.sample_deis):
        events = []
        res = fn(m, x, levels, max_order=1, callback=events.append, disable=True)
        torch.testing.assert_close(events[1]["x"], .6 * x)
        torch.testing.assert_close(res, .18 * x)
    for h in (0., 1e-28, .05):
        try:
            comfy_ported.sample_dpm_adaptive(lambda a, *args: a * float("nan"), x, .01, 2.,
                                              h_init=h, disable=True)
        except (RuntimeError, ValueError) as exc:
            assert "adaptive" in str(exc) or "h_init" in str(exc)
        else:
            raise AssertionError("invalid adaptive step accepted")
    for fn in (dpmpp_sharp.sample_dpmpp_2m_sharp, dpmpp_sharp.sample_dpmpp_2m_sde_gpu_sharp):
        a = fn(m, x, levels, extra_args={"seed": 123}, disable=True)
        b = fn(m, x, torch.tensor([2., 1., 1., 0.]), extra_args={"seed": 123}, disable=True)
        torch.testing.assert_close(a, b)
    for fn in (extra_samplers.sample_seeds_2, extra_samplers.sample_seeds_3, extra_samplers.sample_sa_solver):
        torch.manual_seed(1)
        a = fn(m, x, levels, extra_args={"seed": 123}, disable=True)
        torch.manual_seed(2)
        b = fn(m, x, levels, extra_args={"seed": 123}, disable=True)
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def check_res4lyf():
    from pi_samplerscheduler_lib.wrappers import res4lyf_bridge
    _, rk = res4lyf_bridge._load()
    from pi_samplerscheduler_lib.wrappers.res4lyf.beta.rk_noise_sampler_beta import RK_NoiseSampler

    stub = NS(sigma_min=torch.tensor(.02), model=NS())
    source = torch.tensor([1., .02005, 0.])
    levels, _ = RK_NoiseSampler.prepare_sigmas(stub, source, None, 1., 0, "standard")
    assert levels[-2] == stub.sigma_min and source[-2] != stub.sigma_min
    m = Model("epsilon")
    m.p = NS(seeds=[137])
    x = torch.ones(1, 4, 7, 9)
    with patch.object(rk, "sample_rk_beta", return_value=x) as sample:
        bridge = res4lyf_bridge.build_wrapper("res_2m")
        bridge(m, x, levels)
        assert sample.call_args.kwargs["noise_seed"] == 137
        bridge(m, x, levels, extra_args={"seed": 0})
        assert sample.call_args.kwargs["noise_seed"] == 0


def check_hooks():
    script = runpy.run_path(str(base / "scripts/pi_ideogram_scheduler_resolution.py"))["Script"]()
    p = NS(width=512, height=512, hr_upscale_to_x=1024, hr_upscale_to_y=1024)
    script.process(p)
    for hires in (False, True, False):
        p.is_hr_pass = hires
        script.process_before_every_sampling(p)
        side = 1024 if hires else 512
        torch.testing.assert_close(ideogram4.ideogram4_scheduler(8),
                                   ideogram4.ideogram4_scheduler(8, width=side, height=side))
    script.postprocess(p, None)
    assert ideogram4._resolution.get() is None
    guard = runpy.run_path(str(base / "scripts/pi_sampling_cancel_guard.py"))
    original = common.Sampler.launch_sampling
    guard["install"]()
    try:
        assert common.Sampler.launch_sampling is not original
        state = NS(current_latent=torch.ones(1))
        def cancel():
            raise common.InterruptedException()
        sampler = NS(model_wrap_cfg=NS(), config=NS(total_steps=lambda n: n))
        with patch.object(shared, "state", state), patch.object(common, "state", state):
            assert common.Sampler.launch_sampling(sampler, 5, cancel) is None
    finally:
        guard["uninstall"]()
    assert common.Sampler.launch_sampling is original


if __name__ == "__main__":
    for check in (check_registry, check_masks, check_numerics, check_res4lyf, check_hooks):
        check()
        print("PASS", check.__name__)
