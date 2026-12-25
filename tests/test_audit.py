"""Numerical and settings regressions that need no running Forge server."""
from types import SimpleNamespace

import pytest
import torch

from test_no_host import load_lib

lib = load_lib()
from pi_samplerscheduler_lib import comfy_sync
from pi_samplerscheduler_lib.wrappers import schedulers as curves


@pytest.mark.parametrize("bounds", [(.001, .999), (.002, .95), (.029, 14.61)])
@pytest.mark.parametrize("n", [1, 2, 8, 20, 100, 150])
def test_strict_curves(bounds, n):
    lo, hi = bounds
    inner = SimpleNamespace(sigmas=torch.linspace(lo, hi, 1000), _pi_qwen21_tokens=4096)
    for key, _, fn, needs_model, *_ in curves.SCHEDULER_TABLE:
        kwargs = {"inner_model": inner} if needs_model else {}
        if key == "ideogram4":
            kwargs.update(width=1024, height=1024)
        levels = fn(n, lo, hi, device="cpu", **kwargs)
        assert len(levels) == n + 1 and levels[-1] == 0, key
        assert torch.isfinite(levels).all() and torch.all(levels[:-1] > levels[1:]), key


def test_single_step_list_and_formula(monkeypatch):
    monkeypatch.setattr(curves, "_custom_expression", lambda: "[1, .5, 0]")
    assert curves.custom_scheduler(1, .02, 3., "cpu").tolist() == [3., 0.]
    monkeypatch.setattr(curves, "_custom_expression", lambda: "m+(M-m)*pow(1-x, 2)")
    torch.testing.assert_close(curves.custom_scheduler(3, .02, 3., "cpu"), torch.tensor([3., .765, .02, 0.]))


@pytest.mark.parametrize("text", ["[3,-1,0]", "[3,4,0]", "[3,3,1]", "[NaN,0]", "M", "1e999",
                                  "'1'", "pow(10, 10000)", "10**10000", "x" * 2001])
def test_invalid_custom_uses_linear(monkeypatch, text):
    monkeypatch.setattr(curves, "_custom_expression", lambda: text)
    expected = torch.cat((torch.linspace(3., .02, 6), torch.zeros(1)))
    torch.testing.assert_close(curves.custom_scheduler(6, .02, 3., "cpu"), expected)


def test_large_qwen_stretch():
    levels = curves.qwen21_scheduler(20, width=16384, height=16384)
    assert torch.isfinite(levels).all() and (levels[:-1] > levels[1:]).all()
    assert levels[-2].item() == pytest.approx(.02)


@pytest.mark.parametrize("sync", [{"enabled": "false"}, {"enabled": 1}, {"enabled": True, "interval_hours": "?"},
                                  {"enabled": True, "network_timeout_seconds": -1}, ["yes"]])
def test_bad_sync_stays_offline(monkeypatch, sync):
    monkeypatch.setattr(comfy_sync, "_get", lambda *args: pytest.fail("network attempt"))
    assert not comfy_sync.run({"comfy_sync": sync})["ran"]


def test_malformed_settings_preserved(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(lib, "CONFIG_PATH", str(path))
    path.write_text("{", encoding="utf8")
    cfg = lib.load_config()
    assert not comfy_sync.should_check(cfg)
    assert not lib.save_config(cfg)
    assert path.read_text(encoding="utf8") == "{"
    path.write_text('{"denylist":{"samplers":[{},null,"Euler A2"]}}', encoding="utf8")
    assert lib.load_config()["denylist"]["samplers"] == ["Euler A2"]
