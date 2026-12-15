import importlib.util
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
import sys
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pi_ss_curve_test', ROOT / 'lib/wrappers/ideogram4.py')
curve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curve)


@pytest.mark.parametrize('n,size', [(1,(256,256)), (4,(1024,1024)), (12,(3840,2160)), (20,(4096,4096))])
def test_matches_official_comfy_curve(n, size):
    import math
    u = torch.linspace(0, 1, n+1, dtype=torch.float64)
    mean = 1.25 + .25 * math.log(size[0]*size[1]/512**2)
    reference_time = (1-torch.special.expit(mean+2.25*torch.special.ndtri(u))).clamp(
        1/(1+math.exp(9)), 1/(1+math.exp(-7.5)))
    expected = (1-reference_time).flip(0)
    expected[-1] = 0
    actual = curve.ideogram4_scheduler(n, width=size[0], height=size[1])
    assert torch.equal(actual, expected.float())
    assert actual.dtype == torch.float32 and len(actual) == n+1
    assert torch.all(actual[:-1] > actual[1:])


def test_resolution_context_explicit_override_and_restoration():
    with curve.resolution_context(4096,4096):
        assert torch.equal(curve.ideogram4_scheduler(4), curve.ideogram4_scheduler(4,width=4096,height=4096))
        with curve.resolution_context(1024,1024):
            assert not torch.equal(curve.ideogram4_scheduler(4), curve.ideogram4_scheduler(4,width=4096,height=4096))
    with pytest.warns(RuntimeWarning, match='1024x1024'):
        default = curve.ideogram4_scheduler(4)
    assert torch.equal(default, curve.ideogram4_scheduler(4,width=1024,height=1024))
    with pytest.raises(ValueError): curve.ideogram4_scheduler(0)
    with pytest.raises(ValueError): curve.ideogram4_scheduler(4,width=1024)


def test_registry_aliases_stock_collision_and_exact_unload(monkeypatch):
    sys.path.insert(0,str(ROOT / 'tests'))
    from test_no_host import load_lib
    load_lib()
    from pi_samplerscheduler_lib import register
    from pi_samplerscheduler_lib.wrappers.schedulers import SCHEDULER_TABLE
    @dataclass
    class Scheduler:
        name: str
        label: str
        function: object
        aliases: object = None
        need_inner_model: bool = False
        default_rho: float = -1
    host = SimpleNamespace(schedulers=[], schedulers_map={})
    host.all_schedulers = host.schedulers
    monkeypatch.setattr(register,'can_register_schedulers',lambda: True)
    monkeypatch.setattr(register,'host',lambda: {'sd_schedulers':host,'Scheduler':Scheduler})
    denied = [name for name,*_ in SCHEDULER_TABLE if name!='ideogram4']
    assert register.register_schedulers(denied) == ['ideogram4']
    assert host.schedulers_map['Ideogram4Scheduler'] is host.schedulers_map['Ideogram 4.6 logit-normal']
    assert register.register_schedulers(denied) == []
    register.unregister_all()
    assert host.schedulers == [] and not host.schedulers_map
    stock = Scheduler('future_native','Ideogram4Scheduler',lambda: None)
    host.schedulers.append(stock)
    assert register.register_schedulers(denied) == []
    assert host.schedulers == [stock]
