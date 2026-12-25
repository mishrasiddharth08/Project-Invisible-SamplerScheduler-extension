from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_no_host import load_lib

load_lib()
from pi_samplerscheduler_lib.wrappers.schedulers import qwen21_scheduler, qwen21_shift


@pytest.mark.parametrize("n", [2, 8, 30, 40])
@pytest.mark.parametrize("size", [(512, 512), (1024, 1024), (1536, 2048), (1792, 2400)])
def test_qwen_schedule_matches_diffusers(n, size):
    from diffusers import FlowMatchEulerDiscreteScheduler

    w, h = size
    tokens = (w // 16) * (h // 16)
    mu = .5 + .4 * (tokens - 256) / 7936
    reference = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True,
        base_image_seq_len=256, max_image_seq_len=8192, base_shift=.5,
        max_shift=.9, shift_terminal=.02, time_shift_type="exponential")
    reference.set_timesteps(n, sigmas=np.linspace(1., 1. / n, n), mu=mu)
    linker = SimpleNamespace(_pi_qwen21_tokens=tokens)
    levels = qwen21_scheduler(n, inner_model=linker)
    torch.testing.assert_close(levels, reference.sigmas, atol=3e-7, rtol=1e-6)
    assert torch.equal(levels, qwen21_scheduler(n, width=h, height=w))
    assert torch.all(levels[1:] < levels[:-1])
    assert levels[0] == 1 and levels[-1] == 0
    assert qwen21_shift(tokens) == pytest.approx(mu)


def test_qwen_invalid_dimensions_and_single_step():
    with pytest.raises(ValueError):
        qwen21_scheduler(0)
    with pytest.raises(ValueError):
        qwen21_scheduler(4, width=512)
    with pytest.raises(ValueError):
        qwen21_scheduler(4, width=1, height=16)
    with pytest.warns(RuntimeWarning, match="1024x1024"):
        assert qwen21_scheduler(1).tolist() == [1., 0.]
