"""Unit tests for flow.py."""
from __future__ import annotations

import math

import torch

from kit_v1.train.flow import (interpolate, masked_mse,
                                  sample_t_logit_normal, velocity_target)


def test_interpolate_endpoints():
    """t=0 -> z=x (clean data); t=1 -> z=eps (pure noise)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 16, 5, generator=g)
    eps = torch.randn(4, 16, 5, generator=g)
    z0 = interpolate(x, eps, torch.zeros(4))
    z1 = interpolate(x, eps, torch.ones(4))
    assert torch.allclose(z0, x)
    assert torch.allclose(z1, eps)


def test_interpolate_broadcast_per_sample():
    """t broadcasts per sample: each sample uses its own t."""
    x = torch.zeros(2, 3, 5)
    eps = torch.ones(2, 3, 5)
    t = torch.tensor([0.25, 0.75])
    z = interpolate(x, eps, t)
    assert torch.allclose(z[0], torch.full((3, 5), 0.25))
    assert torch.allclose(z[1], torch.full((3, 5), 0.75))


def test_velocity_target_formula():
    """v_target = eps - x (velocity prediction)."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 8, 5, generator=g)
    eps = torch.randn(2, 8, 5, generator=g)
    assert torch.allclose(velocity_target(x, eps), eps - x)
    # consistency: dz/dt = eps - x is always the true derivative of the interpolation path
    t1, t2 = torch.full((2,), 0.3), torch.full((2,), 0.7)
    dz = interpolate(x, eps, t2) - interpolate(x, eps, t1)
    assert torch.allclose(dz, 0.4 * velocity_target(x, eps), atol=1e-6)


def test_sample_t_logit_normal_distribution():
    """logit-normal properties: mean ~0.5, open interval, high mass in the middle."""
    g = torch.Generator().manual_seed(42)
    t = sample_t_logit_normal(20000, generator=g)
    assert t.shape == (20000,) and t.dtype == torch.float32
    # sigmoid is symmetric -> mean is about 0.5
    assert abs(float(t.mean()) - 0.5) < 0.02
    # strictly inside the open interval (0,1) (clamped to [1e-5, 1-1e-5])
    assert float(t.min()) >= 1e-5 - 1e-9 and float(t.max()) <= 1 - 1e-5 + 1e-9
    assert torch.all(t > 0) and torch.all(t < 1)
    # most of the mass is in the middle: theoretical P(0.25<t<0.75) = P(|n|<logit(3)) ~= 0.728
    mid_frac = float(((t > 0.25) & (t < 0.75)).float().mean())
    assert mid_frac > 0.6


def test_masked_mse_mask_behavior():
    """Positions with mask=False do not enter the loss; value = mean over valid positions of the channel-mean SE."""
    v_pred = torch.zeros(1, 4, 5)
    v_target = torch.zeros(1, 4, 5)
    v_target[0, 0] = 2.0        # valid position: channel-mean SE = 4
    v_target[0, 2] = 100.0      # masked position with a huge error
    mask = torch.tensor([[True, True, False, False]])
    loss = masked_mse(v_pred, v_target, mask)
    # (4 + 0) / 2 = 2
    assert math.isclose(float(loss), 2.0, rel_tol=1e-6)
    # no matter how large the error at a masked position, it has no effect
    v_target[0, 3] = 1e6
    assert math.isclose(float(masked_mse(v_pred, v_target, mask)), 2.0,
                        rel_tol=1e-6)


def test_masked_mse_all_false_no_nan():
    """All-False mask: denominator clamped to min=1 -> loss is 0, no NaN."""
    g = torch.Generator().manual_seed(2)
    v_pred = torch.randn(2, 4, 5, generator=g)
    v_target = torch.randn(2, 4, 5, generator=g)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    loss = masked_mse(v_pred, v_target, mask)
    assert not torch.isnan(loss)
    assert float(loss) == 0.0


def test_masked_mse_fp32_output():
    """Low-precision inputs are still computed in fp32 and return fp32 (fp32 loss contract)."""
    v_pred = torch.randn(2, 4, 5).to(torch.bfloat16)
    v_target = torch.randn(2, 4, 5).to(torch.bfloat16)
    mask = torch.ones(2, 4, dtype=torch.bool)
    assert masked_mse(v_pred, v_target, mask).dtype == torch.float32
