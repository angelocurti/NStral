"""The adapted encoder starts from Timestral's own features, and its additions behave as documented."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WEIGHTS = ROOT / "weights" / "Timestral-5M"

from tsp.backbone import TimestralEncoder  # noqa: E402
from tsp.model import PhysEncoder  # noqa: E402

pytestmark = pytest.mark.skipif(not (WEIGHTS / "model.safetensors").exists(), reason="no weights")


def x(b=2, c=3, t=512, seed=0):
    return torch.randn(b, c, t, generator=torch.Generator().manual_seed(seed)).cumsum(-1) * 0.3 + 7


@torch.no_grad()
def test_starts_as_timestral_on_repeated_samples():
    """Without the level, tokens and blocks equal the released model reading every sample twice in its window stream."""
    net = PhysEncoder.from_timestral(WEIGHTS, depth=4, loops=3, level=False).eval()
    ours, _ = net.states(x())
    released, _ = TimestralEncoder.from_pretrained(WEIGHTS, depth=4)(x().repeat_interleave(2, -1), window=True, blocks=(4,))
    assert torch.allclose(ours, released[4], atol=2e-2, rtol=2e-3), (ours - released[4]).abs().max()


@torch.no_grad()
def test_level_is_seen():
    """Two recordings that differ only in offset and gain get different embeddings with the level, equal ones without."""
    a = x()
    for level in (True, False):
        net = PhysEncoder.from_timestral(WEIGHTS, depth=2, level=level).eval()
        gap = (net(a) - net(a * 3 + 50)).abs().max().item()
        assert (gap > 1e-2) if level else (gap < 1e-2), (level, gap)


@torch.no_grad()
def test_a_token_of_its_own_keeps_the_level_out_of_the_patches():
    """level_on = own: offset and gain reach the last part of the embedding only, also with missing patches."""
    net = PhysEncoder.from_timestral(WEIGHTS, depth=4, level_on="own", widths=(96, 96, 64)).eval()
    net.calibrate(x(seed=1))
    a = x()
    a[1, 2, 100:200] = float("nan")
    gap = (net(a) - net(a * 3 + 50)).abs().amax((0, 1))
    assert gap[:192].max() < 1e-2 < gap[192:].max(), (gap[:192].max(), gap[192:].max())
    assert torch.allclose(net(a)[:, [2, 0, 1]], net(a[:, [2, 0, 1]]), atol=1e-4)


@torch.no_grad()
def test_small_relative_changes_of_the_level_are_visible():
    """1013 and 1003 hPa with the same fluctuations: the codes of the level differ clearly, and so do the embeddings."""
    net = PhysEncoder.from_timestral(WEIGHTS, depth=4).eval()
    a = torch.randn(1, 1, 512, generator=torch.Generator().manual_seed(0))
    net.calibrate(x())
    low, high = net(a + 1003), net(a + 1013)
    codes = [net.level.codes(*(torch.tensor([[v]]) for v in (m, 1.0, m, m - 3, m + 3))) for m in (1003.0, 1013.0)]
    assert (codes[0] - codes[1]).abs().max() > 0.5
    assert (low - high).norm() / low.norm() > 0.02, (low - high).norm() / low.norm()


@torch.no_grad()
def test_channel_order_and_batching_do_not_matter():
    net = PhysEncoder.from_timestral(WEIGHTS, depth=4, loops=2).eval()
    net.calibrate(x(seed=1))                                    # as in training: embeddings of size about 1
    a, p = x(c=4), [2, 0, 3, 1]
    assert torch.allclose(net(a)[:, p], net(a[:, p]), atol=1e-4)
    assert torch.allclose(net(a)[:1], net(a[:1]), atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("t", [16, 256, 500, 3000])
def test_any_length_and_missing_values(t):
    net = PhysEncoder.from_timestral(WEIGHTS, depth=4, loops=2, level_on="own" if t == 500 else "all").eval()
    a = x(t=t)
    a[0, 1] = float("nan")                                      # a channel without data
    a[1, 2, :t // 3] = float("nan")
    z = net(a)
    assert z.shape == (2, 3, 256) and torch.isfinite(z).all()


def test_every_parameter_learns():
    """All parts receive gradient after the zero-initialised ones have moved."""
    torch.manual_seed(0)
    net = PhysEncoder.from_timestral(WEIGHTS, depth=4, loops=2)
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for _ in range(3):
        opt.zero_grad()
        net(x(), hide_level=torch.tensor([[True, False, False], [False, True, False]])).square().mean().backward()
        opt.step()
    dead = [k for k, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not dead, dead


@torch.no_grad()
def test_blocks_that_read_across_sensors():
    """With across = 4 every block has weights for the other sensors, the order of the sensors does not matter, and the
    saved configuration rebuilds the network. The released weights fix the number."""
    net = PhysEncoder.from_timestral(WEIGHTS, pretrained=False, depth=4, across=4).eval()
    assert [len(layer.axes) for layer in net.layers] == [2] * 4
    assert [len(layer.axes) for layer in PhysEncoder.from_timestral(WEIGHTS, pretrained=False, depth=4, across=1).layers] == [1, 1, 1, 2]
    a = x(c=5)
    assert torch.allclose(net(a)[:, [4, 2, 0, 1, 3]], net(a[:, [4, 2, 0, 1, 3]]), atol=1e-4)
    again = PhysEncoder(net.config)
    again.load_state_dict(net.state_dict())
    assert torch.equal(again.eval()(a), net(a))
    with pytest.raises(ValueError):
        PhysEncoder.from_timestral(WEIGHTS, depth=4, across=4)
