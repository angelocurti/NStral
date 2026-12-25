"""The grid encoder computes what the original Timestral package computes, in both of its native modes."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "external" / "timestral" / "src")]
WEIGHTS = ROOT / "weights" / "Timestral-5M"

from tsp.backbone import TimestralEncoder  # noqa: E402

pytestmark = pytest.mark.skipif(not (WEIGHTS / "model.safetensors").exists(), reason="no weights")


def recordings(missing: bool):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 4, 256, generator=g).cumsum(-1) * torch.tensor([1e-2, 1.0, 30.0, 1e3])[None, :, None] + 5
    x[:, 3] = (x[:, 3] > x[:, 3].mean()).float()                   # an on/off channel
    if missing:
        x[0, 1, :70] = float("nan")                                # starts late: two whole patches without data
        x[1, 2, 100:140] = float("nan")
        x[2, 0, torch.rand(256, generator=g) < 0.1] = float("nan")
    return x


def original_states(x, known: bool):
    """Hidden states of the context tokens after every block of the original model, [B, C, N, D] each."""
    from timestral.loading import load_model
    from timestral.model import ROLE_KNOWN_COV
    model = load_model(str(WEIGHTS), device="cpu").eval().double()
    b, c, t = x.shape
    rows, seen = torch.nan_to_num(x.reshape(b * c, t)), torch.isfinite(x.reshape(b * c, t))
    groups, states = torch.arange(b).repeat_interleave(c), []
    hooks = [layer.register_forward_hook(lambda m, i, o: states.append(o)) for layer in model.transformer.layers]
    with torch.no_grad():
        if known:                                                  # the last patch is the "known future"
            p = model.config.patch_size
            model.predict_block(rows[:, :-p], seen[:, :-p], groups, 1, torch.full((b * c,), ROLE_KNOWN_COV),
                                rows[:, -p:], seen[:, -p:])
        else:
            model.predict_block(rows, seen, groups, 1)
    for h in hooks:
        h.remove()
    n = t // model.config.patch_size
    return [s[:, :n].reshape(b, c, n, -1) for s in states]


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_same_as_original(window, missing):
    x = recordings(missing).double()                                # in double precision rounding cannot hide a difference
    with torch.no_grad():
        ours, holds = TimestralEncoder.from_pretrained(WEIGHTS).double()(x, window=window)
    theirs = original_states(x, known=window)
    started = holds.int().cummax(-1).values.bool()
    for i, want in enumerate(theirs, 1):
        got, want = ours[i][started], want[started]
        assert torch.allclose(got, want, atol=1e-8, rtol=1e-8), (i, (got - want).abs().max().item())


def test_truncated_equals_prefix_of_full():
    x = recordings(False)
    with torch.no_grad():
        full, _ = TimestralEncoder.from_pretrained(WEIGHTS)(x, blocks=(2,))
        short, _ = TimestralEncoder.from_pretrained(WEIGHTS, depth=2)(x, blocks=(2,))
    assert torch.equal(full[2], short[2])
