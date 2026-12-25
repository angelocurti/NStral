"""Generator and objectives: the closed-form heads agree with brute force and with CAFE's own head."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsp import generator as G  # noqa: E402
from tsp import objectives as O  # noqa: E402


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------------------------------------ generator
@pytest.mark.parametrize("c, length", [(1, 768), (6, 512)])
def test_recordings_are_finite_and_reproducible(c, length):
    a, b = (G.in_units(d := G.Draw(gen(3), 6, 3, 5), G.recordings(d, c, length))[0] for _ in range(2))
    assert a.shape == (90, c, length) and torch.isfinite(a).all() and torch.equal(a, b)
    assert (a.std(-1) > 0).float().mean() > 0.95


def test_recordings_of_one_system_share_its_parameters():
    d = G.Draw(gen(), 5, 3, 7)
    v = d.uni(0, 1, 2).view(5, 3, 7, 2)
    assert (v == v[:, :, :1]).all() and len(v[:, 0, 0, 0].unique()) == 5
    own = d.uni(0, 1, 2, own=True).view(5, 3, 7, 2)
    assert (own != own[:, :, :1]).any()


def test_levels_differ_between_recordings_of_a_system():
    """The level of a recording among others of its system is information: it must not be normalised away."""
    d = G.Draw(gen(1), 40, 1, 32)
    x = G.recordings(d, 1, 512).view(40, 32, 512)
    share = x.mean(-1).std(1) / x.std((1, 2))
    assert (share > 0.1).float().mean() > 0.5, share


def test_the_end_does_not_leak_into_the_start():
    """Correlation of the first samples with the samples just past the end stays that of distant samples."""
    d = G.Draw(gen(2), 300, 1, 1)
    x = G.coloured(d, 1, 1536)[:, 0, -768:]
    x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)
    ends = (x[:, 0] * x[:, -1]).mean()
    far = (x[:, 0] * x[:, 700]).mean()
    assert abs(ends - far) < 0.15, (ends, far)


def test_faults_change_a_part_of_the_recording():
    d = G.Draw(gen(4), 16, 2, 4)
    x = G.recordings(d, 3, 256).view(16, 2, 4, 3, 256)
    a, other = x[:, 0].flatten(0, 1), x[:, 1].flatten(0, 1)
    b = G.disturb(gen(5), a, other)
    changed = (a != b)
    assert torch.isfinite(b).all() and changed.any((1, 2)).float().mean() > 0.9
    assert changed.float().mean() < 0.8


def test_the_size_of_a_fault_does_not_depend_on_the_unit():
    """Faults once were added to raw values: invisible in recordings with a large unit, enormous in those with a small one."""
    e, n, h, f = 400, 24, 8, 8
    x = G.damaged(gen(6), e, n, h, f, 1, 256).view(e, n + h + f, 256)
    good, bad = x[:, :n], x[:, -f:]
    unit = good.std((1, 2))
    far = ((bad - good.mean((1, 2), keepdim=True)).square().mean((1, 2)).sqrt() / unit).log()      # 0 = like the normal ones
    small, large = unit < unit.quantile(0.3), unit > unit.quantile(0.7)
    assert unit[large].min() > 100 * unit[small].max()
    assert abs(far[small].median() - far[large].median()) < 0.15, (far[small].median(), far[large].median())
    assert far.quantile(0.95) < 2


def test_worn_systems_change_only_later_recordings():
    e, n, h, f = 60, 24, 8, 8
    a, b = (G.damaged(gen(7), e, n, h, f, 2, 256, worn).view(e, n + h + f, 2, 256) for worn in (0.0, 1.0))
    assert a.shape == b.shape and torch.isfinite(b).all()
    y = torch.randn(40 * 8, 2, 64, generator=gen()) * 1.0
    z = G.wear(gen(1), y, 40, 1.0)
    shift = (z.mean(-1) - y.mean(-1)).abs()
    assert 0.02 < shift.median() < 1 and shift.max() < 4
    assert torch.equal(G.wear(gen(1), y, 40, 0.0), y) or torch.allclose(G.wear(gen(1), y, 40, 0.0), y, atol=1e-5)


# ------------------------------------------------------------------------------------------------ heads
def test_left_out_errors_equal_refitting():
    z, y, s = torch.randn(2, 20, 50, generator=gen()).double(), torch.randn(2, 20, 3, generator=gen(1)).double(), torch.tensor(0.3).double()
    K = O.gram(z)
    fast = O.left_out_errors(K, y, s)
    std, mean = torch.std_mean(z, 1, keepdim=True, unbiased=False)
    x = ((z - mean) / std / 50 ** 0.5)[0]
    for i in (0, 7, 19):
        keep = [k for k in range(20) if k != i]
        a, b = x[keep], y[0][keep]
        w = torch.linalg.solve((a - a.mean(0)).T @ (a - a.mean(0)) + s * torch.eye(50).double(), (a - a.mean(0)).T @ (b - b.mean(0)))
        slow = y[0, i] - ((x[i] - a.mean(0)) @ w + b.mean(0))
        assert torch.allclose(fast[0, i], slow, atol=1e-9), (fast[0, i], slow)


def test_prefix_scores_equal_the_head_of_cafe():
    from cafe.heads.a import MahaPrefix, knn_mean
    R = torch.randn(1, 40, 96, generator=gen()).double()
    Y = R.mean(1, keepdim=True) + torch.randn(1, 9, 96, generator=gen(1)).double() * 1.5
    ours = O.prefix_scores(R, Y)[0].numpy()
    lo, hi, mu, sd = R[0].amin(0).numpy(), R[0].amax(0).numpy(), R[0].mean(0).numpy(), R[0].numpy().std(0)
    ref = (R[0].numpy() - mu) / sd
    theirs = knn_mean(MahaPrefix(ref).dist((np.clip(Y[0].numpy(), lo, hi) - mu) / sd))
    assert np.allclose(ours, theirs, rtol=1e-6), (ours, theirs)


def test_event_labels():
    future = torch.randn(4 * 32, 2, 256, generator=gen()).cumsum(-1)
    y, ok = O.event_labels(gen(1), future, 4)
    assert y.shape == (4, 32, 24) and ok.float().mean() > 0.9        # the range up to one sample is always 0: not scored
    assert set(y[..., :12].unique().tolist()) == {-1.0, 1.0} and torch.allclose(y[..., 12:].mean(1), torch.zeros(4, 12), atol=1e-6)
    share = (y[..., :12] > 0).float().mean(1)
    assert ((share > 0) == ok[:, :12]).all() and share[ok[:, :12]].min() >= 2 / 32 and share.max() <= 0.55
    flat, ok = O.event_labels(gen(1), torch.ones(64, 1, 256), 2)
    assert not ok.any()


def test_targets_are_finite_on_hard_input():
    x = torch.stack((torch.zeros(512), torch.full((512,), 1e4), torch.arange(512) * 1e-3, 1e4 * torch.randn(512, generator=gen()),
                     (torch.arange(512) == 5).float()))
    for y, n in ((O.describe(x), 63), (O.Kernels()(x), 576), (O.future_summary(x, x[:, :256]), 15)):
        assert y.shape == (5, n) and torch.isfinite(y).all(), (y.shape, n)


def test_a_good_embedding_beats_a_random_one():
    """An embedding that holds the answer gets a low loss, noise a loss near that of guessing."""
    torch.manual_seed(0)
    d = G.Draw(gen(6), 8, 4, 16)
    full = G.recordings(d, 1, 768)
    past, future = full[..., :512], full[..., 512:]
    obj = O.Objectives(256)
    noise = obj.systems(torch.randn(512, 1, 256), future, gen(7), 8, 4)
    cheat = torch.cat((future[..., ::4], torch.eye(4).repeat_interleave(16, 0).repeat(8, 48)[:, None]), -1)
    told = obj.systems(cheat, future, gen(7), 8, 4)
    assert told["events"] < 0.6 * noise["events"] and noise["events"] > 0.95, (told, noise)
    assert told["classes"] < 0.6 < 1.2 < noise["classes"], (told, noise)


# ------------------------------------------------------------------------------------------------ the whole loop
TINY = ["--base", str(ROOT / "weights" / "Timestral-5M"), "--depth", "2", "--tokens", "1024", "--sensors", "1", "2", "--lengths", "256",
        "--device", "cpu", "--log", "2"]


@pytest.mark.skipif(not (ROOT / "weights" / "Timestral-5M" / "model.safetensors").exists(), reason="no weights")
@pytest.mark.parametrize("extra", [[], ["--scratch", "--loops", "2", "--reads", "1", "--level-on", "last", "--off", "contrast,faults"],
                                   ["--teacher", str(ROOT / "weights" / "Timestral-5M"), "--no-level"],
                                   ["--scratch", "--level-on", "own", "--worn", "0.5", "--fault-steps", "0.9"]])
def test_a_short_training_runs_and_its_result_loads(tmp_path, extra):
    from tsp.encoder import PhysCafe
    from tsp.train import Trainer, arguments
    t = Trainer(arguments(["--out", str(tmp_path / "a"), "--steps", "4", *TINY, *extra]))
    t.run()
    import json
    log = json.loads((tmp_path / "a" / "train.json").read_text())["log"]
    assert all(np.isfinite(v) for line in log for v in line.values()) and all(line["skipped"] == 0 for line in log)
    x = np.random.default_rng(0).normal(size=(3, 2, 300)).astype(np.float32)
    x[0, 1, 50:80] = np.nan
    z = PhysCafe(tmp_path / "a", device="cpu")(x)
    assert z.shape == (3, 512) and np.isfinite(z).all()
    with torch.no_grad():
        assert np.allclose(z, t.average.eval()(torch.from_numpy(x)).flatten(1).numpy(), atol=1e-4)


@pytest.mark.skipif(not (ROOT / "weights" / "Timestral-5M" / "config.json").exists(), reason="no base configuration")
def test_the_second_stage_changes_only_the_readout(tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from tsp import train
    monkeypatch.setattr(train.readout, "BATCHES", 1)
    train.Trainer(train.arguments(["--out", str(tmp_path / "a"), "--steps", "2", "--scratch", *TINY])).run()
    options = ["--start", str(tmp_path / "a"), "--only-readout", "--widths", "96", "96", "32", "--rate", "0.01"]
    train.Trainer(train.arguments(["--out", str(tmp_path / "b"), "--steps", "3", *TINY[2:], *options])).run()
    a, b = (load_file(tmp_path / k / "model.safetensors") for k in "ab")
    assert a.keys() == b.keys() and b["neck.weight"].shape == (224, a["neck.weight"].shape[1])
    assert all(torch.equal(a[k], b[k]) for k in a if k != "neck.weight")
    assert not torch.allclose(a["neck.weight"][:192], b["neck.weight"][:192])


def test_many_sensors():
    """More than eight sensors come in parts with their own sources; a fault may hit one sensor or all of them."""
    from tsp.generator import damaged, disturb
    g = torch.Generator().manual_seed(0)
    x = damaged(g, 2, 12, 4, 4, 20, 256)
    assert x.shape == (2 * 20, 20, 256) and torch.isfinite(x).all()
    y, other = torch.randn(400, 32, 256, generator=g), torch.randn(400, 32, 256, generator=g)
    changed = (disturb(g, y, other) != y).any(-1).float().mean(1)
    assert (changed <= 2 / 32).float().mean() > 0.1 and (changed > 0.5).float().mean() > 0.1
    assert (changed > 0).float().mean() > 0.9                          # rare spikes can miss a short fault


def test_recall_reads_level_statistics():
    """An embedding that holds the level statistics linearly passes, noise does not, and a small change on a large offset counts."""
    from tsp.objectives import gram, levels, recall_error
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4 * 64, 2, 512, generator=g).cumsum(-1) * 0.01 + 1013.0
    stats = levels(x.flatten(0, 1))
    assert stats.shape == (4 * 64 * 2, 22) and torch.isfinite(stats).all()
    assert torch.allclose(stats[:, 0], x.flatten(0, 1)[:, -1])
    y = stats.unflatten(0, (4, 64, 2)).flatten(2)
    within = (y - y.mean(1, keepdim=True)) / y.std(1, keepdim=True)
    mix = torch.randn(44, 256, generator=g)
    held = recall_error(gram(within @ mix), y, torch.tensor(1e-3))
    noise = recall_error(gram(torch.randn(4, 64, 256, generator=g)), y, torch.tensor(0.1))
    assert held < 0.35 and 0.8 < noise < 1.5


def test_fresh_responses_are_those_of_the_filters():
    """Pooled values are what their names say, and do not depend on the unit or offset of a recording."""
    from tsp.objectives import fresh_responses
    x = torch.randn(3 * 16, 2, 256, generator=torch.Generator().manual_seed(0)).cumsum(-1)
    a, b = (fresh_responses(torch.Generator().manual_seed(5), v, 3) for v in (x, 40 * x + 7))
    assert a.shape == (3, 16, 2, 5 * 64) and torch.isfinite(a).all()
    assert (a - b).abs().max() < 2e-2
    share, longest = a[..., :16], a[..., 48:64]
    assert share.min() >= 0 and share.max() <= 1 and (longest <= share + 1e-6).all() and (longest * (share > 0) >= (share > 0) / 256).all()
    assert 0.2 < share.mean() < 0.8                                    # thresholds taken from the outputs themselves


def test_recall_objectives_reach_the_embedding():
    from tsp.objectives import RECALL, Objectives
    g = torch.Generator().manual_seed(0)
    o = Objectives(256, {k: 1.0 for k in RECALL})
    x, z = torch.randn(2 * 64, 2, 512, generator=g).cumsum(-1), torch.randn(2 * 64, 2, 256, generator=g).requires_grad_()
    losses = o.shared(z, x, None) | o.systems(z, torch.randn(2 * 64, 2, 256, generator=g), g, 2, 4, None, x)
    assert set(RECALL) <= set(losses) and all(torch.isfinite(losses[k]) and losses[k] > 0.3 for k in RECALL)
    o.total({k: losses[k] for k in RECALL}).backward()
    assert z.grad.abs().sum() > 0 and o.strength_recall.grad.abs().min() > 0
