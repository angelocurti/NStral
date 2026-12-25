"""The event head on the GPU predicts what CAFE's own head predicts, and the development folds keep the official distance."""
import numpy as np
import pytest
import torch
from cafe import data
from cafe.heads import fe as HF

from tsp.dev import FESet, nearest, predict_events

DATA = "data/cafe"


class Rows:
    """Rows of a made-up event dataset: two folds, blocks of 30 rows, two lead times."""

    def __init__(self, n, channels, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.channels, self.block = n, list(range(channels)), np.arange(n) // 30
        self.folds, self.hidden = self.block % 2, rng.normal(size=(n, 6))
        noise = rng.normal(size=(n, 4))
        self.y = (self.hidden[:, :4] + noise > 1.0).astype(np.uint8)

    def labels(self, kind):
        return self.y[:, :2] if kind == "point" else self.y[:, 2:]

    def train_rows(self, fold, seed, max_train=8000):
        rows = np.flatnonzero(self.folds != fold)
        return np.sort(np.random.default_rng(1000 * seed + fold).choice(rows, min(max_train, len(rows)), replace=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("n, channels, width", [(1500, 1, 256), (3000, 3, 256), (1800, 9, 256), (3000, 2, 700), (1200, 5, 400),
                                                (600, 34, 256)])
def test_event_head_equals_cafe(n, channels, width):
    ds = Rows(n, channels)
    rng = np.random.default_rng(1)
    F = (ds.hidden @ rng.normal(size=(6, channels * width)) * 0.3 + rng.normal(size=(n, channels * width))).astype(np.float32)
    F[:, 0] = 1.0                                                     # a constant column
    ours, theirs = predict_events(ds, F, 0), HF.predict(ds, F, 0)
    assert np.abs(ours - theirs).max() < 5e-3


@pytest.mark.parametrize("name", ["cdip_waves_c", "megathrust_sync_v2", "stickslip_poincloux"])
def test_folds_keep_the_official_distance(name):
    if not (data.folder("FE", name, DATA) / "task.json").exists():
        pytest.skip("dataset not here")
    ds = FESet(name, DATA, 6000)
    unit, rec, t = (ds.ds.rows[k].to_numpy().astype(np.int64)[ds.idx] for k in ("unit", "recording", "t_rec"))
    assert ds.gap >= 512
    for k in range(3):
        rows, held = ds.train_rows(k, 0), np.flatnonzero(ds.folds == k)
        assert len(rows) > 500 and len(held) > 500 and not np.intersect1d(rows, held).size
        assert nearest(rec, t, rows, held).min() >= ds.gap
        if name == "megathrust_sync_v2":
            assert not np.intersect1d(unit[rows], unit[held]).size
