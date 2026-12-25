"""`cafe score` with its two slowest steps on the GPU, in float64: the map of embeddings wider than 8,192 columns, which takes
most of the time of the anomaly task with dozens of sensors, and the ridge of the event task (tsp.dev.predict_events, compared
with CAFE's in tests/test_dev.py). Everything else is CAFE's own code.

    python scripts/official.py submissions/Name/encoder.py --tasks A --procs 9 --out runs/official/Name/A
    python scripts/official.py check"""
import argparse
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import cafe
import cafe.embed
from cafe import data, score
from cafe.heads import common
from cafe.heads import fe as HF
from tsp.dev import predict_events

their_submit = score.submit


@lru_cache(maxsize=None)
def _block(b: int) -> torch.Tensor:
    return torch.from_numpy(common.proj_block(b).copy()).cuda()


@torch.inference_mode()
def map_wide(F, train_idx) -> np.ndarray:
    """common.map_wide, column blocks of 1,024 instead of 4,096."""
    F, train = np.asarray(F), torch.as_tensor(np.asarray(train_idx, np.int64)).cuda()
    out = torch.zeros(len(F), common.DSTAR, dtype=torch.float64, device="cuda")
    for b in range(-(-F.shape[1] // common.PBLOCK)):
        part = np.asarray(F[:, b * common.PBLOCK:(b + 1) * common.PBLOCK], np.float32)
        x = torch.from_numpy(np.nan_to_num(part, nan=0.0, posinf=0.0, neginf=0.0)).cuda().double()
        low, high = common.pct_cols(x[train].sort(0).values, len(train), [0.1, 99.9])
        x = torch.minimum(torch.maximum(x, low), high)
        seen = x[train]
        mean = seen.sum(0) / len(train)
        sd = (seen.square().sum(0) / len(train) - mean.square()).clamp_min(0).sqrt()
        out += ((x - mean) / torch.where(sd < 1e-9, 1.0, sd)) @ _block(b)[:x.shape[1]].double()
    return out.cpu().numpy()


def _draws(pred, id_, seed, seed_key, root):
    """In a worker: CAFE's score and bootstrap draws of given predictions."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        HF.predict = lambda ds, F, seed: pred
        return HF.seed_value(data.FEData(id_, root), None, seed, seed_key)


def submit(pool, task, id_, fdir, root, drop=False, procs=8):
    jobs, on_series, finish = their_submit(pool, task, id_, fdir, root, drop, procs)
    if task != "FE":
        return jobs, on_series, finish

    def events():
        ds, F = data.FEData(id_, root), np.load(fdir / "features.npy")
        return [pool.submit(_draws, predict_events(ds, F, s), id_, s, data.entry(task, id_)["seed"], root) for s in HF.SEEDS]
    return events, None, finish


def check():
    g = np.random.default_rng(0)
    for rows, columns, train in ((500, 9000, 100), (300, 14592, 37)):
        F = (g.standard_normal((rows, columns)) * 10 ** g.uniform(-3, 3, columns) + g.uniform(-50, 50, columns)).astype(np.float32)
        F[:, 5] = 3.0
        start = time.time()
        theirs = common.map_wide(F, np.arange(train))
        middle = time.time()
        ours = map_wide(F, np.arange(train))
        end = time.time()
        # their variance, the mean of squares minus the squared mean, loses digits: the same rows in another order show how many
        order = np.r_[np.random.default_rng(1).permutation(train), np.arange(train, rows)]
        again = np.empty_like(theirs)
        again[order] = common.map_wide(F[order], np.arange(train))
        noise = np.abs(again - theirs).max()
        print(f"{rows} x {columns}: largest difference {np.abs(ours - theirs).max():.1e}, of CAFE's function from itself {noise:.1e}, "
              f"values up to {np.abs(theirs).max():.1f}; {middle - start:.1f}s and {end - middle:.1f}s", flush=True)
        assert np.abs(ours - theirs).max() < 1e-5


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("encoder", help="the file of the encoder"); p.add_argument("--tasks", default="C,A,FE")
    p.add_argument("--datasets"); p.add_argument("--procs", type=int, default=9); p.add_argument("--data", default="data/cafe")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cafe.embed.map_wide, score.submit = map_wide, submit
    score.run(cafe.load_encoder(a.encoder), Path(a.out), tuple(a.tasks.split(",")), set(a.datasets.split(",")) if a.datasets else None,
              procs=a.procs, root=a.data, keep_features=False)


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
