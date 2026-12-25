"""The official score from the cells of the three tasks, next to a submission of the leaderboard.

    python scripts/official_sum.py runs/official/Name [external/cafe/submissions/Kabosu-0.6M]

CAFE's cells hold a value and 10,000 bootstrap draws per dataset. The draws resample the same rows for every encoder, so the
difference between two encoders has its own, narrower interval."""
import sys
from pathlib import Path

import numpy as np

from cafe import data
from cafe.score import TASKS, summary


def draws(cells):
    per_task = [np.mean([cells[f"{t}|{d['id']}"] for d in data.datasets(t)], 0) for t in TASKS]
    return dict(zip(TASKS, per_task)) | {"CAFE": np.mean(per_task, 0)}


def main(folder, other="external/cafe/submissions/Kabosu-0.6M"):
    folder, other = Path(folder), Path(other)
    cells = {}
    for f in sorted(folder.glob("*/*/cells.npz")):
        cells |= dict(np.load(f))
    np.savez(folder / "cells.npz", **cells)
    for k, v in summary(cells).items():
        print(f"{k:5} {100 * v['v']:6.2f} [{100 * v['lo']:.2f}, {100 * v['hi']:.2f}]" + ("" if v.get("complete", True) else f"  {v['n_datasets']} datasets only"))
    theirs = dict(np.load(other / "cells.npz"))
    if all(k in cells for k in theirs):
        a, b = draws(cells), draws(theirs)
        for k in a:
            d = 100 * (a[k] - b[k])
            print(f"{k:5} minus {other.name}: {d[0]:+.2f} [{np.percentile(d[1:], 2.5):+.2f}, {np.percentile(d[1:], 97.5):+.2f}], above in {100 * (d[1:] > 0).mean():.0f}% of the draws")
    for t in TASKS:
        have = [k for k in cells if k.startswith(t + "|") and k in theirs]
        print(t, "  ".join(f"{k.split('|')[1][:14]} {100 * cells[k][0]:.1f} ({100 * (cells[k][0] - theirs[k][0]):+.1f})" for k in have))


if __name__ == "__main__":
    main(*sys.argv[1:])
