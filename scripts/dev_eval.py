"""Development scores of trained runs or of reference encoders. No CAFE test row is scored: choices are made on this.

    python scripts/dev_eval.py runs/a runs/b --data data/cafe --series data/tsb
    python scripts/dev_eval.py external/cafe/submissions/Kabosu-0.6M/encoder.py --data data/cafe --series data/tsb

One line per run: total (mean of the tasks), C, A, FE. Every dataset goes to runs/dev/<name>.json."""
import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")                  # the workers run one head each

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cafe  # noqa: E402
from cafe import data  # noqa: E402
from tsp.dev import ROWS_FE, CSet, FESet, evaluate  # noqa: E402
from tsp.external import SOURCES, by_unit, external_a  # noqa: E402


def means(scores: dict) -> dict:
    """Mean per task; the anomaly series count per source, small sources together."""
    out, unit = {}, by_unit(scores)
    for task in ("C", "A", "FE"):
        v = [x for name, x in unit.items() if name.startswith(task + "|")]
        if v:
            out[task] = 100 * float(np.mean(v))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help="folders of runs, or encoder files")
    p.add_argument("--data", default=str(ROOT / "data" / "cafe")); p.add_argument("--series", help="folder of TSB-AD-M")
    p.add_argument("--only", nargs="+", help="dataset ids"); p.add_argument("--show", action="store_true", help="every dataset")
    p.add_argument("--rows-c", type=int, default=1500); p.add_argument("--rows-fe", type=int, default=ROWS_FE)
    p.add_argument("--procs", type=int, default=os.cpu_count()); p.add_argument("--out", default=str(ROOT / "runs" / "dev"))
    p.add_argument("--tasks", default="C,A,FE"); p.add_argument("--most", type=int, default=12, help="anomaly series per source")
    p.add_argument("--sources", nargs="+", default=SOURCES, help="sources of the anomaly series")
    p.add_argument("--again", action="store_true", help="score runs that already have a result")
    p.add_argument("--slow", type=float, default=1e9, help="name the datasets whose head takes longer, seconds")
    a = p.parse_args()
    start, out = time.time(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")            # faster products, for development scores only

    def have(task):
        return [d["id"] for d in data.datasets(task) if task in a.tasks.split(",")
                and (data.folder(task, d["id"], a.data) / "task.json").exists() and (not a.only or d["id"] in a.only)]
    sets = [CSet(i, a.data, a.rows_c) for i in have("C")] + [FESet(i, a.data, a.rows_fe) for i in have("FE")]
    if a.series and not a.only and "A" in a.tasks.split(","):
        sets += external_a(a.series, a.most, a.sources)
    print(f"{len(sets)} sets loaded in {time.time() - start:.0f}s", flush=True)
    with ProcessPoolExecutor(a.procs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for run in a.runs:
            t = time.time()
            if run.endswith(".py"):
                enc = cafe.load_encoder(run)
                enc.embed_all = lambda x, enc=enc: {"embedding": enc(x)}
            else:
                from tsp.encoder import PhysCafe
                enc = PhysCafe(run)
            file = out / f"{enc.name}.json"
            if a.again or not file.exists():
                file.write_text(json.dumps(evaluate(enc, sets, pool, a.slow), indent=1))
            scores = json.loads(file.read_text())["embedding"]
            m = means(scores)
            print(f"{enc.name:36} total {np.mean(list(m.values())):6.2f} |", "  ".join(f"{k} {v:6.2f}" for k, v in m.items()),
                  f"| {time.time() - t:.0f}s", flush=True)
            if a.show:
                print("   ", "  ".join(f"{k.split('|')[1][:16]} {100 * v:.1f}" for k, v in scores.items()), flush=True)


if __name__ == "__main__":
    main()
