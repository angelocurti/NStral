"""Development scores of a trained run for several numbers of columns from the last patch, without training. The run with the
chosen number is written by tsp/readout.py.

    python scripts/readouts.py runs/a --recorded corpus/built --ways 64 48 32 --tasks FE,A,C"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cafe  # noqa: E402
from cafe import data  # noqa: E402
from dev_eval import means  # noqa: E402
from tsp.dev import CSet, FESet, evaluate  # noqa: E402
from tsp.encoder import PhysCafe  # noqa: E402
from tsp.external import by_unit, external_a, of_many_sensors  # noqa: E402
from tsp.readout import BATCHES, families, measure, reread  # noqa: E402


class Readouts(cafe.Encoder):
    max_len = None

    def __init__(self, run, recorded, ways, batches: int = BATCHES):
        self.net = PhysCafe(run).net
        spread = measure(self.net, families(recorded, batches))
        self.nets = {w: reread(self.net, *spread, w) for w in ways}

    @torch.inference_mode()
    def embed_all(self, x):
        n, c, t = x.shape
        size, out = max(1, (1 << 17) // (c * -(-t // 16))), {}
        for a in torch.from_numpy(np.ascontiguousarray(x, np.float32)).split(size):
            states = self.net.states(a.cuda())
            for name, net in self.nets.items():
                out.setdefault(name, []).append(torch.cat(net.parts(*states), -1).float().nan_to_num(0.0, 0.0, 0.0).flatten(1).cpu())
        return {name: torch.cat(v).numpy() for name, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run"); p.add_argument("--recorded"); p.add_argument("--ways", type=int, nargs="+", required=True)
    p.add_argument("--tasks", default="FE,A,C"); p.add_argument("--procs", type=int, default=20)
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    enc, out = Readouts(a.run, a.recorded, a.ways), ROOT / "runs" / "readouts"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.procs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for task in a.tasks.split(","):
            start = time.time()
            if task == "A":
                sets = external_a(ROOT / "data" / "tsb", 12)
            else:
                make = (lambda i: CSet(i, ROOT / "data" / "cafe", 1500)) if task == "C" else (lambda i: FESet(i, ROOT / "data" / "cafe"))
                sets = [make(d["id"]) for d in data.datasets(task)]
            for name, scores in evaluate(enc, sets, pool).items():
                (out / f"{Path(a.run).name}-{name}-{task}.json").write_text(json.dumps({"embedding": scores}, indent=1))
                many = f" | nine sensors or more {100 * np.mean(list(by_unit(of_many_sensors(scores)).values())):.2f}" if task == "A" else ""
                print(f"{Path(a.run).name:10} {name:<6} {task:2} {means(scores)[task]:6.2f}{many} | {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
