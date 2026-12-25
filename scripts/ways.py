"""Readout balances of one run side by side, against its own readout: python scripts/ways.py s-fresh"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tsp.external import by_unit, of_many_sensors  # noqa: E402


def load(path):
    return json.loads(path.read_text())["embedding"] if path.exists() else {}


def main(run):
    base, found = load(ROOT / "runs" / "dev" / f"{run}.json"), {}
    for f in sorted((ROOT / "runs" / "readouts").glob(f"{run}-*-*.json")):
        way, task = f.stem[len(run) + 1:].rsplit("-", 1)
        found.setdefault(way, {})[task] = load(f)
    own = {t: found.get("64", {}).get(t) or {k: v for k, v in base.items() if k.startswith(t + "|")} for t in ("C", "A", "FE")}
    print(f"{'way':8}{'C':>24}{'A':>26}{'nine sensors +':>26}{'FE':>26}")
    for way, tasks in found.items():
        cells = []
        for name, task, pick in (("C", "C", dict), ("A", "A", dict), ("A9+", "A", of_many_sensors), ("FE", "FE", dict)):
            if task not in tasks:
                cells.append("-")
                continue
            a, b = by_unit(pick(tasks[task])), by_unit(pick(own[task]))
            keys = [k for k in a if k in b]
            d = 100 * np.array([a[k] - b[k] for k in keys])
            cells.append(f"{100 * np.mean([a[k] for k in keys]):.2f} {d.mean():+.2f} (se {d.std(ddof=1) / len(d) ** .5:.2f}, {(d > 0).sum()}/{len(d)})")
        print(f"{way:8}" + "".join(f"{c:>26}" for c in cells))


if __name__ == "__main__":
    main(sys.argv[1])
