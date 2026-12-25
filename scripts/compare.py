"""Paired differences between scored runs: mean, standard error over datasets (anomaly series averaged per source, small
sources together), wins, and the total. A9+: only anomaly sources with nine sensors or more; not part of the total.

    python scripts/compare.py <reference> [folder]"""
import glob, json, sys
import numpy as np
ref, folder = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "runs/dev"
sys.path.insert(0, ".")
from tsp.external import by_unit, of_many_sensors
def percent(scores): return {k: 100 * v for k, v in by_unit(scores).items()}
raw = {p.replace("\\", "/").split("/")[-1][:-5]: json.load(open(p))["embedding"] for p in glob.glob(folder + "/*.json")}
raw = {n: s for n, s in raw.items() if set(s) >= set(raw[ref])}                    # runs scored on everything the reference was
U, many = {n: percent(s) for n, s in raw.items()}, {n: percent(of_many_sensors(s)) for n, s in raw.items()}
for n, u in sorted(U.items()):
    out, means = [], []
    for name, mine, base in [(t, u, U[ref]) for t in ("C", "A", "FE")] + [("A9+", many[n], many[ref])]:
        keys = [i for i in base if i.startswith(name.split("9")[0] + "|")]
        if keys:
            v, m = np.array([mine[i] - base[i] for i in keys]), np.mean([mine[i] for i in keys])
            out.append(f"{name} {m:.2f} {v.mean():+.2f} (se {v.std(ddof=1) / len(v) ** .5:.2f}, {(v > 0).sum()}/{len(v)})")
            means += [m] if name != "A9+" else []
    print(f"{n:22} {np.mean(means):6.2f} |", "  ".join(out))
