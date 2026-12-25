"""Development series for anomaly identification: TSB-AD-M and the UCR anomaly archive of TSB-AD-U (Liu and Paparrizos
2024), sources that are not in CAFE and not in our training data.

CAFE's windows, head and metric. The buffer of VUS-PR is one value for all series; the chance value is the mean over three
random scores."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from cafe.heads import a as HA

# physical systems and bodies; MSL and SMAP are in CAFE (NASA), CreditCard records no physical system
SOURCES = ("CATSv2", "Daphnet", "Exathlon", "GECCO", "GHL", "Genesis", "LTDB", "MITDB", "OPPORTUNITY", "PSM", "SMD", "SVDB", "SWaT", "TAO", "UCR")
MORE = {"UCR": 228, "SMD": 28}                       # sources of which all series are scored
FEW = 6                                              # sources with fewer series count together as one
MANY = ("CATSv2", "Daphnet", "Exathlon", "GECCO", "GHL", "Genesis", "OPPORTUNITY", "PSM", "SMD", "SWaT")   # 9 to 248 sensors,
#                                                      as in eleven of CAFE's twelve anomaly datasets
BUFFER = 100


class ASeries:
    """One file <n>_<source>_id_<k>_<domain>_tr_<prefix>_1st_<first anomaly>.csv: a column per sensor, then Label."""
    task = "A"

    def __init__(self, file: Path, longest: int = 30000):
        import pandas as pd
        head = file.stem.split("_")
        self.source, self.id = head[1], f"{head[1]}/{head[0]}"
        self.tr, first = int(head[head.index("tr") + 1]), int(head[head.index("1st") + 1])
        table = pd.read_csv(file, nrows=max(longest, first + longest // 2)).to_numpy(np.float64)
        X, self.y = table[:, :-1], table[:, -1].astype(int)
        scored = self.y[self.tr:]
        self.usable = self.tr >= 2 * HA.W and len(scored) > HA.W and 0 < scored.sum() < len(scored)
        if self.usable:
            starts, self.ends = HA.windows(len(X), HA.W, self.tr)
            self.x = HA.extract(X, starts, self.ends).transpose(0, 2, 1).astype(np.float32)
            self.n, rng = len(self.ends), np.random.default_rng(0)
            known = file.with_suffix(f".chance{longest}")                       # slow to compute, the same every time
            if not known.exists():
                known.write_text(repr(float(np.mean([HA.vus_pr(scored, rng.normal(size=len(scored)), BUFFER) for _ in range(3)]))))
            self.chance = float(known.read_text())

    def batches(self, enc, size: int):
        step = max(1, size // (self.x.shape[1] * self.x.shape[2]))
        for i in range(0, self.n, step):
            yield np.arange(i, min(self.n, i + step)), self.x[i:i + step]

    def __getstate__(self):                       # what a head worker needs: no recordings
        return {k: v for k, v in self.__dict__.items() if k != "x"}

    def score(self, F: np.ndarray) -> float:
        return float(HA.series_value(F, False, self.ends, self.y, self.tr, self.chance, BUFFER))


def unit(name: str, count: dict) -> str:
    """What a score "A|source/file" or "C|dataset" is averaged in: its dataset or source, or "A|few" for small sources."""
    group = name.split("/")[0]
    return "A|few" if group.startswith("A|") and count[group] < FEW else group


def by_unit(scores: dict[str, float]) -> dict[str, float]:
    count: dict[str, int] = {}
    for name in scores:
        count[name.split("/")[0]] = count.get(name.split("/")[0], 0) + 1
    groups: dict[str, list] = {}
    for name, v in scores.items():
        groups.setdefault(unit(name, count), []).append(v)
    return {k: float(np.mean(v)) for k, v in groups.items()}


def of_many_sensors(scores: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in scores.items() if k.startswith("A|") and k[2:].split("/")[0] in MANY}


def external_a(folder, most: int = 3, sources=SOURCES) -> list[ASeries]:
    """Up to `most` usable series of every source, spread over its files."""
    out, few = [], most
    for source in sources:
        most = MORE.get(source, few)
        files = sorted(f for f in Path(folder).rglob("*.csv") if f.name.split("_")[1:2] == [source])
        found = (ASeries(f) for f in files[::max(1, len(files) // (2 * most))])
        usable = [s for s, _ in zip((s for s in found if s.usable), range(most))]
        out += usable
    return out
