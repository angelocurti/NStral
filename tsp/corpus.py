"""The recorded part of the training data: public recordings of physical systems, none of them in CAFE.

    python -m tsp.corpus get   corpus          # downloads, pinned revisions, about 9 GB
    python -m tsp.corpus build corpus          # one .npz per group and manifest.json with every source and sha256

Two kinds of groups. long: series of one kind of system, windows are cut from them during training. labelled: recordings
with a class. CAFE takes six tasks from the UCR archive; they are left out, and so are tasks recorded in the same campaigns
(EXCLUDED). Of FactoryNet only the laboratory recordings of its authors and the simulations are read, never AURSAD (in CAFE)
or voraus-AD (non-commercial licence). Sources that also appear in our development series are left out as well."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HF = "https://huggingface.co/datasets/{}/resolve/{}/{}"
LOTSA, LOTSA_AT = "Salesforce/lotsa_data", "8191fd29eb5cf906ec55effca44d8059888b615d"
FNET, FNET_AT = "Forgis/FactoryNet", "3bea3cfc10545d898604f93170108576fd46d518"
UCR = "https://www.timeseriesclassification.com/aeon-toolkit/Archives/{}2018_ts.zip"
UCI = "https://archive.ics.uci.edu/static/public/{}"

# no meter of the Building Data Genome 2 (bdg-2_*, bull, cockatoo, hog): that project is in CAFE
SUBSETS = {"beijing_air_quality": 1, "china_air_quality": 1, "kdd2022": 1, "wind_farms_with_missing": 2, "solar_power": 1, "wind_power": 1,
           "residential_load_power": 4, "residential_pv_power": 4, "sceaux": 1, "london_smart_meters_with_missing": 2,
           "australian_electricity_demand": 1, "oikolab_weather": 1, "weather": 1, "subseasonal": 1,
           "PEMS_BAY": 1, "PEMS04": 1, "ideal": 1, "lcl": 1, "era5_2010": 96, "cmip6_2000": 96}
SHARDS = {"era5_2010": (0, 31, 62), "cmip6_2000": (10, 70)}                                     # the others: the first file
MONSTER = {"PAMAP2": "1436789378", "Skoda": "de092ac701", "UCIActivity": "a3da88dcd2", "WISDM": "57f9968ed1", "InsectSound": "97ccc9d64a",
           "FruitFlies": "f895c23700", "AudioMNIST-DS": "0d90cef84c", "CrowdSourced": "18ab93f65e"}
FACTORY = ("data/factorywave_ur_consolidated.parquet", "data/factorywave_data_ur_screwdriver.parquet",
           "data/simulations_baseline_part_000.parquet", "data/simulations_counterfactual_part_000.parquet")
EXCLUDED = {
    "in CAFE": "MoteStrain SonyAIBORobotSurface2 Wafer ACSF1 FreezerRegularTrain ElectricDevices",
    "same recordings or campaign as a task of CAFE": "SonyAIBORobotSurface1 FreezerSmallTrain Computers LargeKitchenAppliances RefrigerationDevices "
                                                     "ScreenType SmallKitchenAppliances HouseTwenty AsphaltObstacles AsphaltObstaclesCoordinates "
                                                     "AsphaltPavementType AsphaltPavementTypeCoordinates AsphaltRegularity AsphaltRegularityCoordinates",
    "same database as a development series": "TwoLeadECG"}
LEFT_OUT = {n for names in EXCLUDED.values() for n in names.split()}
TSB = ("NAB", "IOPS", "WSD", "SED", "NEK", "Power", "MGAB")            # TSB-AD-U sources that are not in our development series, NASA or restricted
MOST, LONGEST, WIDEST = 60_000_000, 400_000, 48                         # values per group, samples per series, channels per series


# ------------------------------------------------------------------------------------------------ download
def files() -> dict[str, str]:
    out = {f"lotsa/{k}/{i:05d}.arrow": HF.format(LOTSA, LOTSA_AT, f"{k}/data-{i:05d}-of-{n:05d}.arrow")
           for k, n in SUBSETS.items() for i in SHARDS.get(k, (0,))}
    out |= {f"monster/{k}_{part}.npy": HF.format("monster-monash/" + k, at, f"{k}_{part}.npy") for k, at in MONSTER.items() for part in "Xy"}
    out |= {f"factory/{f.split('/')[-1]}": HF.format(FNET, FNET_AT, f) for f in FACTORY}
    out |= {"ucr/univariate.zip": UCR.format("Univariate"), "ucr/multivariate.zip": UCR.format("Multivariate"),
            "tsb/TSB-AD-U.zip": "https://www.thedatum.org/datasets/TSB-AD-U.zip",
            "uci/household.zip": UCI.format("235/individual+household+electric+power+consumption.zip"),
            "uci/metropt3.zip": UCI.format("791/metropt+3+dataset.zip")}
    return out


def fetch(job) -> str:
    path, url = job
    if path.exists():
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client"}), timeout=60) as r, open(part, "wb") as f:
                while block := r.read(1 << 22):
                    f.write(block)
            part.rename(path)
            return f"{path.name} {path.stat().st_size / 1e6:.0f} MB"
        except Exception as e:                                        # noqa: BLE001  reported, tried again
            problem = f"FAILED {url}: {type(e).__name__} {e}"
    return problem


def get(root: Path):
    jobs = [(root / "raw" / k, u) for k, u in files().items()]
    with cf.ThreadPoolExecutor(12) as pool:
        for line in pool.map(fetch, jobs):
            if line:
                print(line, flush=True)


# ------------------------------------------------------------------------------------------------ cleaning
def clean(x: np.ndarray, missing: float = 0.3) -> np.ndarray | None:
    """[C, T] -> channels that vary and miss less than `missing`, gaps filled by straight lines; None if none is left."""
    x = np.asarray(x, np.float64)
    seen = np.isfinite(x) & (np.abs(x) < 1e12)
    keep, t = [], np.arange(x.shape[1])
    for c in range(len(x)):
        s = seen[c]
        if s.mean() >= 1 - missing and s.sum() > 1 and np.ptp(x[c][s]) > 0:
            keep.append(x[c] if s.all() else np.interp(t, t[s], x[c][s]))
    return np.stack(keep).astype(np.float32) if keep else None


def side_by_side(series, width: int = 8):
    """Single series recorded over the same time -> systems of up to `width` channels."""
    held = []
    for a in series:
        if held and (a.shape != held[0].shape or len(held) == width):
            yield np.concatenate(held)
            held = []
        held.append(a)
    if held:
        yield np.concatenate(held)


def limit(items: list, most: int = MOST, seed: int = 0) -> list:
    """A random part of the items with at most `most` values."""
    order, out, total = np.random.default_rng(seed).permutation(len(items)), [], 0
    for i in order:
        size = items[i][0].size if isinstance(items[i], tuple) else items[i].size
        if total + size <= most or not out:
            out.append(i)
            total += size
    return [items[i] for i in sorted(out)]


def store(root: Path, kind: str, name: str, arrays: list, labels=None, about: str = "") -> dict | None:
    """arrays [C, T] of any sizes in one file: values of all channels in a row, and where each one starts."""
    if not arrays:
        return None
    sizes = np.array([a.size for a in arrays], np.int64)
    path = root / "built" / f"{kind}-{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, values=np.concatenate([a.ravel() for a in arrays]).astype(np.float32), start=np.cumsum(sizes) - sizes,
             channels=np.array([a.shape[0] for a in arrays], np.int64), length=np.array([a.shape[1] for a in arrays], np.int64),
             label=np.full(len(arrays), -1, np.int64) if labels is None else np.asarray(labels, np.int64))
    return dict(kind=kind, name=name, series=len(arrays), values=int(sizes.sum()), channels=[int(min(a.shape[0] for a in arrays)), int(max(a.shape[0] for a in arrays))],
                length=[int(min(a.shape[1] for a in arrays)), int(np.median([a.shape[1] for a in arrays])), int(max(a.shape[1] for a in arrays))],
                classes=0 if labels is None else int(len(set(labels))), source=about)


# ------------------------------------------------------------------------------------------------ readers
def read_lotsa(root: Path, name: str) -> dict | None:
    import pyarrow as pa
    rows, single, total = [], True, 0
    for file in sorted((root / "raw" / "lotsa" / name).glob("*.arrow")):
        with pa.memory_map(str(file)) as f:
            for batch in pa.ipc.open_stream(f):
                col = batch.column(batch.schema.get_field_index("target"))
                for i in range(len(col)):
                    v = col[i].values
                    if pa.types.is_floating(v.type):
                        a = v.to_numpy(zero_copy_only=False)[None]
                    else:
                        single, a = False, np.stack([v[j].values.to_numpy(zero_copy_only=False) for j in range(min(len(v), 4 * WIDEST))])
                    if "past_feat_dynamic_real" in batch.schema.names:                          # kdd2022: the other sensors of a turbine
                        more = batch.column(batch.schema.get_field_index("past_feat_dynamic_real"))[i].values
                        more = np.stack([more[j].values.to_numpy(zero_copy_only=False) for j in range(len(more))])
                        single, a = False, np.concatenate((a, more[:, :a.shape[1]]))
                    for at in range(0, max(1, a.shape[1] - LONGEST // 2), LONGEST):
                        part = clean(a[:, at:at + LONGEST])
                        if part is not None and part.shape[1] >= 1024:
                            rows.append(part[:WIDEST])
                            total += rows[-1].size
                if total > 4 * MOST:
                    break
    rows = list(side_by_side(rows)) if single else rows
    return store(root, "long", name, limit(rows), about=f"https://huggingface.co/datasets/{LOTSA}/tree/{LOTSA_AT}/{name}")


def read_tsb(root: Path, _=None) -> list:
    import io

    import pandas as pd
    found = {}
    with zipfile.ZipFile(root / "raw" / "tsb" / "TSB-AD-U.zip") as z:
        for n in sorted(z.namelist()):
            source = Path(n).name.split("_")[1:2]
            if n.endswith(".csv") and source and source[0] in TSB:
                a = clean(pd.read_csv(io.BytesIO(z.read(n))).to_numpy(np.float64)[:LONGEST, :1].T)
                if a is not None and a.shape[1] >= 1024:
                    found.setdefault(source[0], []).append(a)
    return [store(root, "long", "tsb_" + k, limit(v), about=f"https://www.thedatum.org/datasets/TSB-AD-U.zip, source {k}") for k, v in found.items()]


def read_uci(root: Path, _=None) -> list:
    import io

    import pandas as pd
    out = []
    for name, sep, drop in (("household", ";", ["Date", "Time"]), ("metropt3", ",", ["timestamp"])):
        with zipfile.ZipFile(root / "raw" / "uci" / f"{name}.zip") as z:
            inner = max((i for i in z.infolist() if i.filename.endswith((".csv", ".txt"))), key=lambda i: i.file_size)
            t = pd.read_csv(io.BytesIO(z.read(inner)), sep=sep, na_values="?", low_memory=False)
        t = t[[c for c in t.columns if c not in drop and not c.startswith("Unnamed")]].to_numpy(np.float64).T
        parts = [clean(t[:, i:i + 100_000]) for i in range(0, t.shape[1] - 50_000, 100_000)]
        out.append(store(root, "long", name, limit([p for p in parts if p is not None]), about=files()[f"uci/{name}.zip"]))
    return out


def read_factory(root: Path, file: str) -> dict | None:
    """Setpoints, efforts and feedback of consecutive episodes of one machine, 40 episodes in a row."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.ParquetFile(root / "raw" / "factory" / file)
    names = [c.name for c in table.schema_arrow if c.name.startswith(("setpoint_", "effort_", "feedback_", "auxiliary_"))
             and (pa.types.is_floating(c.type) or pa.types.is_integer(c.type))]
    key = next((c for c in table.schema_arrow.names if c == "episode_id"), None)
    out, total = [], 0
    for i in range(table.num_row_groups):
        t = table.read_row_group(i, columns=names + ([key] if key else [])).to_pandas()
        code = np.unique(t[key].astype(str).to_numpy(), return_inverse=True)[1] if key else np.zeros(len(t))
        jumps = np.flatnonzero(np.diff(code)) + 1
        edges = np.r_[0, jumps[39::40], len(t)]
        x = t[names].astype("float64").to_numpy().T
        for a, b in zip(edges[:-1], edges[1:]):
            part = clean(x[:, a:min(b, a + LONGEST)]) if b - a >= 1024 else None
            if part is not None:
                out.append(part[np.sort(np.random.default_rng(len(out)).permutation(len(part))[:WIDEST])])
                total += out[-1].size
        if total > 2 * MOST:
            break
    return store(root, "long", "factorynet_" + file.split(".")[0], limit(out), about=HF.format(FNET, FNET_AT, "data/" + file))


def parse_ts(text: str) -> tuple[list, list]:
    """The .ts format: a recording per line, channels separated by ':', the class at the end."""
    x, y, data = [], [], False
    for line in text.splitlines():
        if data and line.strip():
            *channels, label = line.strip().split(":")
            rows = [np.array([np.nan if v in ("?", "NaN", "") else float(v) for v in c.split(",")]) for c in channels]
            n = max(len(r) for r in rows)
            x.append(np.stack([np.pad(r, (0, n - len(r)), constant_values=np.nan) for r in rows]))
            y.append(label)
        elif line.strip().lower().startswith("@data"):
            data = True
    return x, y


def read_ucr(root: Path, job) -> dict | None:
    archive, name = job
    x, y = [], []
    with zipfile.ZipFile(root / "raw" / "ucr" / f"{archive}.zip") as z:
        for n in sorted(z.namelist()):
            if re.fullmatch(rf".*/{re.escape(name)}_(TRAIN|TEST)\.ts", n):
                a, b = parse_ts(z.read(n).decode("utf-8", "replace"))
                x, y = x + a, y + b
    return labelled(root, name, x, y, f"{UCR.format(archive.capitalize())}, dataset {name}")


def read_monster(root: Path, name: str) -> dict | None:
    x, y = (np.load(root / "raw" / "monster" / f"{name}_{p}.npy", mmap_mode="r") for p in "Xy")
    y = np.asarray(y).reshape(len(x), -1)[:, 0]
    keep = np.sort(np.random.default_rng(0).permutation(len(x))[:max(1000, min(20_000, MOST // int(np.prod(x.shape[1:]))))])
    return labelled(root, name, [np.asarray(x[i], np.float32) for i in keep], [str(v) for v in y[keep]],
                    f"https://huggingface.co/datasets/monster-monash/{name}/tree/{MONSTER[name]}")


def labelled(root: Path, name: str, x: list, y: list, about: str) -> dict | None:
    """Recordings of classes with at least 8 members; missing ends are cut, inner gaps filled. All keep the same channels."""
    out = []
    for a, label in zip(x, y):
        seen = np.isfinite(a).any(0)
        if seen.sum() >= 16:
            a = np.asarray(a[:, seen.argmax():len(seen) - seen[::-1].argmax()], np.float64)
            t = np.arange(a.shape[1])
            a = np.stack([np.interp(t, t[s], r[s]) if (s := np.isfinite(r)).any() else np.zeros(len(r)) for r in a])
            out.append((np.clip(a, -1e12, 1e12).astype(np.float32), label))
    out = limit(out, MOST // 2)
    names, code, count = np.unique([l for _, l in out], return_inverse=True, return_counts=True)
    out = [(a, c) for (a, _), c in zip(out, code) if count[c] >= 8]
    if len({c for _, c in out}) < 2 or len(out) < 64:
        return None
    again = {c: i for i, c in enumerate(sorted({int(c) for _, c in out}))}
    return store(root, "labelled", name, [a for a, _ in out], [again[int(c)] for _, c in out], about)


def _run(job):
    f, root, arg = job
    try:
        r = f(root, arg)
        return r if isinstance(r, list) else [r]
    except Exception as e:                                            # noqa: BLE001  one bad source must not stop the others
        return [f"FAILED {f.__name__} {arg}: {type(e).__name__} {e}"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def build(root: Path, procs: int = 14):
    names = []
    for archive in ("univariate", "multivariate"):
        with zipfile.ZipFile(root / "raw" / "ucr" / f"{archive}.zip") as z:
            names += [(archive, m.group(1)) for n in sorted(z.namelist()) if (m := re.fullmatch(r".*/(\w+)_TRAIN\.ts", n))]
    jobs = [(read_factory, root, Path(f).name) for f in FACTORY] + [(read_lotsa, root, k) for k in SUBSETS] + [(read_uci, root, None), (read_tsb, root, None)]
    jobs += [(read_monster, root, k) for k in MONSTER] + [(read_ucr, root, j) for j in names if j[1] not in LEFT_OUT]
    groups = []
    with cf.ProcessPoolExecutor(procs) as pool:
        for found in pool.map(_run, jobs):
            for g in found:
                if isinstance(g, dict):
                    groups.append(g)
                    print(f"{g['kind']:9s}{g['name']:42s}{g['series']:7d} series{g['values'] / 1e6:8.1f} M values  channels {g['channels']}  length {g['length']}  classes {g['classes']}", flush=True)
                elif g:
                    print(g, flush=True)
    with cf.ThreadPoolExecutor(12) as pool:
        raw = sorted(p for p in (root / "raw").rglob("*") if p.is_file())
        sums = dict(zip((str(p.relative_to(root / "raw")).replace("\\", "/") for p in raw), pool.map(digest, raw)))
    urls = files()
    (root / "built" / "manifest.json").write_text(json.dumps(dict(
        excluded=EXCLUDED, files=[dict(file=k, url=urls.get(k), sha256=v) for k, v in sums.items()], groups=groups), indent=1), encoding="utf-8")
    print(f"{len(groups)} groups, {sum(g['values'] for g in groups) / 1e9:.2f} G values")


if __name__ == "__main__":
    {"get": get, "build": build}[sys.argv[1]](Path(sys.argv[2]))