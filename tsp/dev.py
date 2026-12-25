"""Development scores: which model and which readout to keep, without a single CAFE test row of the split being scored.

C   the training rows of the first official split, cut into stratified folds
FE  the purged training rows of the first official fold, cut into three folds of whole blocks (whole units where the
    official folds never divide a unit); training rows closer in time to a scored row than in the official folds are left
    out. Without that, neighbours in time reward whatever recognises the moment of a recording, above all its level
A   CAFE has no validation material (the prefix of a series is all normal): external series, see external.py

Heads, metrics and chance normalisation are CAFE's own functions. Datasets whose official splits are cross-validated
reuse their rows across splits, so there "training rows" are test rows of another split; the same holds for the validation
vote of the CAFE report."""
from __future__ import annotations

import time
import types
import warnings

import numpy as np
from cafe import data
from cafe.embed import c_input
from cafe.heads import c as HC
from cafe.heads import fe as HF


SMALL, REPEATS = 300, 10                             # a set with fewer rows is cut into folds ten times
ROWS_FE = 12000                                      # event rows; two thirds are the 8,000 training rows of the official head


# ------------------------------------------------------------------------------------------------ development sets
class CSet:
    """Training rows of a classification dataset; at most max_rows, classes kept in proportion."""
    task = "C"

    def __init__(self, id_: str, root=None, max_rows: int = 1500, folds: int = 5, seed: int = 0):
        d = data.load_c(id_, root)
        rows = np.asarray(d["splits"][0][0])
        y = d["y"][rows]
        if len(rows) > max_rows:
            from sklearn.model_selection import train_test_split
            rows, _ = train_test_split(rows, train_size=max_rows, stratify=y, random_state=seed)
            rows = np.sort(rows)
            y = d["y"][rows]
        self.id, self.series, self.y = id_, [d["X"][i] for i in rows], y
        self.n_classes, self.channels, self.n = d["n_classes"], d["n_channels"], len(rows)
        self.k = int(min(folds, max(2, np.unique(y, return_counts=True)[1].min())))

    def batches(self, enc, size: int):
        """(rows, input [n, C, T]) under CAFE's input rule, equal lengths together."""
        x, groups = [c_input(enc, s) for s in self.series], {}
        for i, s in enumerate(x):
            groups.setdefault(s.shape, []).append(i)
        for shape, idx in groups.items():
            step = max(1, size // (shape[0] * shape[1]))
            for a in range(0, len(idx), step):
                yield np.asarray(idx[a:a + step]), np.stack([x[i] for i in idx[a:a + step]])

    def __getstate__(self):                       # what a head worker needs: no recordings
        return {k: v for k, v in self.__dict__.items() if k != "series"}

    @property
    def parts(self) -> int:                       # folds that can be scored on their own
        return self.k * (REPEATS if self.n < SMALL else 1)

    def score(self, F: np.ndarray, part: int | None = None) -> float:
        from sklearn.model_selection import StratifiedKFold
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(self.parts) if part is None else [part]:
                fit, held = list(StratifiedKFold(self.k, shuffle=True, random_state=i // self.k).split(F, self.y))[i % self.k]
                p = HC.predict_split(F, self.y[fit], fit, held, self.channels, False)
                out.append(HC.norm_k(HC.bacc_counts(self.y[held], p), self.n_classes))
        return float(np.mean(out))


def nearest(rec: np.ndarray, t: np.ndarray, rows: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Samples between each of `rows` and the nearest of `others` in the same recording, inf without one."""
    out = np.full(len(rows), np.inf)
    for r in np.unique(rec[rows]):
        mine, theirs = rec[rows] == r, np.sort(t[others[rec[others] == r]])
        if len(theirs):
            i = np.searchsorted(theirs, t[rows[mine]])
            out[mine] = np.minimum(np.abs(theirs[i.clip(0, len(theirs) - 1)] - t[rows[mine]]), np.abs(theirs[(i - 1).clip(0)] - t[rows[mine]]))
    return out


class FESet:
    """Training rows of the first fold of an event dataset, in three folds; at most max_rows."""
    task = "FE"

    def __init__(self, id_: str, root=None, max_rows: int = ROWS_FE, seed: int = 0):
        ds = self.ds = data.FEData(id_, root)
        unit, rec, t = (ds.rows[k].to_numpy().astype(np.int64) for k in ("unit", "recording", "t_rec"))
        rows, official = ds.train_rows(0, 0, ds.n), range(int(ds.folds.max()) + 1)
        whole = len(np.unique(unit)) > 1 and all(len(np.unique(ds.folds[unit == u])) == 1 for u in np.unique(unit))
        gap = min(nearest(rec, t, ds.train_rows(k, 0, ds.n), np.flatnonzero(ds.folds == k)).min() for k in official)
        folds = HF._inner_folds((unit if whole else ds.block)[rows])
        if len(rows) > max_rows:
            kept = np.sort(np.random.default_rng(seed).choice(len(rows), max_rows, replace=False))
            rows, folds = rows[kept], folds[kept]
        self.apart = [nearest(rec, t, rows, rows[folds == k]) >= gap for k in range(3)]
        self.id, self.idx, self.n, self.channels, self.kept, self.gap = id_, rows, len(rows), ds.channels, ds.kept, gap
        self.y = {kind: ds.labels(kind)[rows] for kind in ("point", "window")}
        self.block, self.folds = ds.block[rows], folds
        self.strata = HF.strata(types.SimpleNamespace(folds=self.folds, rows=ds.rows.iloc[rows], recordings=ds.recordings,
                                                      card=ds.card))

    def labels(self, kind):
        return self.y[kind]

    def train_rows(self, fold, seed, max_train=8000):
        rows = np.flatnonzero((self.folds != fold) & self.apart[fold])
        return np.sort(np.random.default_rng(1000 * seed + fold).choice(rows, min(max_train, len(rows)), replace=False))

    def batches(self, enc, size: int):
        step = max(1, size // (len(self.channels) * data.CONTEXT))
        for a in range(0, self.n, step):
            yield np.arange(a, min(self.n, a + step)), self.ds.contexts(self.idx[a:a + step])

    def score(self, F: np.ndarray) -> float:
        """Mean over the kept lead times of the AUROC within strata, as in the official cell."""
        import torch
        head = predict_events if torch.cuda.is_available() else HF.predict
        p, y, zero = head(self, F, 0), self.labels("point").astype(bool), np.zeros(self.n, np.int64)
        out = []
        for j in self.kept:
            hit, pairs = HF._pair_counts(p[:, j].astype(np.float64), y[:, j], self.strata, zero, 1)
            out.append(hit[0, 0] / pairs[0, 0] if pairs[0, 0] > 0 else np.nan)
        return float(np.nanmean(out))


# ------------------------------------------------------------------------------------------------ CAFE's event head on the GPU
def predict_events(ds, F: np.ndarray, seed: int, max_train: int = 8000, device="cuda") -> np.ndarray:
    """The predictions of cafe.heads.fe.predict: the same rows, columns, projections and penalties, solved with Cholesky
    factors on the GPU instead of eigenvectors on the CPU."""
    import torch
    F = torch.from_numpy(np.nan_to_num(np.asarray(F, np.float32), nan=0.0, posinf=0.0, neginf=0.0)).to(device).double()
    Y = np.concatenate([ds.labels("point"), ds.labels("window")], 1).astype(bool)
    n_c, D = len(ds.channels), F.shape[1]
    wide = D > HF.W14 * n_c and HF.W14 * n_c < HF.DSTAR
    project = wide or D > HF.DSTAR
    P = torch.from_numpy(HF.proj_w(D, HF.W14 * n_c) if wide else HF.proj_rows(0, D)).to(device).double() if project else None
    q = torch.tensor([0.001, 0.999], device=device, dtype=torch.float64)
    pred = np.zeros(Y.shape, np.float32)
    for k in range(int(ds.folds.max()) + 1):
        te, tr = np.flatnonzero(ds.folds == k), ds.train_rows(k, seed, max_train)
        if len(te) == 0 or len(tr) < 50:
            continue
        Z, new = F[torch.from_numpy(tr).to(device)], F[torch.from_numpy(te).to(device)]
        low, high = torch.cat([torch.quantile(part, q, 0) for part in Z.split(1024, 1)], 1)
        Z, new = Z.clamp(low, high), new.clamp(low, high)
        std, mean = torch.std_mean(Z, 0, unbiased=False)
        std = torch.where(std < 1e-9, 1.0, std)
        Z, new = (Z - mean) / std, (new - mean) / std
        if project:
            Z, new = Z @ P, new @ P
        pred[te] = _ridge(Z, new, torch.from_numpy(Y[tr]).to(device), HF._inner_folds(ds.block[tr]), project).cpu().numpy()
    return pred.astype(np.float16).astype(np.float32)


def _ridge(Z, new, Y, inner, projected: bool):
    """Ridge with intercept on -1 / +1 labels, one penalty per label by AUROC in three inner folds. [n, D], [m, D] -> [m, labels]"""
    import torch
    n, D = Z.shape
    y, penalties = 2.0 * Y.double() - 1, torch.from_numpy(HF.ALPHAS).to(Z)
    if D >= n and (projected or D > HF.PRIMAL_MAX):                       # CAFE's kernel form scales the penalties
        penalties = penalties * (Z - Z.mean(0)).square().sum(1).mean() / n

    def fit(rows, at):
        """predictions [penalties, len(at), labels]"""
        A, r = Z[rows], y[rows]
        mu, base = A.mean(0), r.mean(0)
        A, r, B = A - mu, r - base, at - mu
        small = D <= len(A)
        G, b, B = (A.mT @ A, A.mT @ r, B) if small else (A @ A.mT, r, B @ A.mT)
        eye = torch.eye(len(G), device=G.device, dtype=G.dtype)
        return torch.stack([B @ torch.cholesky_solve(b, torch.linalg.cholesky(G + p * eye)) + base for p in penalties])

    def auroc(s, truth):
        rank = s.argsort(dim=1, stable=True).argsort(dim=1, stable=True).double() + 1
        pos, neg = truth.sum(0).double(), (~truth).sum(0).double()
        a = ((rank * truth).sum(1) - pos * (pos + 1) / 2) / (pos * neg)
        return torch.where((pos > 0) & (neg > 0), a, 0.5)
    inner = torch.from_numpy(inner).to(Z.device)
    best = sum(auroc(fit(inner != i, Z[inner == i]), Y[inner == i]) for i in range(3)).argmax(0)
    return fit(torch.ones_like(inner, dtype=torch.bool), new)[best, :, torch.arange(len(best), device=Z.device)].mT


# ------------------------------------------------------------------------------------------------ evaluation
def features(enc, dataset, size: int = 1 << 20) -> dict[str, np.ndarray]:
    """{readout: [rows, D]} for an encoder whose embed_all(x) returns {readout: [n, D]} in one forward pass."""
    out = {}
    for rows, x in dataset.batches(enc, size):
        for name, z in enc.embed_all(x).items():
            if name not in out:
                out[name] = np.empty((dataset.n, z.shape[1]), np.float32)
            out[name][rows] = z
    return out


def _score(job):
    from threadpoolctl import threadpool_limits
    dataset, F, part = job
    start = time.time()
    with threadpool_limits(1):
        return (dataset.score(F) if part is None else dataset.score(F, part)), time.time() - start


def evaluate(enc, datasets, pool=None, slow: float = 1e9) -> dict[str, dict[str, float]]:
    """{readout: {"task|id": score}}; the heads run in the given process pool, those of FE meanwhile on the GPU. Heads slower
    than `slow` seconds are named."""
    jobs = [(d, name, F, k) for d in datasets if d.task != "FE" for name, F in features(enc, d).items()
            for k in (range(d.parts) if hasattr(d, "parts") else [None])]
    jobs.sort(key=lambda j: -j[2].size * getattr(j[0], "n_classes", 0.1))                        # the longest first
    results, out = (pool.map if pool else map)(_score, [(d, F, k) for d, _, F, k in jobs]), {}
    for d in datasets:
        if d.task == "FE":
            for name, F in features(enc, d).items():
                out.setdefault(name, {})[d.task, d.id] = [d.score(F)]
    for (d, name, F, _), (s, t) in zip(jobs, results):
        out.setdefault(name, {}).setdefault((d.task, d.id), []).append(s)
        if t > slow:
            print(f"   {d.task}|{d.id}: {F.shape[0]} x {F.shape[1]}, {t:.0f}s", flush=True)
    return {name: {f"{d.task}|{d.id}": float(np.mean(s[d.task, d.id])) for d in datasets} for name, s in out.items()}
