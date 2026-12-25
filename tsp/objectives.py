"""What the encoder learns from synthetic recordings. Every objective acts on the released embedding, 256 values per sensor.

Tasks on families of systems, solved in closed form inside the loss. A frozen encoder is judged by simple heads fitted to
its embedding on a new dataset; here every family is such a dataset, and the loss is the error those heads make:
  events    ridge regression says whether a sensor will pass a level within the next samples (error on left-out recordings)
  classes   ridge classifier tells the variants of a system apart (left-out recordings)
  faults    distance to the nearest normal recordings, Mahalanobis with shrinkage, ranks faulty above normal ones
  recall    ridge regression reads classical statistics of the recordings, in units of their spread within the family: the
            level (recall), the descriptors and the filter responses listed below (recall_describe, recall_kernels), and the
            responses of random filters drawn anew at every step (recall_fresh). Level statistics alone predict events as
            well as the best published encoders do, and filter responses add to our encoder on classification, so a linear
            head must be able to read them within a dataset

Targets shared by all recordings, predicted by one linear map, so that they stay readable without a nonlinear head:
  future    level, extremes and spread of the next 16, 64 and 256 samples
  describe  level, local means, spread, autocorrelation, spectrum and distribution of the recording
  kernels   share of positive values and maximum of fixed random filters (the features of ROCKET, Dempster et al. 2020)
  teacher   pooled hidden states of a frozen released Timestral

Structure of the space:
  contrast  two views of a recording are recognised among all recordings of the batch
  spreading embeddings keep a distance to their nearest neighbour (KoLeo, Sablayrolles et al. 2019)
The last two follow Kabosu-0.6M (Apache-2.0, G. R. Phocco Cáceres)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

RECALL = ("recall", "recall_describe", "recall_kernels", "recall_fresh")
WEIGHTS = dict(events=1.0, classes=0.5, faults=0.5, future=0.25, describe=0.5, kernels=0.5, teacher=0.0, contrast=0.25,
               spreading=0.05) | {k: 0.0 for k in RECALL}
RECORDED = {"events recorded": "events", "series": "classes", "labelled": "classes", "faults recorded": "faults"}   # same weight as
HORIZON = 256


# ------------------------------------------------------------------------------------------------ closed-form heads
def gram(z: Tensor) -> Tensor:
    """Embeddings [E, n, D] of E datasets -> Gram matrices [E, n, n] of their standardised columns, mean diagonal 1."""
    std, mean = torch.std_mean(z, 1, keepdim=True, unbiased=False)
    z = (z - mean) / std.clamp_min(1e-3)
    return z @ z.mT / z.shape[-1]


def left_out_errors(K: Tensor, y: Tensor, strength: Tensor) -> Tensor:
    """Error of a ridge regression with intercept on every row when fitted on all other rows (exact, one factorisation).
    K [E, n, n] centred, y [E, n, q] -> [E, n, q]"""
    n = K.shape[-1]
    G = torch.cholesky_inverse(torch.linalg.cholesky(K + strength * torch.eye(n, device=K.device, dtype=K.dtype)))
    r = strength * (G @ (y - y.mean(1, keepdim=True)))
    return r / (strength * G.diagonal(dim1=1, dim2=2)[..., None] - 1 / n)


def prefix_scores(normal: Tensor, other: Tensor, shrink: float = 0.1, k: int = 5) -> Tensor:
    """CAFE's anomaly head: features clipped to the range of the normal recordings [E, m, D] and standardised, covariance
    0.9 S + 0.1 I, mean distance to the k nearest normal recordings. other [E, q, D] -> [E, q]. A tenth of the gradient
    passes the clipping."""
    low, high = normal.detach().amin(1, keepdim=True), normal.detach().amax(1, keepdim=True)
    std, mean = torch.std_mean(normal, 1, keepdim=True, unbiased=False)
    std = std.clamp_min(1e-3)
    R = (normal - mean) / std
    Y = (torch.maximum(torch.minimum(other, high), low) + 0.1 * (other - other.detach()) - mean) / std
    m = R.shape[1]
    A = R @ R.mT + shrink * (m - 1) / (1 - shrink) * torch.eye(m, device=R.device, dtype=R.dtype)
    L = torch.linalg.cholesky(A)
    pr, py = (torch.linalg.solve_triangular(L, R @ v.mT, upper=False) for v in (R, Y))
    plain = Y.square().sum(-1)[..., None] + R.square().sum(-1)[:, None] - 2 * Y @ R.mT
    inside = py.square().sum(1)[..., None] + pr.square().sum(1)[:, None] - 2 * py.mT @ pr
    d = ((plain - inside) / shrink).clamp_min(1e-6).sqrt()
    return d.topk(min(k, m), -1, largest=False).values.mean(-1)


# ------------------------------------------------------------------------------------------------ targets
def event_labels(g: torch.Generator, future: Tensor, families: int, count: int = 12) -> tuple[Tensor, Tensor]:
    """future [n, c, h] -> targets [E, n / E, 2 count] and which of them can be scored [E, 2 count]. First +-1 labels: a value,
    the maximum, the minimum or the range up to a lead time passes a level that 5 to 50% of the recordings of the family
    pass; then the same quantities as ranks between -1 and 1."""
    dev, h = future.device, future.shape[-1]
    top, low = future.cummax(-1).values, future.cummin(-1).values
    views = torch.stack((future, -future, top, -low, top - low), 1).flatten(1, 2).unflatten(0, (families, -1))
    e, m, k, _ = views.shape
    which = torch.randint(k, (e, count), generator=g, device=dev)
    lead = torch.exp(math.log(h) * torch.rand((e, count), generator=g, device=dev)).long().clamp(1, h) - 1
    v = views[torch.arange(e, device=dev)[:, None], :, which, lead]                              # [E, count, m]
    order = v.argsort(-1)
    rate = 0.05 + 0.45 * torch.rand((e, count, 1), generator=g, device=dev)
    level = v.gather(-1, order).gather(-1, ((1 - rate) * m).long().clamp(0, m - 3))       # two positives or more
    y = v > level
    ok = (y.sum(-1) >= 2) & torch.isfinite(v).all(-1)
    rank = torch.empty_like(v).scatter_(-1, order, torch.linspace(-1, 1, m, device=dev).expand_as(v).contiguous())
    return torch.cat((2.0 * y - 1, rank), 1).mT, torch.cat((ok, ok), 1)


def standardise(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    std, mean = torch.std_mean(x, -1, keepdim=True, unbiased=False)
    std = std + 1e-6 * mean.abs() + 1e-9
    return (x - mean) / std, mean, std


def future_summary(past: Tensor, future: Tensor) -> Tensor:
    """[rows, T], [rows, H] -> [rows, 15] in units of the observed window"""
    _, mean, std = standardise(past)
    f, out = (future - mean) / std, []
    for h in (16, 64, 256):
        w = f[..., :h]
        out += [w.mean(-1).asinh(), w.amax(-1).asinh(), w.amin(-1).asinh(), torch.log(w.std(-1) + 1e-2), w[..., -1].asinh()]
    return torch.stack(out, -1)


def describe(x: Tensor) -> Tensor:
    """[rows, T] raw values -> [rows, 63] descriptors"""
    z, mean, std = standardise(x)
    t = x.shape[-1]
    raw = torch.cat((mean, std, x[..., -1:], x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)), -1)
    tail = [z[..., -k:] for k in (1, 4, 16, 64, t // 2)]
    quarters = z[..., -(t // 4 * 4):].unflatten(-1, (4, -1))
    lags = torch.stack([(z[..., k:] * z[..., :-k]).mean(-1) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)], -1)
    power = torch.fft.rfft(z * torch.hann_window(t, device=x.device)).abs().square()
    edges = torch.unique(torch.logspace(0, math.log2(t // 2 + 1), 13, base=2, device=x.device).round().long())
    bands = torch.stack([power[..., a:b].sum(-1) for a, b in zip(edges[:-1], edges[1:])], -1)
    bands = F.interpolate(torch.log(bands / (power.sum(-1, keepdim=True) + 1e-9) + 1e-5)[:, None], size=12, mode="linear")[:, 0]
    q = torch.tensor([0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98], device=x.device)
    order = z.sort(-1).values[..., (q * (t - 1)).long()]
    d = torch.diff(z, dim=-1)
    rough = torch.stack((torch.log(d.std(-1) + 1e-4), torch.log(d.abs().amax(-1) + 1e-4), (d.abs() < 1e-4).float().mean(-1),
                         (z[..., 1:] * z[..., :-1] < 0).float().mean(-1), z.pow(3).mean(-1).asinh(), torch.log(z.pow(4).mean(-1) + 1)), -1)
    return torch.cat((raw.asinh(), (1000 * raw).asinh(), torch.stack([w.mean(-1).asinh() for w in tail], -1),
                      torch.stack([torch.log(w.std(-1) + 1e-2) for w in tail[2:]], -1), quarters.mean(-1),
                      torch.log(quarters.std(-1) + 1e-2), lags, bands, order, rough), -1)


def levels(x: Tensor) -> Tensor:
    """[rows, T] raw values -> [rows, 22] in raw units: mean, spread, extremes and change of the last samples"""
    t = x.shape[-1]
    last = {k: x[..., -k:] for k in (1, 4, 16, 64, min(256, t), t)}
    out = [last[k].mean(-1) for k in (1, 4, 16, 64, min(256, t), t)] + [last[k].std(-1, unbiased=False) for k in (4, 16, 64, min(256, t), t)]
    out += [f(-1) for k in (16, 64, t) for f in (last[k].amin, last[k].amax)]
    return torch.stack(out + [x[..., -1] - x[..., -min(k, t)] for k in (2, 5, 17, 65, 257)], -1)


class Kernels(nn.Module):
    """Fixed random filters of 9 samples at six dilations on the standardised recording and on its differences."""

    def __init__(self, each: int = 24, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(6, 2 * each, 1, 9, generator=g)
        self.register_buffer("weight", w - w.mean(-1, keepdim=True), persistent=False)
        self.register_buffer("bias", torch.rand(6, 2 * each, generator=g) * 2 - 1, persistent=False)
        self.width = 6 * 2 * each * 2

    def forward(self, x: Tensor) -> Tensor:
        """[rows, T] -> [rows, width]"""
        z = standardise(x)[0]
        pair, out = torch.stack((z, standardise(torch.diff(z, dim=-1, prepend=z[..., :1]))[0]), 1), []
        for k, (w, b) in enumerate(zip(self.weight, self.bias)):
            y = F.conv1d(pair, w, b, padding=4 * 2 ** k, dilation=2 ** k, groups=2)
            out += [(y > 0).float().mean(-1), y.amax(-1).clamp_min(0).log1p()]
        return torch.cat(out, -1)


def fresh_responses(g: torch.Generator, x: Tensor, families: int, count: int = 64) -> Tensor:
    """x [E m, c, T] raw -> [E, m, c, 5 count]: responses to `count` random filters of 9 samples, at dilations drawn between 1
    and what the recording holds, on the standardised recordings and on their differences. The threshold of a filter is one of
    its own outputs in the family, as in MiniROCKET (Dempster et al. 2021); pooled as in MultiROCKET (Tan et al. 2022): share,
    mean, mean position and longest run of the values above it; and the maximum."""
    dev, t = x.device, x.shape[-1]
    z = standardise(x.flatten(0, 1))[0]
    pair, out = torch.stack((z, standardise(torch.diff(z, dim=-1, prepend=z[..., :1]))[0]), 1), []
    clock, scales = torch.arange(t, device=dev), 4
    for _ in range(scales):
        dilation = int(2 ** (torch.rand((), generator=g, device=dev) * math.log2(max(2.0, (t - 1) / 8))))
        w = torch.randn(count // scales, 1, 9, generator=g, device=dev)
        y = F.conv1d(pair, w - w.mean(-1, keepdim=True), padding=4 * dilation, dilation=dilation, groups=2)
        y = y.unflatten(0, (families, -1))                                                       # [E, m c, k, T]
        e, rows, k, _ = y.shape
        pick = [torch.randint(n, (e, k), generator=g, device=dev) for n in (rows, t)]
        level = y[torch.arange(e, device=dev)[:, None], pick[0], torch.arange(k, device=dev), pick[1]]
        y = y - level[:, None, :, None]
        above = y > 0
        n = above.sum(-1)
        run = clock - torch.where(above, -1, clock).cummax(-1).values.clamp_min(-1)
        out += [n / t, (y * above).sum(-1) / (n + 1), (clock * above).sum(-1) / (n + 1) / t, (run * above).amax(-1) / t,
                y.amax(-1)]
    return torch.cat(out, -1).unflatten(1, (-1, x.shape[1]))


def recall_error(K: Tensor, y: Tensor, strength: Tensor) -> Tensor:
    """Centred Gram matrices K [E, m, m] of embeddings and statistics y [E, m, q] of the same recordings -> mean error of a
    ridge regression that predicts them for every left-out recording, in units of their spread within the family (1 = nothing
    read)."""
    with torch.no_grad():
        std, mean = torch.std_mean(y, 1, keepdim=True, unbiased=False)
        varies = std > 1e-5 * mean.abs() + 1e-12
        y = torch.where(varies, (y - mean) / std.clamp_min(1e-12), 0.0).clamp(-6, 6)
    missed = left_out_errors(K, y, strength).square().mean(1).clamp(1e-4, 4).sqrt()
    return (missed * varies[:, 0]).sum() / varies.sum().clamp_min(1)


class Probe(nn.Module):
    """One linear map from the standardised embedding to standardised targets; the loss is the share of variance missed."""

    def __init__(self, width: int, targets: int):
        super().__init__()
        self.input, self.target = (nn.BatchNorm1d(k, affine=False) for k in (width, targets))
        self.map = nn.Linear(width, targets)

    def forward(self, z: Tensor, y: Tensor) -> Tensor:
        return F.mse_loss(self.map(self.input(z)), self.target(y).clamp(-6, 6))


# ------------------------------------------------------------------------------------------------ views
def second_view(g: torch.Generator, x: Tensor) -> Tensor:
    """A crop of 60 to 100% stretched to full length, a small change of gain and a little noise."""
    n, c, t = x.shape

    def uni(*shape):
        return torch.rand(shape, generator=g, device=x.device)
    long = (0.6 + 0.4 * uni(n, 1, 1)) * (t - 1)
    at = uni(n, 1, 1) * (t - 1 - long) + torch.linspace(0, 1, t, device=x.device) * long
    low = at.floor().long().clamp(0, t - 1)
    i, j = low.expand(-1, c, -1), (low + 1).clamp(max=t - 1).expand(-1, c, -1)
    y = x.gather(-1, i) * (1 - (at - low)) + x.gather(-1, j) * (at - low)
    y = y * torch.exp(0.1 * torch.randn((n, c, 1), generator=g, device=x.device))
    return y + torch.randn(y.shape, generator=g, device=x.device) * y.std(-1, keepdim=True) * 0.1 * uni(n, 1, 1)


def contrast(a: Tensor, b: Tensor, temperature: float = 0.1) -> Tensor:
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    s, i = a @ b.T / temperature, torch.arange(len(a), device=a.device)
    return (F.cross_entropy(s, i) + F.cross_entropy(s.T, i)) / 2


def spreading(z: Tensor) -> Tensor:
    z = F.normalize(z, dim=-1)
    with torch.no_grad():
        near = (z @ z.T).fill_diagonal_(-2).argmax(1)
    return -torch.log((z - z[near]).norm(dim=-1) + 1e-6).mean()


# ------------------------------------------------------------------------------------------------ all together
class Objectives(nn.Module):
    def __init__(self, width: int, weights: dict | None = None, teacher_width: int = 0):
        super().__init__()
        self.weights = WEIGHTS | (weights or {})
        self.kernels = Kernels()
        sizes = dict(future=15, describe=63, kernels=self.kernels.width, teacher=teacher_width)
        self.probes = nn.ModuleDict({k: Probe(width, n) for k, n in sizes.items() if n and self.weights[k]})
        self.strength = nn.Parameter(torch.log(torch.tensor([0.3, 0.3])))                        # events, classes
        self.sharpness = nn.Parameter(torch.tensor(1.0))
        self.strength_recorded = nn.Parameter(torch.log(torch.tensor([0.3, 0.3, 0.3])))           # events, series, labelled
        self.sharpness_recorded = nn.Parameter(torch.tensor([1.0, 1.0]))                          # series, labelled
        if any(self.weights[k] for k in RECALL):
            self.strength_recall = nn.Parameter(torch.log(torch.full((len(RECALL),), 0.1)))
        self.known = {}                                                   # statistics of the recordings of this step
        self.view_head = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 128))

    def on(self, name: str) -> bool:
        return bool(self.weights.get(name))

    def total(self, losses: dict[str, Tensor]) -> Tensor:
        return sum(self.weights[RECORDED.get(k, k)] * v for k, v in losses.items())

    def shared(self, z: Tensor, x: Tensor, view: Tensor | None, future: Tensor | None = None, teacher: Tensor | None = None) -> dict:
        """Objectives on single sensors. z and view [n, c, D], x [n, c, T] raw"""
        rows, x, out = z.flatten(0, 1), x.flatten(0, 1), {}
        targets = dict(describe=lambda: describe(x), kernels=lambda: self.kernels(x),
                       future=lambda: future_summary(x, future.flatten(0, 1)), teacher=lambda: teacher.flatten(0, 1))
        self.known = {}
        for k, probe in self.probes.items():
            if (k != "future" or future is not None) and (k != "teacher" or teacher is not None):
                with torch.no_grad():
                    y = self.known[k] = targets[k]()
                out[k] = probe(rows, y)
        if view is not None:
            out["contrast"] = contrast(self.view_head(rows), self.view_head(view.flatten(0, 1)))
        if self.on("spreading"):
            out["spreading"] = spreading(rows)
        return out

    def systems(self, z: Tensor, future: Tensor, g: torch.Generator, families: int, variants: int, told: Tensor | None = None,
                past: Tensor | None = None) -> dict:
        """Events and classes on families x variants x recordings, and recall. z [n, c, D], future [n, c, H], past [n, c, T].
        told [families]: given for recorded series, whose variants are different series only where it is True."""
        K, out = gram(z.flatten(1).unflatten(0, (families, -1))), {}
        strength = (self.strength if told is None else self.strength_recorded).clamp(math.log(1e-3), math.log(30)).exp()
        sharpness = self.sharpness if told is None else self.sharpness_recorded[0]
        if self.on("events"):
            y, ok = event_labels(g, future, families)
            missed = left_out_errors(K, y, strength[0]).square().mean(1) / y.var(1, unbiased=False).clamp_min(1e-3)
            out["events"] = (missed.clamp(max=4) * ok).sum() / ok.sum().clamp_min(1)
        if past is not None:
            out |= self.recall(K, past, g)
        if self.on("classes") and variants > 1:
            label = torch.arange(variants, device=z.device).repeat_interleave(K.shape[1] // variants)
            y = (2.0 * F.one_hot(label) - 1).expand(families, -1, -1)
            guess = (y - left_out_errors(K, y, strength[1])) * sharpness.clamp(-1, 4).exp()
            if told is None:
                out["classes"] = F.cross_entropy(guess.flatten(0, 1), label.repeat(families))
            else:
                loss = F.cross_entropy(guess.flatten(0, 1), label.repeat(families), reduction="none").unflatten(0, (families, -1)).mean(1)
                out["series"] = (loss * told).sum() / told.sum().clamp_min(1)
        return out if told is None else {{"events": "events recorded"}.get(k, k): v for k, v in out.items()}

    def recall(self, K: Tensor, x: Tensor, g: torch.Generator, columns: int = 128) -> dict:
        """How well a linear head reads classical statistics of x [E m, c, T] within each family; K [E, m, m]."""
        rows, out = x.flatten(0, 1), {}
        make = dict(recall=levels, recall_describe=describe, recall_kernels=self.kernels)
        for i, name in enumerate(RECALL):
            if self.on(name):
                with torch.no_grad():
                    if name == "recall_fresh":
                        y = fresh_responses(g, x, len(K)).flatten(2)
                    else:
                        y = self.known.get(name.removeprefix("recall_"))
                        y = make[name](rows) if y is None else y
                        if y.shape[1] > columns:
                            y = y[:, torch.randperm(y.shape[1], generator=g, device=y.device)[:columns]]
                        y = y.float().unflatten(0, (len(K), -1, x.shape[1])).flatten(2)
                out[name] = recall_error(K, y, self.strength_recall[i].clamp(math.log(1e-3), math.log(30)).exp())
        return out

    def labelled(self, z: Tensor, label: Tensor, count: Tensor, past: Tensor | None = None, g: torch.Generator | None = None) -> dict:
        """Classes of labelled recordings, and recall. z [families x m, c, D], label [families, m] from 0, count [families]
        classes, past [families x m, c, T]"""
        K, k = gram(z.flatten(1).unflatten(0, (len(label), -1))), int(count.max())
        y = 2.0 * F.one_hot(label, k) - 1
        strength = self.strength_recorded[2].clamp(math.log(1e-3), math.log(30)).exp()
        guess = (y - left_out_errors(K, y, strength)) * self.sharpness_recorded[1].clamp(-1, 4).exp()
        guess = guess.masked_fill(torch.arange(k, device=z.device) >= count[:, None, None], -1e4)
        out = {"labelled": F.cross_entropy(guess.flatten(0, 1), label.flatten())}
        return out if past is None else out | self.recall(K, past, g)

    def faults(self, z: Tensor, families: int, normal: int, held: int, name: str = "faults") -> dict:
        """z [families x (normal + held + faulty), c, D]: a normal recording should lie closer than a faulty one."""
        z = z.flatten(1).unflatten(0, (families, -1))
        s = prefix_scores(z[:, :normal], z[:, normal:]).log()
        gap = s[:, held:, None] - s[:, None, :held]
        return {name: F.softplus(-gap / 0.1).mean() * 0.1}
