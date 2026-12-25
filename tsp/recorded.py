"""Batches cut on the GPU from the recorded groups that tsp.corpus builds.

  systems   windows and their future from series of one group: 4 series x 16 windows
  damaged   a series as CAFE's anomaly task cuts it: normal windows spread over a first part, the others from a later part,
            some of them with a simulated fault. What changes between the two parts by itself is real
  labelled  64 recordings of up to eight classes of one dataset, stretched or averaged to a common length

Half of the families keep their raw values, the others get another unit and offset per channel."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .generator import disturb

CLASSES = 8                                          # at most, per family


class Group:
    def __init__(self, name: str, z, first: int):
        self.name, self.start = name, z["start"] + first
        self.channels, self.length, self.label = z["channels"], z["length"], z["label"]
        self.members = [np.flatnonzero(self.label == k) for k in range(self.label.max() + 1)]

    def __len__(self):
        return len(self.start)


class Recorded:
    def __init__(self, folder, device, seed: int = 0):
        self.device, self.rng = torch.device(device), np.random.default_rng(seed)
        self.g = torch.Generator(device=self.device).manual_seed(seed)
        self.groups, values, first = {"long": [], "labelled": []}, [], 0
        for file in sorted(Path(folder).glob("*.npz")):
            kind, name = file.stem.split("-", 1)
            with np.load(file) as z:
                self.groups[kind].append(Group(name, z, first))
                values.append(torch.from_numpy(z["values"]))
            first += len(values[-1])
        if not values:
            raise FileNotFoundError(f"no groups in {folder}")
        self.pool = torch.cat(values).to(self.device)

    # -------------------------------------------------------------------------------------------- choices
    def step(self, longest: float) -> float:
        """Samples of the series per sample of the window: mostly 1, sometimes a slower or a faster recording."""
        u, r = self.rng.random(), self.rng.random()
        s = 1.0 if u < 0.6 else (math.exp(-r * math.log(8)) if u < 0.8 else float(round(math.exp(r * math.log(8)))))
        return min(s, longest)

    def series(self, c: int, t: int) -> tuple[Group, np.ndarray, float]:
        """A group, its series that have c channels and hold four windows of t samples, and the step."""
        while True:
            group = self.groups["long"][self.rng.integers(len(self.groups["long"]))]
            fits = np.flatnonzero((group.channels >= c) & (group.length >= 4 * t))
            if len(fits):
                return group, fits, self.step(group.length[fits].min() / (4 * t))

    def cut(self, first: np.ndarray, length: np.ndarray, begin: np.ndarray, step: np.ndarray, t: int) -> Tensor:
        """first [n, c]: where the channels start in the pool. Row i holds the values at begin + step * (0 .. t - 1), straight
        lines between samples, averages of the samples passed over where step > 1. -> [n, c, t]"""
        k = max(1, math.ceil(step.max() - 1e-6))
        put = lambda a, kind: torch.as_tensor(a, dtype=kind).to(self.device, non_blocking=True)  # noqa: E731
        grid = (torch.arange(t * k, device=self.device, dtype=torch.float64) + 0.5) / k - 0.5
        at = put(begin, torch.float64)[:, None] + put(step, torch.float64)[:, None] * grid
        end = put(length, torch.float64)[:, None] - 1
        at = torch.minimum(at.clamp_min(0), end)
        low = torch.minimum(at.floor(), end - 1).long()
        w, i = (at - low).float()[:, None], put(first, torch.int64)[..., None] + low[:, None]
        return (self.pool[i] * (1 - w) + self.pool[i + 1] * w).unflatten(-1, (t, k)).mean(-1)

    def units(self, x: Tensor, families: int) -> Tensor:
        """Another unit and offset per channel for half of the families."""
        y = x.unflatten(0, (families, -1))
        e, c = families, x.shape[1]

        def rand(*shape):
            return torch.rand(shape, generator=self.g, device=self.device)
        std, mean = torch.std_mean(y, (1, 3), keepdim=True)
        unit = torch.exp(math.log(1e3) * (2 * rand(e, 1, c, 1) - 1)) * torch.where(rand(e, 1, c, 1) < 0.2, -1.0, 1.0)
        far = torch.randn((e, 1, c, 1), generator=self.g, device=self.device) * torch.exp(math.log(1e3) * rand(e, 1, c, 1) - math.log(10))
        other = ((y - mean) / (std + 1e-6 * mean.abs() + 1e-9) + far) * unit
        return torch.where(rand(e, 1, 1, 1) < 0.5, y, other).flatten(0, 1)

    # -------------------------------------------------------------------------------------------- batches
    def systems(self, families: int, variants: int, each: int, c: int, t: int) -> tuple[Tensor, Tensor]:
        """[families x variants x each, c, t] and which families have a different series per variant."""
        first, length, begin, step, told = [], [], [], [], []
        for _ in range(families):
            group, fits, s = self.series(c, t)
            told.append(len(fits) >= variants)
            chosen = self.rng.choice(fits, variants, replace=not told[-1])
            channel = self.rng.permutation(group.channels[chosen].min())[:c]
            for i in chosen:
                size, n = t * s, group.length[i]
                span = min(n, math.exp(self.rng.uniform(math.log(min(n, 8 * size)), math.log(n))))
                at = self.rng.uniform(0, n - span)
                begin.append(np.floor(at + self.rng.random(each) * (span - size)))
                first.append(np.broadcast_to(group.start[i] + channel * n, (each, c)))
                length.append(np.full(each, n)), step.append(np.full(each, s))
        x = self.cut(*(np.concatenate(a) for a in (first, length, begin, step)), t)
        return self.units(x, families), torch.tensor(told, device=self.device)

    def damaged(self, families: int, normal: int, held: int, faulty: int, c: int, t: int) -> Tensor:
        """families x (normal recordings of the first part, held normal ones and faulty ones of the later part), raw"""
        first, length, begin, step, w = [], [], [], [], normal + held + faulty
        for _ in range(families):
            group, fits, s = self.series(c, t)
            i = self.rng.choice(fits)
            size, n = t * s, group.length[i]
            early = math.exp(self.rng.uniform(math.log(1.5 * size), math.log(max(1.5 * size, n / 2))))
            late = math.exp(self.rng.uniform(math.log(1.5 * size), math.log(n - early)))
            at = self.rng.uniform(0, n - early - late)
            begin += [np.floor(at + np.linspace(0, early - size, normal)), np.floor(at + early + self.rng.random(held + faulty) * (late - size))]
            channel = self.rng.permutation(group.channels[i])[:c]
            first.append(np.broadcast_to(group.start[i] + channel * n, (w, c)))
            length.append(np.full(w, n)), step.append(np.full(w, s))
        x = self.cut(*(np.concatenate(a) for a in (first, length, begin, step)), t).unflatten(0, (families, w))
        std, mean = torch.std_mean(x[:, :normal], (1, 3), keepdim=True)
        std = std + 1e-6 * mean.abs() + 1e-9
        z = ((x[:, -faulty:] - mean) / std).clamp(-1e4, 1e4)                         # faults are sized in spreads of the normal part
        bad = disturb(self.g, z.flatten(0, 1), torch.roll(z, 1, 0).flatten(0, 1)).unflatten(0, (families, faulty))
        return self.units(torch.cat((x[:, :-faulty], bad * std + mean), 1).flatten(0, 1), families)

    def labelled(self, families: int, each: int, c: int, t: int) -> tuple[Tensor, Tensor, Tensor]:
        """[families x each, c, t], classes [families, each] numbered from 0, number of classes per family"""
        groups = [g for g in self.groups["labelled"] if g.channels.min() >= c and len(g) >= each]
        odds = np.array([min(1.0, len(g) / 500) ** 0.5 for g in groups])
        first, length, begin, step, label, count = [], [], [], [], [], []
        while len(label) < families:
            group = groups[self.rng.choice(len(groups), p=odds / odds.sum())]
            k = int(self.rng.integers(2, min(CLASSES, len(group.members)) + 1))
            chosen = self.rng.permutation(len(group.members))[:k]
            room, rows = each, []
            for j, m in enumerate(sorted(chosen, key=lambda m: len(group.members[m]))):          # small classes first
                take = min(len(group.members[m]), -(-room // (k - j)))
                rows += [(i, j) for i in self.rng.choice(group.members[m], take, replace=False)]
                room -= take
            if room:
                continue
            i, y = np.array(rows).T
            n = group.length[i]
            whole = n / t
            if n.min() > 1.5 * t and self.rng.random() < 0.5:                      # a part of long recordings at full resolution
                step.append(np.ones(each)), begin.append(np.floor(self.rng.random(each) * (n - t)))
            else:
                s = np.minimum(whole, 16.0)
                step.append(s), begin.append(0.5 * s - 0.5 + self.rng.random(each) * (n - s * t).clip(0))
            channel = self.rng.permutation(group.channels.min())[:c]
            first.append(group.start[i][:, None] + channel * n[:, None])
            length.append(n), label.append(y), count.append(k)
        x = self.cut(*(np.concatenate(a) for a in (first, length, begin, step)), t)
        return self.units(x, families), torch.as_tensor(np.stack(label), device=self.device), torch.tensor(count, device=self.device)
