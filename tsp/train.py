"""Pretraining on synthetic recordings and, with --recorded, on public ones (tsp.corpus). No CAFE file is read.

    python -m tsp.train --out runs/a --base blocks --scratch                         # from random weights
    python -m tsp.train --out runs/b --base weights/Timestral-28M                    # the same network from released weights
    python -m tsp.train --out runs/c --base blocks --scratch --loops 2 --off classes,faults

Steps alternate between two kinds of batch: families of systems with their future (events, classes) and normal recordings
with faulty ones (faults). Written to --out: model.safetensors (moving average of the weights), config.json, train.json."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from . import readout
from .backbone import TimestralEncoder, pool
from .generator import Draw, damaged, in_units, recordings
from .model import PhysConfig, PhysEncoder
from .objectives import HORIZON, WEIGHTS, Objectives, second_view
from .recorded import Recorded

SENSORS = (1, 1, 2, 3, 4, 6, 8)
LENGTHS, SHARES = (512, 256, 1024, 2048), (0.7, 0.15, 0.1, 0.05)
VARIANTS, EACH, LARGE = 4, 16, 64            # recordings per family: 64, or 256 in a share of the steps (--large)
NORMAL, HELD, FAULTY = 48, 16, 16            # recordings per family of a batch with faults


def with_gaps(g: torch.Generator, x: torch.Tensor, share: float = 0.05) -> torch.Tensor:
    """Some sensors miss a part of the recording."""
    n, c, t = x.shape
    u = torch.rand((n, c, 3), generator=g, device=x.device)
    clock, begin = torch.arange(t, device=x.device), u[..., 1:2] * t
    gap = (clock >= begin) & (clock < begin + u[..., 2:] * t / 2) & (u[..., :1] < share)
    return x.masked_fill(gap, float("nan"))


class Teacher:
    """A frozen released Timestral: mean and last patch of its quarter block, the stream it uses for target variates."""

    def __init__(self, folder, device):
        n = len(json.loads((Path(folder) / "config.json").read_text())["block_schedule"])
        self.block = -(-n // 4)
        self.net = TimestralEncoder.from_pretrained(folder, self.block).to(device).requires_grad_(False)
        self.width = 2 * self.net.dim

    @torch.no_grad()
    def __call__(self, x):
        states, holds = self.net(torch.cat((x.new_zeros(*x.shape[:2], 32), x), -1), False, (self.block,))
        h, holds = states[self.block].float()[:, :, 1:], holds[:, :, 1:]
        return torch.cat((pool(h, holds, "mean"), pool(h, holds, "last")), -1)


class Trainer:
    def __init__(self, a):
        self.a, self.device = a, torch.device(a.device)
        torch.manual_seed(a.seed)
        self.rng = np.random.default_rng(a.seed)
        self.g = torch.Generator(device=self.device).manual_seed(a.seed)
        options = dict(depth=a.depth, loops=a.loops, filters=a.filters, level=not a.no_level, reads=tuple(a.reads), hold=a.hold,
                       widths=tuple(a.widths), octaves=a.octaves, level_on=a.level_on, across=a.across)
        if a.start:
            self.net = PhysEncoder(PhysConfig.load(Path(a.start) / "config.json"))
            self.net.load_state_dict(load_file(Path(a.start) / "model.safetensors"))
            self.net.to(self.device)
            if self.net.config.widths != tuple(a.widths):
                if self.net.config.widths[:2] != tuple(a.widths[:2]):
                    raise ValueError("only the last of the widths of a trained run can change")
                spread = readout.measure(self.net, readout.families(a.recorded, readout.BATCHES, device=self.device))
                self.net = readout.reread(self.net, *spread, a.widths[2])
        else:
            self.net = PhysEncoder.from_timestral(a.base, pretrained=not a.scratch, **options).to(self.device)
        for name, p in self.net.named_parameters():
            p.requires_grad_(name.startswith("neck.") or not a.only_readout)
        self.teacher = Teacher(a.teacher, self.device) if a.teacher else None
        self.recorded = Recorded(a.recorded, self.device, a.seed) if a.recorded else None
        weights = {k: float(v) for k, v in (w.split("=") for w in a.weights)} | {k: 0.0 for k in a.off}
        if self.teacher and "teacher" not in weights:
            weights["teacher"] = 0.5
        self.objectives = Objectives(sum(self.net.config.widths), weights, self.teacher.width if self.teacher else 0).to(self.device)
        self.optimiser = torch.optim.AdamW(self.groups(), betas=(0.9, 0.98), weight_decay=a.decay, fused=self.device.type == "cuda")
        with torch.no_grad(), self.precision():
            None if a.start else self.net.calibrate(self.systems(max(a.lengths or LENGTHS[:1]), max(a.sensors[:1] + [min(4, max(a.sensors))]))[2])
        self.average = copy.deepcopy(self.net).requires_grad_(False)
        if a.compile:
            for layer in self.net.layers:
                layer.compile(dynamic=True)
        self.step = 0

    def groups(self):
        """Released blocks at --base-rate, everything else at --rate; no decay on gains, norms and offsets."""
        base_rate = self.a.rate if self.a.scratch else self.a.base_rate
        out = []
        for group in self.net.parameter_groups(self.a.rate, base_rate) + [{"params": list(self.objectives.parameters()), "peak": self.a.rate}]:
            for matrix in (True, False):
                chosen = [p for p in group["params"] if p.requires_grad and (p.dim() >= 2) == matrix]
                if chosen:
                    out.append({"params": chosen, "peak": group["peak"], **({} if matrix else {"weight_decay": 0.0})})
        return out

    def precision(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def rate(self):
        """Linear warm-up over the first tenth (at most 1,000 steps), then a cosine to zero."""
        warm = max(1, min(1000, self.a.steps // 10))
        s = self.step
        return s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, self.a.steps - warm)))

    # -------------------------------------------------------------------------------------------- batches
    def families(self, each, c, t):
        return max(1, int(self.a.tokens // (each * c * t / self.net.patch)))

    def each(self, t, c) -> int:
        """Recordings per variant: the heads of a frozen encoder are fitted to a few dozen up to thousands of recordings."""
        fits = VARIANTS * LARGE * c * t / self.net.patch <= self.a.tokens
        return LARGE if self.a.large and fits and self.rng.random() < self.a.large else EACH

    def systems(self, t, c):
        """families x variants x each recordings of t samples and the next HORIZON samples, raw"""
        each = self.each(t, c)
        e = self.families(VARIANTS * each, c, t)
        d = Draw(self.g, e, VARIANTS, each)
        (x,) = in_units(d, recordings(d, c, t + HORIZON))
        return e, d, x[..., :t], x[..., t:]

    def damaged(self, t, c):
        """families x (NORMAL + HELD normal recordings, FAULTY others with a fault), raw"""
        e = self.families(NORMAL + HELD + FAULTY, c, t)
        return e, damaged(self.g, e, NORMAL, HELD, FAULTY, c, t, self.a.worn)

    # -------------------------------------------------------------------------------------------- one step
    def losses(self):
        c, o = int(self.rng.choice(self.a.sensors)), self.objectives
        future = told = label = None
        t = int(self.rng.choice(self.a.lengths) if self.a.lengths else self.rng.choice(LENGTHS, p=SHARES))
        while t > 256 and VARIANTS * EACH * c * t / self.net.patch > 2 * self.a.tokens:            # many sensors: shorter
            t //= 2
        u, source = self.rng.random(), self.recorded
        real = source is not None and u < self.a.recorded_share + self.a.labelled_share
        if real and u >= self.a.recorded_share:
            m = VARIANTS * self.each(t, c)
            e = self.families(m, c, t)
            x, label, count = source.labelled(e, m, c, t)
        elif o.on("faults") and self.rng.random() < self.a.fault_steps:
            t = 256
            e = self.families(NORMAL + HELD + FAULTY, c, t)
            x = source.damaged(e, NORMAL, HELD, FAULTY, c, t) if real else self.damaged(t, c)[1]
        elif real:
            each = self.each(t, c)
            e = self.families(VARIANTS * each, c, t)
            x, told = source.systems(e, VARIANTS, each, c, t + HORIZON)
            x, future = x[..., :t], x[..., t:].clamp(-1e8, 1e8)
        else:
            e, _, x, future = self.systems(t, c)
        x = x.clamp(-1e8, 1e8)
        with self.precision():
            z = self.net(with_gaps(self.g, x))
            view = self.net(second_view(self.g, x)) if o.on("contrast") else None
            teacher = self.teacher(x) if self.teacher else None
        z, view = z.float(), None if view is None else view.float()
        out = o.shared(z, x, view, future, teacher)
        if label is not None:
            out |= o.labelled(z, label, count, x, self.g)
        elif future is None:
            out |= o.faults(z, e, NORMAL, HELD, "faults recorded" if real else "faults")
        else:
            out |= o.systems(z, future, self.g, e, VARIANTS, told, x)
        return out

    def train_step(self):
        self.step += 1
        for group in self.optimiser.param_groups:
            group["lr"] = group["peak"] * self.rate()
        losses = self.losses()
        total = self.objectives.total(losses)
        self.optimiser.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for g in self.optimiser.param_groups for p in g["params"]], 1.0)
        if torch.isfinite(norm):                                     # a batch without a finite gradient is skipped and counted
            self.optimiser.step()
        keep = min(self.a.average, (1 + self.step) / (10 + self.step))
        with torch.no_grad():
            for old, new in zip(self.average.state_dict().values(), self.net.state_dict().values()):
                old.lerp_(new, 1 - keep) if old.is_floating_point() else old.copy_(new)
        return {k: v.detach() for k, v in losses.items()} | {"skipped": (~torch.isfinite(norm)).float()}

    def save(self, folder, record):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous().cpu() for k, v in self.average.state_dict().items()}, folder / "model.safetensors", metadata={"format": "pt"})
        self.net.config.save(folder / "config.json")
        (folder / "train.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")

    def run(self):
        a, log, seen, start = self.a, [], {}, time.time()
        for _ in range(a.steps):
            for k, v in self.train_step().items():
                seen.setdefault(k, []).append(v)
            if self.step % a.log == 0 or self.step == a.steps:
                line = {"step": self.step, "minutes": round((time.time() - start) / 60, 2)}
                line |= {k: round(float(torch.stack(v).mean()), 4) for k, v in seen.items()}
                if self.device.type == "cuda":
                    line["GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
                log.append(line)
                seen = {}
                print(json.dumps(line), flush=True)
            if a.snapshot and self.step % a.snapshot == 0 and self.step < a.steps:
                self.save(Path(a.out) / f"step{self.step}", {"args": vars(a), "log": log})
        self.save(a.out, {"args": vars(a), "log": log, "parameters": sum(p.numel() for p in self.net.parameters())})


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--base", help="folder with the config.json of the blocks, and the released weights without --scratch")
    p.add_argument("--scratch", action="store_true", help="random weights instead of the released ones")
    p.add_argument("--start", help="folder of a trained run to go on from; its readout is reduced to --widths (tsp/readout.py)")
    p.add_argument("--only-readout", action="store_true", help="train the linear map of the readout, every other weight stays")
    p.add_argument("--depth", type=int, default=4); p.add_argument("--loops", type=int, default=1)
    p.add_argument("--hold", type=int, default=2); p.add_argument("--filters", type=int, default=32)
    p.add_argument("--no-level", action="store_true"); p.add_argument("--reads", type=int, nargs="*", default=[])
    p.add_argument("--across", type=int, help="blocks, from the last, that also read across sensors (default: as in the base)")
    p.add_argument("--widths", type=int, nargs=3, default=[96, 96, 64], help="values per sensor from mean, maximum, last patch")
    p.add_argument("--level-on", choices=("all", "last", "own"), default="all",
                   help="what receives the level: all patches, the last one, or a token of its own that no patch sees")
    p.add_argument("--octaves", type=int, default=9, help="octaves of the periodic codes of the level")
    p.add_argument("--teacher", help="folder of a released Timestral to distil")
    p.add_argument("--weights", nargs="*", default=[], metavar="objective=weight", help=f"defaults: {WEIGHTS}")
    p.add_argument("--off", type=lambda s: s.split(","), default=[], help="objectives to leave out, comma-separated")
    p.add_argument("--steps", type=int, default=8000); p.add_argument("--tokens", type=int, default=65536)
    p.add_argument("--rate", type=float, default=1e-3); p.add_argument("--base-rate", type=float, default=2e-4)
    p.add_argument("--decay", type=float, default=0.05); p.add_argument("--average", type=float, default=0.999)
    p.add_argument("--large", type=float, default=0.0, help="share of the families that hold 256 recordings instead of 64")
    p.add_argument("--worn", type=float, default=0.0, help="share of the families with faults whose normal state changes with time")
    p.add_argument("--recorded", help="folder built by tsp.corpus: public recordings join the synthetic ones")
    p.add_argument("--recorded-share", type=float, default=0.4, help="share of the steps on series of it")
    p.add_argument("--labelled-share", type=float, default=0.2, help="share of the steps on its labelled recordings")
    p.add_argument("--fault-steps", type=float, default=0.35); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sensors", type=int, nargs="+", default=list(SENSORS), help="numbers of sensors to draw from")
    p.add_argument("--lengths", type=int, nargs="+", help=f"window lengths to draw from (default {LENGTHS} with shares {SHARES})")
    p.add_argument("--log", type=int, default=200); p.add_argument("--snapshot", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="compile the blocks: slower start, faster steps")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = arguments()
    if (Path(args.out) / "model.safetensors").exists():
        raise SystemExit(f"{args.out} holds a finished network")
    torch.set_float32_matmul_precision("high")
    Trainer(args).run()
