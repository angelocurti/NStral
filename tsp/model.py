"""The first blocks of Timestral turned into an encoder of physical recordings.

One forward pass: raw recordings [B, C, T] (NaN = missing) -> one vector per channel [B, C, width]. Every change to the
released model can be switched off, and every added part starts at or near zero, so before training the network computes
the features of the released weights.

  stream    the native stream of known-future covariates: whole-window normalisation, attention both ways
  patch     32 / hold samples; hold = 2 starts as the released patch embedding on samples repeated twice, in closed form
  level     mean, spread, last value and range of every channel in raw units, embedded and added to its tokens
            (the released model normalises them away); periodic codes resolve small relative changes, 1013 from 1003.
            level_on = "own": they enter through one more token per channel, a copy of the last patch, that reads the
            patches and is read by none of them; the last part of the readout is taken from it
  filters   a dictionary of learned filters of 41 samples; every patch receives how strongly each one responds, on average
            and at most
  loops     the same blocks applied again with shared weights; extra rounds re-read the input tokens and enter through a
            gate that starts at zero
  readout   mean, maximum and last patch of a linear map of the final state (or of several blocks), widths[0] + widths[1]
            + widths[2] values per channel; CAFE keeps up to 256 values per channel and projects anything wider at random

Timestral's tokens have a size of about 10 and one dimension of its states can hold most of their energy. Added inputs
are therefore given in units of the tokens (`unit`), and the readout sees every dimension of the states standardised
with constants measured once on synthetic signals (calibrate)."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbone import Block, RMSNorm, ResidualBlock, rope_table

SCALES = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
FINE = (1.0, 1e3)                                    # scales of the periodic codes
SLOWEST = -3                                         # they turn 2^-3, 2^-2, ... times per unit of asinh
KERNEL = 41


@dataclass
class PhysConfig:
    base: str = "Timestral-5M"
    depth: int = 4                                   # blocks of the released model that are kept
    loops: int = 1
    hold: int = 2
    filters: int = 32
    level: bool = True
    level_on: str = "all"                            # what receives it: "all" patches, the "last" one, or an "own" token
    octaves: int = 9                                 # of the periodic codes of the level: 9 = up to 32 turns
    widths: tuple[int, int, int] = (96, 96, 64)      # mean, maximum, last patch
    reads: tuple[int, ...] = ()                      # blocks read besides the last one
    unit: float = 10.0                               # size of the tokens
    timestral: dict = field(default_factory=dict)    # config.json of the base

    @property
    def width(self) -> int:
        """values per channel"""
        return sum(self.widths)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "PhysConfig":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**d | {k: tuple(d[k]) for k in ("widths", "reads")})


class LevelEmbedding(nn.Module):
    """Mean, spread, last value, minimum and maximum of a channel in raw units, and its shape in units of the spread
    -> one vector per channel. In training the level of some channels can be hidden (a learned vector instead)."""

    def __init__(self, dim: int, eps: float, octaves: int = 9):
        super().__init__()
        self.register_buffer("scales", torch.tensor(SCALES), persistent=False)
        self.register_buffer("fine", torch.tensor(FINE), persistent=False)
        self.register_buffer("turns", 2 * math.pi * 2.0 ** (SLOWEST + torch.arange(octaves)), persistent=False)
        width = 5 * len(SCALES) + 4 + 5 * len(FINE) * octaves * 2
        self.net = nn.Sequential(nn.Linear(width, dim), nn.SiLU(), nn.Linear(dim, dim), RMSNorm(dim, eps))
        self.hidden = nn.Parameter(torch.zeros(dim))
        self.gain = nn.Parameter(torch.tensor(0.3))

    def codes(self, mean, std, last, low, high) -> Tensor:
        raw = torch.stack((mean, std, last, low, high), -1)[..., None]
        rel = torch.stack((mean, last - mean, low - mean, high - mean), -1) / std[..., None]
        turn = (raw * self.fine).asinh()[..., None] * self.turns
        return torch.cat(((raw * self.scales).asinh().flatten(-2) * 0.2, rel.asinh() * 0.2,
                          turn.sin().flatten(-3), turn.cos().flatten(-3)), -1)

    def forward(self, *stats: Tensor, hide: Tensor | None = None) -> Tensor:
        """five [B, C] -> [B, C, D]"""
        e = self.net(self.codes(*stats).to(self.hidden.dtype))
        if hide is not None:
            e = torch.where(hide[..., None], self.hidden.to(e.dtype), e)
        return self.gain * e


class PhysEncoder(nn.Module):
    def __init__(self, config: PhysConfig):
        super().__init__()
        c, t = config, config.timestral
        self.config = c
        self.dim, self.heads, eps = t["d_model"], t["num_heads"], t.get("norm_eps", 1e-6)
        self.patch, self.floor = t["patch_size"] // c.hold, t.get("minimum_scale", 1e-6)
        self.apart = c.level and c.level_on == "own"
        self.patch_proj = ResidualBlock(2 * self.patch, 4 * self.dim, self.dim, bias=True)
        self.layers = nn.ModuleList(Block(k, self.dim, self.heads, t["mlp_hidden_dim"], eps)
                                    for k in t["block_schedule"][:c.depth])
        self.level = LevelEmbedding(self.dim, eps, c.octaves) if c.level else None
        if c.filters:
            self.filters = nn.Conv1d(2, c.filters, KERNEL, padding=KERNEL // 2)
            self.fuse = nn.Linear(2 * c.filters + 2, self.dim)
            nn.init.zeros_(self.fuse.weight), nn.init.zeros_(self.fuse.bias)
        if c.loops > 1:
            self.reread = nn.Parameter(torch.zeros(c.loops - 1, self.dim))
            self.gates = nn.Parameter(torch.zeros(c.loops - 1, self.dim))
        width = self.dim * (1 + len(c.reads))
        self.register_buffer("centre", torch.zeros(width)), self.register_buffer("spread", torch.ones(width))
        self.neck = nn.Linear(width, sum(c.widths), bias=False)
        nn.init.orthogonal_(self.neck.weight)

    # ------------------------------------------------------------------------------------------- weights
    @classmethod
    def from_timestral(cls, folder, pretrained: bool = True, across: int | None = None, **options) -> "PhysEncoder":
        """The released weights with the additions at their neutral start; pretrained = False keeps the architecture and
        starts from random weights. across: number of blocks, from the last, whose patches also read the other sensors (the
        released model does so in every fourth block, for which alone it has weights)."""
        from safetensors.torch import load_file
        folder = Path(folder)
        options.setdefault("unit", 10.0 if pretrained else 1.0)
        cfg = PhysConfig(base=folder.name, timestral=json.loads((folder / "config.json").read_text()), **options)
        if across is not None:
            if pretrained:
                raise ValueError("the released weights fix which blocks read across sensors")
            cfg.timestral["block_schedule"] = ["time"] * (cfg.depth - across) + ["time_variate"] * across
        net = cls(cfg)
        if not pretrained:
            for m in net.modules():
                if isinstance(m, nn.Linear) and m not in (net.neck, getattr(net, "fuse", None)):
                    nn.init.trunc_normal_(m.weight, std=0.02)
            return net
        old, new = load_file(folder / "model.safetensors"), net.state_dict()
        for k, v in old.items():
            if k.startswith("transformer.layers.") and int(k.split(".")[2]) < cfg.depth:
                new[k.removeprefix("transformer.")] = v
            elif k.startswith("representation.patch_proj."):
                if v.dim() == 2 and v.shape[1] == 2 * cfg.timestral["patch_size"]:
                    v = v.unflatten(1, (-1, cfg.hold)).sum(-1)      # a sample repeated `hold` times feeds `hold` columns
                new[k.removeprefix("representation.")] = v
        net.load_state_dict(new)
        return net

    def parameter_groups(self, rate: float, base_rate: float) -> list[dict]:
        """Released blocks learn at base_rate, added parts at rate."""
        old = [p for k, p in self.named_parameters() if k.startswith(("layers.", "patch_proj."))]
        new = [p for k, p in self.named_parameters() if not k.startswith(("layers.", "patch_proj."))]
        return [{"params": old, "peak": base_rate}, {"params": new, "peak": rate}]

    def exact(self) -> "PhysEncoder":
        """float64 throughout: rounding then differs between machines far below the precision of a float32 embedding."""
        for m in self.modules():
            if isinstance(m, RMSNorm):
                m.exact = True
        return self.double()

    # ------------------------------------------------------------------------------------------- forward
    def tokens(self, x: Tensor, hide_level: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """x [B, C, T] -> tokens [B, C, N, D] and which patches hold data [B, C, N]; N counts the token of the level"""
        x = F.pad(x.to(self.centre.dtype), (-x.shape[-1] % self.patch, 0), value=float("nan"))
        seen = torch.isfinite(x)
        x = torch.where(seen, x, 0.0)
        n = seen.sum(-1).clamp_min(1)
        mean = x.sum(-1) / n
        centred = torch.where(seen, x - mean[..., None], 0.0)
        std = (centred.square().sum(-1) / n).sqrt().clamp_min(self.floor)
        z = (centred / std[..., None]).asinh()
        dtype = self.neck.weight.dtype
        zp, gone = z.unflatten(-1, (-1, self.patch)), ~seen.unflatten(-1, (-1, self.patch))
        h = self.patch_proj(torch.cat((zp, gone.float()), -1).to(dtype))
        if self.config.filters:
            b, c, t = z.shape
            pair = torch.stack((z, torch.diff(z, dim=-1, prepend=z[..., :1])), 2).view(b * c, 2, t)
            r = F.gelu(self.filters(pair.to(dtype))).unflatten(-1, (-1, self.patch))
            r = torch.cat((r.mean(-1), r.amax(-1)), 1).transpose(1, 2).unflatten(0, (b, c))
            spread = torch.stack((zp.mean(-1), zp.std(-1, unbiased=False)), -1).to(r.dtype)
            h = h + self.config.unit * self.fuse(torch.cat((r, spread), -1))
        if self.level is not None:
            last = torch.gather(x, -1, (seen * torch.arange(x.shape[-1], device=x.device)).amax(-1, keepdim=True))[..., 0]
            low = torch.where(seen, x, float("inf")).amin(-1)
            high = torch.where(seen, x, float("-inf")).amax(-1)
            low, high = torch.where(seen.any(-1), low, 0.0), torch.where(seen.any(-1), high, 0.0)
            e = self.config.unit * self.level(mean, std, last, low, high, hide=hide_level)[:, :, None]
            h = h + e if self.config.level_on == "all" else torch.cat((h if self.apart else h[:, :, :-1], h[:, :, -1:] + e), 2)
        holds = ~gone.all(-1)
        return h, torch.cat((holds, holds.any(-1, keepdim=True)), -1) if self.apart else holds

    def masks(self, holds: Tensor):
        """A patch without any data is never read, except by itself; nor is the token of the level by the patches. None where
        everything is read."""
        full = bool(holds.all())
        if full and not self.apart:
            return None, None
        b, c, n = holds.shape
        eye_t, eye_c = (torch.eye(k, dtype=torch.bool, device=holds.device) for k in (n, c))
        time = holds.reshape(b * c, 1, 1, n).expand(-1, 1, n, n)
        if self.apart:
            time = time & ~(torch.arange(n, device=holds.device) == n - 1)
        return time | eye_t, None if full else holds.transpose(1, 2).reshape(b * n, 1, 1, c).expand(-1, 1, c, c) | eye_c

    def states(self, x: Tensor, hide_level: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Hidden states [B, C, N, D (1 + reads)] of the blocks in `reads` and of the last one, and which patches hold data."""
        start, holds = self.tokens(x, hide_level)
        time_mask, channel_mask = self.masks(holds)
        hd, t = self.dim // self.heads, self.config.timestral
        rope = rope_table(start.shape[2], hd, int(hd * t.get("rope_partial_factor", 0.5)), t.get("rope_theta", 1e4), start.device,
                          self.centre.dtype)

        def stack(h):
            kept = {}
            for i, layer in enumerate(self.layers, 1):
                h = kept[i] = layer(h, rope, time_mask, channel_mask, causal=False)
            return h, kept
        h, kept = stack(start)
        for i in range(self.config.loops - 1):
            again, kept = stack(h + self.reread[i] * start)
            h = h + self.gates[i] * (again - h)
        return torch.cat([kept[i] for i in self.config.reads] + [h], -1), holds

    @torch.no_grad()
    def calibrate(self, x: Tensor):
        """Centre and spread of every dimension of the states over the patches of x."""
        h, holds = self.states(x)
        h = h[holds].float()
        self.centre.copy_(h.mean(0)), self.spread.copy_(h.std(0).clamp_min(1e-3))

    def forward(self, x: Tensor, hide_level: Tensor | None = None) -> Tensor:
        """x [B, C, T] raw values -> embedding [B, C, width]"""
        return torch.cat(self.parts(*self.states(x, hide_level)), -1)

    def parts(self, h: Tensor, holds: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """States [B, C, N, D] -> mean, maximum and last part, [B, C, widths[i]] each"""
        h = self.neck(((h.to(self.centre.dtype) - self.centre) / self.spread).to(self.neck.weight.dtype))
        mean, top, last = h.split(self.config.widths, -1)
        m = holds[..., None]
        if self.apart:
            mean, top, m = mean[:, :, :-1], top[:, :, :-1], m[:, :, :-1]
        mean = (mean * m).sum(2) / m.sum(2).clamp_min(1)
        top = torch.where(m.any(2), top.masked_fill(~m, torch.finfo(top.dtype).min).amax(2), 0.0)
        return mean, top, last[:, :, -1]
