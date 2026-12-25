"""Synthetic recordings of physical systems, drawn on the GPU during training. No recorded data.

A batch holds families of systems: families x variants x recordings. The variants of a family are the same system with a
few parameters altered (another load, a worn part, another material); the recordings of a variant differ only in what
happened: noise, events, phase, state. Tasks on such a batch look like the datasets an encoder meets later.

  sources   coloured noise with resonances, jittered cycles, event trains (stick-slip, kicks, ringing, duty cycles, steps),
            trends, random walks, bursts of noise; switched by regimes
  sensors   sums of the sources through causal filters and delays, a response curve, noise, units over seven orders of
            magnitude and an offset; slow recordings are stretched by linear interpolation
  faults    what can go wrong during a recording: stuck, spikes, shifts, drift, noise, gain, lost coupling, another system

Everything is computed on at least twice the returned length and cropped, so the Fourier transforms carry nothing of the
end of a recording back to its start. Levels are never normalised per recording: how high a recording lies compared with
others of the same system is information."""
from __future__ import annotations

import math

import torch
from torch import Tensor

SOURCES, EVENTS = 4, 192
PART = 8                                             # sensors that share their sources


class Draw:
    """Random numbers for families x variants x each recordings, flattened to n rows.

    shared   one value per system. Variants keep the value of their family unless it is altered: then it lies between the
             family's value and a fresh one, as far away as the family's `step` says
    own      one value per recording"""

    def __init__(self, g: torch.Generator, families: int, variants: int, each: int):
        self.g, self.dev = g, g.device
        self.e, self.v, self.w, self.n = families, variants, each, families * variants * each
        self.rate = 0.05 + 0.35 * torch.rand(families, generator=g, device=g.device)
        self.step = torch.exp(math.log(0.1) * torch.rand(families, generator=g, device=g.device))

    def _latent(self, make, shape, own):
        if own:
            return make((self.n, *shape), generator=self.g, device=self.dev)
        one = (1,) * len(shape)
        base = make((self.e, 1, *shape), generator=self.g, device=self.dev)
        if self.v > 1:
            fresh = make((self.e, self.v, *shape), generator=self.g, device=self.dev)
            altered = torch.rand((self.e, self.v, *one), generator=self.g, device=self.dev) < self.rate.view(-1, 1, *one)
            base = base + altered * self.step.view(-1, 1, *one) * (fresh - base)
        return base.repeat_interleave(self.w, 1).flatten(0, 1)

    def uni(self, lo, hi, *shape, own=False):
        return lo + (hi - lo) * self._latent(torch.rand, shape, own)

    def log(self, lo, hi, *shape, own=False):
        return torch.exp(self.uni(math.log(lo), math.log(hi), *shape, own=own))

    def normal(self, *shape, own=False):
        return self._latent(torch.randn, shape, own)

    def coin(self, p, *shape, own=False):
        return self._latent(torch.rand, shape, own) < p

    def unit(self, x: Tensor) -> Tensor:
        """Mean 0 and variance 1 over all recordings of a family, [n, k, time]."""
        y = x.unflatten(0, (self.e, -1))
        std, mean = torch.std_mean(y, (1, 3), keepdim=True)
        return ((y - mean) / (std + 1e-6)).flatten(0, 1)


# ------------------------------------------------------------------------------------------------ sources [n, s, time]
def coloured(d: Draw, s: int, n: int) -> Tensor:
    """Gaussian noise with spectrum 1/f^beta, up to three resonances and an upper band limit."""
    f = torch.fft.rfftfreq(n, device=d.dev).clamp_min(1 / n)
    power = f ** -d.uni(0, 2.5, s, 1)
    for _ in range(3):
        f0, q = d.log(4e-3, 0.45, s, 1), d.log(2, 200, s, 1)
        power = power * (1 + d.coin(0.35, s, 1) * d.log(1, 1e4, s, 1) / (1 + ((f / f0 - f0 / f) * q).square()))
    power = power / (1 + (f / d.log(0.03, 3.0, s, 1)) ** 8)
    spectrum = torch.view_as_complex(d.normal(s, len(f), 2, own=True)) * power.sqrt()
    return torch.fft.irfft(spectrum, n=n)


def cycles(d: Draw, s: int, n: int) -> Tensor:
    """A waveform of up to eight harmonics; its frequency wanders, its amplitude is modulated."""
    f0 = d.log(1 / 2048, 0.25, s, 1)
    wander = d.normal(s, n, own=True).cumsum(-1) / math.sqrt(n)
    phase = 2 * math.pi * ((f0 * (1 + d.log(1e-3, 0.5, s, 1) * wander).clamp(0.3, 3)).cumsum(-1) + d.uni(0, 1, s, 1, own=True))
    decay, out = d.uni(0, 2.5, s, 1), 0.0
    for k in range(1, 9):
        on = (f0 * k < 0.45) & ((k == 1) | d.coin(0.6, s, 1))
        out = out + on * k ** -decay * torch.sin(k * phase + d.uni(0, 2 * math.pi, s, 1))
    beat = torch.sin(2 * math.pi * (torch.arange(n, device=d.dev) * d.log(1 / 4096, 1 / 32, s, 1) + d.uni(0, 1, s, 1, own=True)))
    return out * (1 + d.uni(0, 0.9, s, 1) * d.coin(0.4, s, 1) * beat)


def renewals(d: Draw, s: int, n: int, shortest: float, longest: float) -> tuple[Tensor, Tensor, Tensor]:
    """Events at regular to random intervals -> samples since the last event, the current interval, events so far."""
    mean, spread = d.log(shortest, longest, s, 1), d.log(0.02, 1.5, s, 1)
    gaps = (mean * torch.exp(spread * d.normal(s, EVENTS, own=True) - spread.square() / 2)).clamp_min(1)
    times = gaps.cumsum(-1) - d.uni(0, 1, s, 1, own=True) * gaps[..., :1]
    t = torch.arange(n, device=d.dev, dtype=times.dtype).expand(d.n, s, n).contiguous()
    i = torch.searchsorted(times, t, right=True)
    since = t - torch.cat((times[..., :1] - gaps[..., :1], times), -1).gather(-1, i)
    return since.clamp_min(0), torch.cat((gaps, gaps[..., -1:]), -1).gather(-1, i), i


def pulses(d: Draw, s: int, n: int, longest: float = 2.0) -> Tensor:
    """What follows an event: slow loading, a kick, ringing, a hump, a duty cycle or a new level."""
    since, gap, i = renewals(d, s, n, 8, longest * n)
    tau, w = d.log(1, 300, s, 1), d.log(0.03, 2.5, s, 1)
    size = torch.exp(0.7 * d.coin(0.5, s, 1) * d.normal(s, EVENTS + 1, own=True))
    size = size * torch.where(d.coin(0.3, s, 1) & d.coin(0.5, s, EVENTS + 1, own=True), -1.0, 1.0)
    kick = torch.exp(-since / tau)
    kinds = torch.stack(((since / gap).clamp(0, 1) ** d.log(0.5, 3, s, 1), kick, kick * torch.sin(w * since),
                         since / tau * torch.exp(1 - since / tau), (since < d.uni(0.1, 0.9, s, 1) * gap).float(),
                         d.normal(s, EVENTS + 1, own=True).gather(-1, i)))
    pick = d.uni(0, len(kinds), s, 1).long().clamp(0, len(kinds) - 1).expand(-1, -1, n)
    return size.gather(-1, i) * kinds.gather(0, pick[None])[0]


def trend(d: Draw, s: int, n: int) -> Tensor:
    u = torch.linspace(0, 1, n, device=d.dev)
    a, b, rate = d.normal(s, 1, own=True), d.normal(s, 1, own=True), d.log(1, 40, s, 1)
    kinds = torch.stack((a * u + b * u.square(), a * torch.exp(-rate * u), a * torch.sigmoid((u - d.uni(0.3, 1, s, 1, own=True)) * rate * 2)))
    return kinds.gather(0, d.uni(0, 3, s, 1).long().clamp(0, 2).expand(-1, -1, n)[None])[0]


def walk(d: Draw, s: int, n: int) -> Tensor:
    """A random walk from a random level, with steps from Gaussian to rare and large."""
    step = d.normal(s, n, own=True) * torch.exp(d.uni(0, 1.5, s, 1) * d.normal(s, n, own=True))
    return d.unit(step).cumsum(-1) / math.sqrt(n) + d.uni(0, 2, s, 1) * d.normal(s, 1, own=True)


def sources(d: Draw, n: int) -> Tensor:
    s = SOURCES
    kinds = (coloured(d, s, n), cycles(d, s, n), pulses(d, s, n), trend(d, s, n), walk(d, s, n), pulses(d, s, n, 1.0).abs() * coloured(d, s, n))
    size = d.log(0.1, 1, s, len(kinds)) * d.coin(0.25, s, len(kinds))
    main = d.uni(0, len(kinds), s, 1).long().clamp(0, len(kinds) - 1)
    size = size.scatter(-1, main, 1.0)
    x = sum(size[..., k:k + 1] * d.unit(y) for k, y in enumerate(kinds))
    _, _, i = renewals(d, 1, n, 48, 2 * n)                                       # regimes: up to three, own gain and level
    state = (d.uni(0, 3, 1, EVENTS + 1, own=True).long().clamp(0, 2).gather(-1, i)).expand(-1, s, -1)
    on = d.coin(0.35, 1, 1)
    gain, level = d.log(0.1, 3, s, 3).gather(-1, state), (d.normal(s, 3) * d.uni(0, 2, s, 1)).gather(-1, state)
    return torch.where(on, x * gain + level, x)


# ------------------------------------------------------------------------------------------------ sensors [n, c, time]
def transmit(d: Draw, x: Tensor, c: int) -> Tensor:
    """Every sensor adds up the sources, each through its own gain, delay and causal filter."""
    n, s = x.shape[-1], x.shape[1]
    w = 2 * math.pi * torch.fft.rfftfreq(n, device=d.dev)
    tau, w0 = d.log(0.5, 100, c, s, 1), d.log(0.03, 2.5, c, s, 1)
    q = torch.minimum(d.log(0.5, 30, c, s, 1), 100 * w0)
    low = 1 / torch.complex(torch.ones_like(tau * w), tau * w)
    ring = w0.square() / torch.complex(w0.square() - w.square(), w * w0 / q)
    kind = d.uni(0, 1, c, s, 1)
    h = torch.where(kind < 0.5, torch.ones_like(low), torch.where(kind < 0.75, low, torch.where(kind < 0.85, 1 - low, ring)))
    delay = d.uni(0, 48, c, s, 1) * d.coin(0.4, c, s, 1)
    weight = d.normal(c, s, 1) * d.coin(0.6, c, s, 1)
    first = d.uni(0, s, c, 1, 1).long().clamp(0, s - 1)
    weight = weight.scatter_add(2, first, (weight.abs().sum(2, keepdim=True) == 0).float())
    h = h * torch.polar(weight.expand(-1, -1, -1, len(w)).contiguous(), -delay * w)
    return torch.fft.irfft(torch.einsum("ncsf,nsf->ncf", h, torch.fft.rfft(x)), n=n)


def respond(d: Draw, x: Tensor, c: int) -> Tensor:
    """Response curve, noise."""
    z, k = d.unit(x), d.uni(0, 1, c, 1)
    step = d.log(0.05, 0.7, c, 1)
    curves = ((0.50, z), (0.62, torch.tanh(z * d.uni(0.3, 2, c, 1))), (0.70, torch.exp((z * d.uni(0.2, 0.9, c, 1)).clamp(max=6))),
              (0.77, z.abs()), (0.86, torch.relu(z - d.uni(-1, 1, c, 1))), (0.94, torch.round(z / step) * step), (1.01, z * z.abs()))
    out = curves[-1][1]
    for bound, y in curves[-2::-1]:
        out = torch.where(k < bound, y, out)
    return d.unit(out) + d.log(2e-3, 0.5, c, 1) * d.coin(0.7, c, 1) * d.normal(c, x.shape[-1], own=True)


def resample(d: Draw, x: Tensor, c: int, length: int) -> Tensor:
    """The last samples of x; a third of the families is a slower recording, stretched linearly as CAFE does with short
    ones, and some sensors hold their value between updates."""
    n = x.shape[-1]
    slow = torch.where(d.coin(0.35, 1, 1), d.log(1.2, 14, 1, 1), 1.0)
    at = (n - 1) - torch.arange(length - 1, -1, -1, device=d.dev) / slow
    held = d.coin(0.06, c, 1)
    every = d.log(2, 24, c, 1)
    at = torch.where(held, torch.floor(at / every) * every, at.expand(-1, c, -1))
    low = at.floor().clamp(0, n - 1)
    w, i = at - low, low.long()
    return x.gather(-1, i) * (1 - w) + x.gather(-1, (i + 1).clamp(max=n - 1)) * w


def recordings(d: Draw, c: int, length: int) -> Tensor:
    """[n, c, length] in units of the spread of the family, before units and offset. More than eight sensors belong to
    several parts of a plant, each with its own sources."""
    if c > PART:
        return torch.cat([recordings(d, min(PART, c - k), length) for k in range(0, c, PART)], 1)
    n = 2 * length
    n = next(m for m in (512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384) if m >= n)
    return resample(d, respond(d, transmit(d, sources(d, n), c), c), c, length)


def in_units(d: Draw, x: Tensor, *more: Tensor) -> list[Tensor]:
    """Raw values: a unit between 1e-3 and 1e4 per sensor and an offset of up to a hundred spreads."""
    c = x.shape[1]
    unit = d.log(1e-3, 1e4, c, 1) * torch.where(d.coin(0.3, c, 1), -1.0, 1.0)
    offset = d.normal(c, 1) * d.log(0.1, 100, c, 1) * d.coin(0.75, c, 1)
    return [(y + offset[:len(y)]) * unit[:len(y)] for y in (x, *more)]


# ------------------------------------------------------------------------------------------------ faults
def wear(g: torch.Generator, x: Tensor, families: int, share: float) -> Tensor:
    """Normal change with time in a share of the families: gain and level of recording [n, c, time] move away from those of
    the family, by up to one spread, further the later it was made. x in units of the spread."""
    e, dev = families, x.device
    y = x.unflatten(0, (e, -1))
    w, c = y.shape[1:3]

    def rand(*shape):
        return torch.rand(shape, generator=g, device=dev)
    size = torch.exp(math.log(0.03) * rand(e, 1, 1, 1)) * (rand(e, 1, 1, 1) < share) * rand(e, w, 1, 1)
    gain, level = (torch.randn((e, 1, c, 1), generator=g, device=dev) for _ in range(2))
    mean = y.mean((1, 3), keepdim=True)
    return (mean + (y - mean) * torch.exp(0.4 * size * gain) + size * level).flatten(0, 1)


def damaged(g: torch.Generator, families: int, normal: int, held: int, faulty: int, c: int, t: int, worn: float = 0.0) -> Tensor:
    """families x (normal + held normal recordings, then others with a fault), raw. Faults are sized in spreads of the
    recordings, before units and offset are applied. worn: share of the families whose held and faulty recordings come later,
    when the system has changed a little."""
    w = normal + held + faulty
    d = Draw(g, families, 2, w)
    x, other = recordings(d, c, t).view(families, 2, w, c, t).unbind(1)
    if worn:
        late = wear(g, x[:, normal:].flatten(0, 1), families, worn)
        x = torch.cat((x[:, :normal], late.view(families, held + faulty, c, t)), 1)
    bad = disturb(g, x[:, -faulty:].flatten(0, 1), other[:, -faulty:].flatten(0, 1)).view(families, faulty, c, t)
    x = torch.stack((torch.cat((x[:, :-faulty], bad), 1), other), 1).flatten(0, 2)
    return in_units(d, x)[0].view(families, 2, w, c, t)[:, 0].flatten(0, 1)


def disturb(g: torch.Generator, x: Tensor, other: Tensor) -> Tensor:
    """x with one fault per recording, on some of its sensors and for some of its time. other: recordings [n, c, time] of a
    different system, for changes of the system itself."""
    n, c, t = x.shape
    dev = x.device

    def uni(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand((n, *shape), generator=g, device=dev)

    clock = torch.arange(t, device=dev)
    long = torch.exp(uni(math.log(4), math.log(1.5 * t), 1, 1))
    begin = uni(-0.25, 1, 1, 1) * t
    inside = (clock >= begin) & (clock < begin + long)
    inside = inside | (~inside.any(-1, keepdim=True) & (clock >= t - 4))
    share = uni(0.2, 1, 1, 1) if c <= PART else torch.exp(uni(-math.log(c), 0, 1, 1))       # of the sensors; one to all of many
    hit = uni(0, 1, c, 1) < share
    hit = hit | (~hit.any(1, keepdim=True) & (torch.arange(c, device=dev)[:, None] == 0))
    size = torch.exp(uni(math.log(0.3), math.log(6), c, 1)) * torch.where(uni(0, 1, c, 1) < 0.5, -1.0, 1.0)
    std, mean = torch.std_mean(x, -1, keepdim=True)
    start = begin.clamp(0, t - 1).long().expand(-1, c, 1)
    ramp = ((clock - begin) / long).clamp(0, 1)
    turned = torch.roll(x, 1, 0)                                              # another recording of (mostly) the same system
    sped = x.gather(-1, (start + ((clock - start) * torch.exp(uni(-1.1, 1.1, 1, 1))).long()).clamp(0, t - 1))
    kinds = torch.stack((x.gather(-1, start).expand(-1, -1, t),                                # stuck
                         x + size * 2 * (uni(0, 1, 1, t) < 0.03),                              # spikes
                         x + size, x + size * ramp,                                            # shift, drift
                         x + size.abs() * torch.randn(x.shape, generator=g, device=dev),       # noise
                         mean + (x - mean) * torch.exp(size.clamp(-2, 1.5)),                   # gain
                         turned, sped, other, other,                                           # lost coupling, speed, system
                         mean - 3 * std.clamp_min(0.1) * torch.ones_like(x)))                  # signal lost
    kind = uni(0, len(kinds), 1, 1).long().clamp(0, len(kinds) - 1).expand(-1, c, t)
    return torch.where(inside & hit, kinds.gather(0, kind[None])[0], x)
