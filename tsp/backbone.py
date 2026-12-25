"""Timestral's context encoder on a [recordings, channels, time] grid, with the released parameter names.

Same computation as the context stream of github.com/mistralai/timestral (Apache-2.0), rearranged from packed rows to a
grid, so a batch of recordings needs no rows x rows attention masks. tests/test_backbone.py checks it against the original.

Two modes, both native to the released weights:
  causal   the stream of target variates: every patch is normalised with the statistics up to its end, attention looks back
  window   the stream of known-future covariates: normalised over the whole window, attention looks both ways
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

AXES = {"time": (True,), "variate": (False,), "time_variate": (True, False), "variate_time": (False, True)}


class RMSNorm(nn.Module):
    exact = False                                    # True: in the precision of the input; the original uses float32

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps, self.scale = eps, nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        f = x if self.exact else x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.scale


class ResidualBlock(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int, bias: bool):
        super().__init__()
        self.hidden_layer = nn.Linear(d_in, hidden, bias=bias)
        self.output_layer = nn.Linear(hidden, d_out, bias=bias)
        self.residual_layer = nn.Linear(d_in, d_out, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.output_layer(F.silu(self.hidden_layer(x))) + self.residual_layer(x)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w12, self.w3 = nn.Linear(dim, 2 * hidden, bias=False), nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w12(x).chunk(2, -1)
        return self.w3(gate * F.silu(up))


def rope_table(n: int, head_dim: int, rotary_dim: int, base: float, device, dtype=torch.float32) -> tuple[Tensor, Tensor]:
    """cos and sin [n, head_dim]; dimensions past rotary_dim are not rotated. Attention depends on differences of
    positions only, so the origin is free."""
    inv = torch.zeros(head_dim // 2, device=device, dtype=dtype)
    inv[:rotary_dim // 2] = 1.0 / base ** (torch.arange(0, rotary_dim, 2, device=device).to(dtype) / rotary_dim)
    a = torch.arange(n, device=device).to(dtype)[:, None] * inv[None]
    a = torch.cat((a, a), -1)
    return a.cos(), a.sin()


def _rotate(x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
    a, b = x.chunk(2, -1)
    return x * rope[0].to(x.dtype) + torch.cat((-b, a), -1) * rope[1].to(x.dtype)


class Attention(nn.Module):
    """Gated attention over the second axis of [rows, length, dim]. The QKV layout is (qkv, head_dim, heads)."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.wQKV, self.wO = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self._gate = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, rope=None, mask: Tensor | None = None, causal: bool = False) -> Tensor:
        r, n, d = x.shape
        q, k, v = self.wQKV(x).reshape(r, n, 3, self.head_dim, self.heads).permute(2, 0, 4, 1, 3).unbind(0)
        if rope is not None:
            q, k = _rotate(q, rope), _rotate(k, rope)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
        return self.wO(y.transpose(1, 2).reshape(r, n, d) * self._gate(x).sigmoid())


class Block(nn.Module):
    def __init__(self, kind: str, dim: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.axes = AXES[kind]
        self.attn_norms = nn.ModuleList(RMSNorm(dim, eps) for _ in self.axes)
        self.attns = nn.ModuleList(Attention(dim, heads) for _ in self.axes)
        self.mlp_norm, self.mlp = RMSNorm(dim, eps), SwiGLU(dim, hidden)

    def forward(self, x: Tensor, rope, time_mask, channel_mask, causal: bool) -> Tensor:
        """x [recordings, channels, patches, dim]"""
        b, c, n, d = x.shape
        for is_time, norm, attn in zip(self.axes, self.attn_norms, self.attns):
            if is_time:
                x = x + attn(norm(x).reshape(b * c, n, d), rope, time_mask, causal).view(b, c, n, d)
            else:
                h = norm(x).transpose(1, 2).reshape(b * n, c, d)
                x = x + attn(h, None, channel_mask).view(b, n, c, d).transpose(1, 2)
        return x + self.mlp(self.mlp_norm(x))


class PatchRepresentation(nn.Module):
    def __init__(self, patch: int, dim: int):
        super().__init__()
        self.patch_proj = ResidualBlock(2 * patch, 4 * dim, dim, bias=True)

    def forward(self, values: Tensor, missing: Tensor) -> Tensor:
        """[..., patches, patch] twice -> [..., patches, dim]"""
        return self.patch_proj(torch.cat((values, missing.to(values.dtype)), -1))


# --------------------------------------------------------------------------------------------------- normalisation
def causal_stats(x: Tensor, seen: Tensor, patch: int, floor: float) -> tuple[Tensor, Tensor]:
    """Mean and std of the observed values up to the end of every patch, [..., patches, 1] each (float64 inside)."""
    w, x = seen.double(), x.double()
    n = w.cumsum(-1).clamp_min(1.0)
    mean = (w * x).cumsum(-1) / n
    before = F.pad(mean[..., :-1], (1, 0))
    var = ((x - before) * (x - mean) * w).cumsum(-1) / (n - 1).clamp_min(1.0)
    end = slice(patch - 1, None, patch)
    return mean[..., end, None].to(x.dtype), var[..., end, None].clamp_min(0).sqrt().clamp_min(floor).to(x.dtype)


def window_stats(x: Tensor, seen: Tensor, floor: float) -> tuple[Tensor, Tensor, Tensor]:
    """Mean and std over the window and whether the channel is a 0/1 indicator (left as it is), [..., 1, 1] each."""
    w = seen.to(x.dtype)
    n = w.sum(-1, keepdim=True).clamp_min(1.0)
    mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean) * w).square().sum(-1, keepdim=True) / n).sqrt().clamp_min(floor)
    binary = ((x == 0) | (x == 1) | ~seen).all(-1, keepdim=True) & seen.any(-1, keepdim=True)
    mean, std = torch.where(binary, 0.0, mean), torch.where(binary, 1.0, std)
    return mean[..., None], std[..., None], binary[..., None]


class TimestralEncoder(nn.Module):
    def __init__(self, config: dict, depth: int | None = None):
        super().__init__()
        c = self.config = dict(config)
        self.patch, self.dim, self.heads = c["patch_size"], c["d_model"], c["num_heads"]
        self.floor = c.get("minimum_scale", 1e-6)
        kinds = c["block_schedule"][:depth]
        self.representation = PatchRepresentation(self.patch, self.dim)
        self.layers = nn.ModuleList(
            Block(k, self.dim, self.heads, c["mlp_hidden_dim"], c.get("norm_eps", 1e-6)) for k in kinds)
        self.out_norm = RMSNorm(self.dim, c.get("norm_eps", 1e-6))

    @classmethod
    def from_pretrained(cls, folder, depth: int | None = None) -> "TimestralEncoder":
        from safetensors.torch import load_file
        folder = Path(folder)
        net = cls(json.loads((folder / "config.json").read_text()), depth)
        state = {k.removeprefix("transformer."): v for k, v in load_file(folder / "model.safetensors").items()
                 if not k.startswith("head.") and k != "representation.forecast_query"}
        if depth is not None:
            state = {k: v for k, v in state.items() if not k.startswith("layers.") or int(k.split(".")[1]) < depth}
        net.load_state_dict(state)
        return net.eval()

    def tokens(self, x: Tensor, window: bool = False) -> tuple[Tensor, Tensor]:
        """x [B, C, T], NaN = missing -> tokens [B, C, N, D] and which patches hold data [B, C, N]. T is left-padded to
        whole patches."""
        x = F.pad(x, (-x.shape[-1] % self.patch, 0), value=float("nan"))
        seen = torch.isfinite(x)
        x = torch.where(seen, x, 0.0)
        xp, sp = x.unflatten(-1, (-1, self.patch)), seen.unflatten(-1, (-1, self.patch))
        if window:
            mean, std, binary = window_stats(x, seen, self.floor)
            z = (xp - mean) / std
            z = torch.where(binary, z, z.asinh())
        else:
            mean, std = causal_stats(x, seen, self.patch, self.floor)
            z = ((xp - mean) / std).asinh()
        z = torch.where(sp, z, 0.0)
        return self.representation(z.to(self.out_norm.scale.dtype), ~sp), sp.any(-1)

    def masks(self, holds: Tensor, window: bool):
        """Attention masks, None where every patch may be read. Patches before the first observation are never keys."""
        valid = holds.cummax(-1).values if holds.device.type != "cpu" else holds.int().cummax(-1).values.bool()
        if bool(valid.all()):
            return None, None
        b, c, n = valid.shape
        eye_t, eye_c = (torch.eye(k, dtype=torch.bool, device=valid.device) for k in (n, c))
        time = valid.reshape(b * c, 1, 1, n).expand(-1, 1, n, n)
        if not window:
            time = time & torch.ones(n, n, dtype=torch.bool, device=valid.device).tril()
        channel = valid.transpose(1, 2).reshape(b * n, 1, 1, c).expand(-1, 1, c, c)
        return time | eye_t, channel | eye_c

    def forward(self, x: Tensor, window: bool = False, blocks: tuple[int, ...] | None = None) -> tuple[dict, Tensor]:
        """-> {block: hidden state [B, C, N, D]} for the requested blocks (1 = first; "out" = after the final norm is
        always the last block's normalised state) and the patches that hold data."""
        h, holds = self.tokens(x, window)
        time_mask, channel_mask = self.masks(holds, window)
        rope = rope_table(h.shape[2], self.dim // self.heads, int(self.dim // self.heads * self.config.get("rope_partial_factor", 0.5)),
                          self.config.get("rope_theta", 1e4), h.device)
        last = max(blocks) if blocks else len(self.layers)
        out = {}
        for i, layer in enumerate(self.layers[:last], 1):
            h = layer(h, rope, time_mask, channel_mask, not window)
            if blocks is None or i in blocks:
                out[i] = h
        if last == len(self.layers):
            out["out"] = self.out_norm(h)
        return out, holds


def pool(h: Tensor, holds: Tensor, kind: str) -> Tensor:
    """[B, C, N, D] -> [B, C, D] over the patches that hold data (a channel without data gets zeros)."""
    m = holds[..., None]
    if kind == "mean":
        return (h * m).sum(2) / m.sum(2).clamp_min(1)
    if kind == "max":
        return torch.where(m.any(2), h.masked_fill(~m, float("-inf")).amax(2), 0.0)
    if kind == "last":
        return h[:, :, -1]
    raise ValueError(kind)
