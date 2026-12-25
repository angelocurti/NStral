"""A smaller last part for the readout of a trained network.

    python -m tsp.readout runs/a --recorded corpus/built --last 32 --out runs/a-32

CAFE's heads standardise every column, so a part of the embedding weighs as much as it has columns. Events need what the last
patch says; for anomaly scores much of it is noise (the point of its cycle at which a window ends). The last part is reduced
to the directions with most variance inside families of recordings, synthetic and public ones; no CAFE file is read."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from .generator import Draw, in_units, recordings
from .model import PhysConfig, PhysEncoder
from .recorded import Recorded

BATCHES = 45                                         # of families, to measure the columns


def families(recorded, batches: int, e: int = 24, seed: int = 123, device="cuda"):
    """Families of 64 recordings of one sensor, [e, 64, T]: synthetic, public series, public labelled recordings in turn."""
    g = torch.Generator(device=device).manual_seed(seed)
    source = Recorded(recorded, device, seed) if recorded else None
    for i in range(batches):
        t = (512, 256, 512, 1024)[i // 3 % 4]
        if source is None or i % 3 == 0:
            d = Draw(g, e, 4, 16)
            (x,) = in_units(d, recordings(d, 1, t))
        else:
            x = source.systems(e, 4, 16, 1, t)[0] if i % 3 == 1 else source.labelled(e, 64, 1, t)[0]
        yield x.clamp(-1e8, 1e8).flatten(0, 1).unflatten(0, (e, 64))


@torch.inference_mode()
def measure(embed, batches) -> tuple[Tensor, Tensor]:
    """The spread of every column inside families, and the covariance of the columns in units of it; families weigh the same.
    embed: [n, 1, T] -> [n, 1, columns]"""
    apart = []
    for x in batches:
        z = embed(x.flatten(0, 1)[:, None])[:, 0].float().nan_to_num(0.0, 0.0, 0.0).unflatten(0, x.shape[:2])
        z = z - z.mean(1, keepdim=True)
        apart.append((z / z.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)).flatten(0, 1))
    z = torch.cat(apart).double()
    scale = z.square().mean(0).sqrt().clamp_min(1e-6)
    return scale, (z / scale).mT @ (z / scale) / len(z)


@torch.no_grad()
def reread(net, scale: Tensor, covariance: Tensor, last: int):
    """A copy of net with only `last` columns from the last patch."""
    old, first = net.config, sum(net.config.widths[:2])
    new, state = type(net)(replace(old, widths=(*old.widths[:2], last))), dict(net.state_dict())
    if last != old.widths[2]:
        vectors = torch.linalg.eigh(covariance[first:, first:])[1].flip(-1)[:, :last]
        w = state["neck.weight"].double()
        state["neck.weight"] = torch.cat((w[:first], vectors.to(w).mT @ (w[first:] / scale.to(w)[first:, None]))).float()
    new.load_state_dict(state)
    return new.to(net.neck.weight.device).train(net.training)


def reduce(run, out, last: int, recorded=None, batches: int = BATCHES, device="cuda"):
    """Writes the run with `last` columns from the last patch to a new folder."""
    run, out = Path(run), Path(out)
    net = PhysEncoder(PhysConfig.load(run / "config.json"))
    net.load_state_dict(load_file(run / "model.safetensors"))
    net.to(device).eval()
    new = reread(net, *measure(net, families(recorded, batches, device=device)), last)
    out.mkdir(parents=True)
    save_file({k: v.contiguous().cpu() for k, v in new.state_dict().items()}, out / "model.safetensors", metadata={"format": "pt"})
    new.config.save(out / "config.json")
    (out / "train.json").write_text(json.dumps({"from": str(run), "readout": last}, indent=1) + "\n", encoding="utf-8")
    return new


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run"); p.add_argument("--out", required=True); p.add_argument("--last", type=int, default=32)
    p.add_argument("--recorded", help="folder built by tsp.corpus; without it only synthetic recordings are read")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    print(f"{a.out}: widths {reduce(a.run, a.out, a.last, a.recorded, device=a.device).config.widths}")
