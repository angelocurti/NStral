"""A trained run behind CAFE's interface, for development. From the project folder:

    TSP_RUN=runs/a PYTHONPATH=. cafe score --encoder tsp.encoder:PhysCafe --out runs/cafe

One forward pass per recording, whole recordings (max_len None)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import cafe

from .model import PhysConfig, PhysEncoder

TOKENS = 1 << 17                                     # patches per forward pass


class PhysCafe(cafe.Encoder):
    max_len, store_float16 = None, False

    def __init__(self, folder=None, device=None):
        folder = Path(folder or os.environ["TSP_RUN"])
        self.name = folder.name if not folder.name.startswith("step") else f"{folder.parent.name}-{folder.name}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = PhysEncoder(PhysConfig.load(folder / "config.json"))
        self.net.load_state_dict(load_file(folder / "model.safetensors"))
        self.net.to(self.device).eval()
        self.width_per_channel = self.net.config.width

    @torch.inference_mode()
    def embed(self, x: np.ndarray) -> np.ndarray:
        n, c, t = x.shape
        size = max(1, TOKENS // (c * -(-t // self.net.patch)))
        out = [self.net(part.to(self.device)).float().cpu() for part in torch.from_numpy(np.ascontiguousarray(x, np.float32)).split(size)]
        return np.nan_to_num(torch.cat(out).flatten(1).numpy(), nan=0.0, posinf=0.0, neginf=0.0)

    def embed_all(self, x):
        return {"embedding": self.embed(x)}
