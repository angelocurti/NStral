"""Writes the one-file encoder of a run for a CAFE submission: the classes of tsp that a forward pass needs, nothing else.

    python scripts/build_encoder.py runs/a --name Name --out submissions/Name                      # reads runs/a
    python scripts/build_encoder.py runs/a --name Name --out submissions/Name --repo user/Name --revision <commit>

With --repo the file loads the weights from Hugging Face at a fixed commit, without it from the folder of the run; in both
cases their sha256 is checked. tests/test_submission.py compares its embeddings with those of tsp."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARTS = {"tsp/backbone.py": ["AXES", "RMSNorm", "ResidualBlock", "SwiGLU", "rope_table", "_rotate", "Attention", "Block"],
         "tsp/model.py": ["SCALES", "FINE", "SLOWEST", "KERNEL", "PhysConfig", "LevelEmbedding", "PhysEncoder"]}
TRAINING = {"save", "from_timestral", "parameter_groups", "calibrate"}              # methods an encoder does not need

HEAD = '''"""{name}: CAFE encoder. One network, one forward pass per recording, nothing computed outside it.

{about}
"""
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cafe
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor

WEIGHTS_FOLDER = {folder!r}                          # None: from Hugging Face
WEIGHTS_REPO, WEIGHTS_REVISION = {repo!r}, {revision!r}
WEIGHTS_SHA256 = {sums}
TOKENS = 1 << 17                                     # patches per forward pass; recordings do not depend on each other
'''

TAIL = '''
def weight_file(name: str) -> Path:
    if WEIGHTS_FOLDER is not None:
        path = Path(WEIGHTS_FOLDER) / name
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(WEIGHTS_REPO, name, revision=WEIGHTS_REVISION))
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256[name]:
        raise ValueError(f"{name}: checksum differs from the released file")
    return path


class Encoder(cafe.Encoder):
    name = "@NAME@"
    max_len = None                                   # whole recordings, read in one pass
    store_float16 = False
    width_per_channel = @WIDTH@

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = PhysEncoder(PhysConfig.load(weight_file("config.json")))
        self.net.load_state_dict(load_file(weight_file("model.safetensors")))
        self.net.exact().to(self.device).eval()      # float64: other hardware gives the same float32 embedding

    @torch.inference_mode()
    def embed(self, x):
        """[recordings, channels, time] raw values, NaN = missing -> float32 [recordings, channels * @WIDTH@]"""
        n, c, t = x.shape
        size = max(1, TOKENS // (c * -(-t // self.net.patch)))
        rows = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        out = [self.net(part.to(self.device)).float().cpu() for part in rows.split(size)]
        return np.nan_to_num(torch.cat(out).flatten(1).numpy(), nan=0.0, posinf=0.0, neginf=0.0)
'''


def names(node) -> list[str]:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    return []


def source_of(node, lines: list[str]) -> str:
    """The text of a definition with its comments and decorators, without the methods used in training only."""
    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    drop = set()
    for m in getattr(node, "body", []) if isinstance(node, ast.ClassDef) else []:
        if isinstance(m, ast.FunctionDef) and m.name in TRAINING:
            drop |= set(range(min([m.lineno] + [d.lineno for d in m.decorator_list]), m.end_lineno + 1))
    out = [lines[i - 1] for i in range(first, node.end_lineno + 1) if i not in drop and not lines[i - 1].strip().startswith("# ----")]
    text = "\n".join(out)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def build(run: Path, name: str, about: str, repo=None, revision=None) -> str:
    sums = {f: hashlib.sha256((run / f).read_bytes()).hexdigest() for f in ("model.safetensors", "config.json")}
    width = sum(json.loads((run / "config.json").read_text())["widths"])
    body = []
    for file, wanted in PARTS.items():
        text = (ROOT / file).read_text(encoding="utf-8")
        found = {n: node for node in ast.parse(text).body for n in names(node)}
        for n in wanted:
            alone = isinstance(found[n], (ast.ClassDef, ast.FunctionDef))
            body.append(("\n\n" if alone else "") + source_of(found[n], text.splitlines()))
    head = HEAD.format(name=name, about=about.strip(), folder=None if repo else str(run.resolve()), repo=repo, revision=revision,
                       sums=json.dumps(sums, indent=4))
    return head + "\n".join(body).rstrip() + "\n\n" + TAIL.replace("@NAME@", name).replace("@WIDTH@", str(width))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run"); p.add_argument("--name", required=True); p.add_argument("--out", required=True)
    p.add_argument("--about", default="A small Transformer for recordings of physical systems.")
    p.add_argument("--repo"); p.add_argument("--revision")
    a = p.parse_args()
    if a.repo and not a.revision:
        p.error("--repo needs --revision, a commit")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "encoder.py").write_text(build(Path(a.run), a.name, a.about, a.repo, a.revision), encoding="utf-8", newline="\n")
    print(out / "encoder.py")


if __name__ == "__main__":
    main()
