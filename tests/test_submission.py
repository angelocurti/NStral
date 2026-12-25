"""The one-file encoder gives the embeddings of the package, and CAFE accepts it."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WEIGHTS = ROOT / "weights" / "Timestral-5M"
pytestmark = pytest.mark.skipif(not (WEIGHTS / "config.json").exists(), reason="no base configuration")


@pytest.mark.parametrize("options", [{}, {"level_on": "own", "loops": 2, "reads": (1,), "widths": (112, 112, 32)}, {"level": False, "filters": 0}])
def test_the_file_gives_the_same_embeddings(tmp_path, options):
    import cafe
    from tsp.encoder import PhysCafe
    from tsp.model import PhysEncoder
    torch.manual_seed(0)
    net = PhysEncoder.from_timestral(WEIGHTS, pretrained=False, depth=4, **options)
    if net.config.filters:
        torch.nn.init.normal_(net.fuse.weight, std=0.02)
    if net.config.loops > 1:
        torch.nn.init.ones_(net.gates)
    run = tmp_path / "run"
    run.mkdir()
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, run / "model.safetensors")
    net.config.save(run / "config.json")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_encoder.py"), str(run), "--name", "Test-1", "--out", str(tmp_path / "Test-1")], check=True)
    text = (tmp_path / "Test-1" / "encoder.py").read_text(encoding="utf-8")
    assert "tsp" not in text and "from_timestral" not in text and text.count("(cafe.Encoder)") == 1
    enc = cafe.load_encoder(str(tmp_path / "Test-1" / "encoder.py"))
    assert enc.name == "Test-1"
    x = (np.random.default_rng(0).normal(size=(5, 3, 700)).cumsum(-1) + 1000).astype(np.float32)
    x[1, 2, 100:300] = np.nan
    x[2, 0] = np.nan
    a, b = enc(x), PhysCafe(run)(x)
    assert a.shape == (5, 3 * net.config.width) and enc.width_per_channel == net.config.width and np.isfinite(a).all() and np.abs(a).max() > 0
    assert a.dtype == np.float32 and np.abs(a - b).max() < 1e-3 * np.abs(b).max()                  # float64 and float32 inside
    alone = np.concatenate([enc(x[i:i + 1]) for i in range(len(x))])
    assert np.abs(a - alone).max() <= 1e-6 * np.abs(a).max()                                       # whatever shares the batch
