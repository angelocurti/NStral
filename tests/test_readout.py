"""Changing the balance of a trained readout: python -m pytest -q tests/test_readout.py"""
import torch

from tsp.model import PhysConfig, PhysEncoder
from tsp.readout import measure, reduce, reread

BASE = dict(d_model=48, num_heads=4, patch_size=32, mlp_hidden_dim=96, block_schedule=["time", "time_variate"])


def small():
    torch.manual_seed(0)
    return PhysEncoder(PhysConfig(depth=2, filters=4, widths=(8, 8, 12), timestral=BASE)).eval()


def batches():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(3, 16, 256, generator=g).cumsum(-1) * 10.0 ** i for i in range(4)]


def test_the_same_balance_changes_nothing():
    net = small()
    x = torch.randn(3, 2, 300)
    x[0, 1, 200:], x[1, 0, :100] = float("nan"), float("nan")
    with torch.no_grad():
        torch.testing.assert_close(reread(net, *measure(net, batches()), 12)(x), net(x))


def test_fewer_columns_from_the_last_patch():
    net = small()
    scale, covariance = measure(net, batches())
    x = torch.randn(5, 2, 300)
    with torch.no_grad():
        new, z = reread(net, scale, covariance, 5), net(x)
        assert new.config.widths == (8, 8, 5) and new(x).shape == (5, 2, 21)
        torch.testing.assert_close(new(x)[..., :16], z[..., :16])
        turn = torch.linalg.eigh(covariance[16:, 16:])[1].flip(-1)[:, :5]
        torch.testing.assert_close(new(x)[..., 16:], (z[..., 16:].double() / scale[16:] @ turn).float(), atol=1e-4, rtol=1e-4)
        # the columns that are kept do not go together, and the first one varies most
        inside = measure(new, batches())[1][16:, 16:]
        assert (inside - torch.eye(5, dtype=inside.dtype)).abs().max() < 0.05
        assert reread(net, scale, covariance, 0)(x).shape == (5, 2, 16)


def test_a_reduced_run_is_written_and_loaded(tmp_path):
    from safetensors.torch import load_file, save_file
    net, run, out = small(), tmp_path / "run", tmp_path / "run-5"
    run.mkdir()
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, run / "model.safetensors")
    net.config.save(run / "config.json")
    new = reduce(run, out, 5, batches=3, device="cpu")
    again = PhysEncoder(PhysConfig.load(out / "config.json")).eval()
    again.load_state_dict(load_file(out / "model.safetensors"))
    x = torch.randn(3, 2, 300)
    with torch.no_grad():
        torch.testing.assert_close(again(x), new(x))
        assert again.config.widths == (8, 8, 5)
        torch.testing.assert_close(again(x)[..., :16], net(x)[..., :16])
