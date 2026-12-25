"""Batches cut from recorded groups: right values, right classes, the later part comes later."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsp import corpus  # noqa: E402
from tsp.recorded import Recorded  # noqa: E402


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Series whose value tells where it was cut: 1e6 series + 1e5 channel + time; classes that are the mean of a recording."""
    root, r = tmp_path_factory.mktemp("corpus"), np.random.default_rng(0)
    ramps = [np.stack([1e6 * s + 1e5 * c + np.arange(9000.0) for c in range(3)]) for s in range(6)]
    corpus.store(root, "long", "ramps", ramps)
    corpus.store(root, "long", "alone", [r.normal(size=(1, 30000)).cumsum(1)])
    label = np.arange(300) % 5
    corpus.store(root, "labelled", "levels", [np.full((2, 100 + i), float(k)) + 0.01 * r.normal(size=(2, 100 + i)) for i, k in enumerate(label)], label)
    corpus.store(root, "labelled", "rare", [np.full((1, 700), float(k)) for k in [0] * 100 + [1] * 9], [0] * 100 + [1] * 9)
    return root / "built"


def source(folder, monkeypatch=None, steps=None):
    s = Recorded(folder, "cpu", 0)
    s.units = lambda x, families: x                     # raw values, to compare with the series
    if steps:
        s.step = lambda longest: min(steps, longest)
    return s


def test_windows_are_pieces_of_one_series(folder):
    s = source(folder, steps=1.0)
    s.groups["long"] = [g for g in s.groups["long"] if g.name == "ramps"]
    x, told = s.systems(3, 4, 16, 2, 512)
    assert x.shape == (3 * 64, 2, 512) and told.all()
    assert (torch.diff(x, dim=-1) == 1).all()                                       # consecutive samples of one channel
    series = (x[:, 0, 0] // 1e6).view(3, 4, 16)
    assert (series == series[..., :1]).all()                                        # a variant is one series
    assert all(len(f[:, 0].unique()) == 4 for f in series)                          # different ones within a family
    channel = (x[..., 0] % 1e6 // 1e5).view(3, 64, 2)
    assert (channel == channel[:, :1]).all() and (channel[..., 0] != channel[..., 1]).all()


def test_slower_and_faster_recordings(folder):
    s = source(folder)
    ramps = next(g for g in s.groups["long"] if g.name == "ramps")
    for step in (0.25, 4.0):
        x = s.cut(ramps.start[:1, None], np.array([9000]), np.array([100]), np.array([step]), 64)[0, 0]
        assert torch.allclose(torch.diff(x), torch.tensor(step), atol=0.02), x


def test_a_group_with_one_series_has_no_classes(folder):
    s = source(folder)
    s.groups["long"] = [g for g in s.groups["long"] if g.name == "alone"]
    x, told = s.systems(2, 4, 16, 1, 512)
    assert torch.isfinite(x).all() and not told.any()


def test_the_later_part_comes_later(folder, monkeypatch):
    monkeypatch.setattr("tsp.recorded.disturb", lambda g, x, other: x)               # without faults the values tell the time
    s = source(folder, steps=1.0)
    s.groups["long"] = [g for g in s.groups["long"] if g.name == "ramps"]
    x = s.damaged(5, 48, 16, 16, 2, 256).view(5, 80, 2, 256)
    time = x % 1e5
    assert (time[:, :48].amax((1, 3)) <= time[:, 48:].amin((1, 3)) + 1.5).all()
    assert (x // 1e6 == x[:, :1, :1, :1] // 1e6).all()


def test_faults_change_the_last_recordings_only(folder):
    s = source(folder, steps=1.0)
    s.groups["long"] = [g for g in s.groups["long"] if g.name == "ramps"]
    x = s.damaged(8, 48, 16, 16, 1, 256).view(8, 80, 256)
    whole = (torch.diff(x, dim=-1) == 1).all(-1).float()
    assert whole[:, :64].min() == 1 and whole[:, 64:].mean() < 0.7


def test_labelled_recordings_keep_their_class(folder):
    s = source(folder)
    for c in (1, 2):
        x, label, count = s.labelled(12, 64, c, 512)
        assert x.shape == (12 * 64, c, 512) and label.shape == (12, 64) and torch.isfinite(x).all()
        value = x.mean((1, 2)).view(12, 64).round()
        for f in range(12):
            assert label[f].max() < count[f]
            names = [value[f][label[f] == k].unique() for k in range(int(count[f]))]
            assert all(len(n) == 1 for n in names) and len({float(n) for n in names}) == count[f]       # one value per class


def test_no_recording_twice_in_a_family(folder):
    s = source(folder)
    s.groups["labelled"] = [g for g in s.groups["labelled"] if g.name == "levels"]
    x, _, _ = s.labelled(6, 64, 1, 256)
    for f in x.view(6, 64, 256):
        assert len(torch.unique(f, dim=0)) == 64


def test_units_keep_the_order_of_levels(folder):
    s = Recorded(folder, "cpu", 1)
    y = torch.arange(64.0)[:, None, None] + torch.zeros(64, 2, 128)
    z = s.units(y.repeat(50, 1, 1), 50).view(50, 64, 2, 128)[..., 0]
    d = torch.diff(z, dim=1)
    assert ((d > 0).all(1) | (d < 0).all(1)).float().mean() > 0.9                    # single precision may tie far from zero
    assert 10 < (z[:, 0, 0] == 0).sum() < 40


def test_the_ts_format():
    x, y = corpus.parse_ts("#c\n@problemName a\n@data\n1,2,3:4,5,?:b\n1,2:3,4:a\n")
    assert y == ["b", "a"] and x[0].shape == (2, 3) and np.isnan(x[0][1, 2]) and x[1].shape == (2, 2)


def test_nothing_of_cafe_is_read():
    """No file of the corpus names a source of CAFE, apart from the UCR archive, whose CAFE tasks are left out by name."""
    from cafe import data
    urls = " ".join(corpus.files().values()).lower()
    for d in data.datasets():
        if "timeseriesclassification" in d["source"]:
            assert d["id"] in corpus.LEFT_OUT, d["id"]
        elif d["id"] != "NASA":                                                      # same host, TSB-AD-M; we read TSB-AD-U without NASA
            assert d["source"].lower().removeprefix("https://") not in urls, d["id"]
    assert not {"MSL", "SMAP"} & set(corpus.TSB) and "aursad" not in urls and "voraus" not in urls
    assert not any(k in corpus.SUBSETS for k in ("bull", "cockatoo", "hog", "bdg-2_bear", "bdg-2_fox", "bdg-2_panther", "bdg-2_rat"))


@pytest.mark.skipif(not (ROOT / "weights" / "Timestral-5M" / "model.safetensors").exists(), reason="no weights")
def test_a_short_training_with_recordings(tmp_path, folder):
    from tsp.train import Trainer, arguments
    t = Trainer(arguments(["--out", str(tmp_path / "a"), "--base", str(ROOT / "weights" / "Timestral-5M"), "--scratch", "--depth", "2", "--steps", "14",
                           "--tokens", "1024", "--sensors", "1", "2", "--lengths", "256", "--device", "cpu", "--log", "14", "--recorded", str(folder),
                           "--recorded-share", "0.5", "--labelled-share", "0.3", "--large", "0.5"]))
    t.a.tokens = 4 * 64 * 2 * 256 // 16                                               # room for one family of 256 with two sensors
    sizes = {t.each(256, 2) for _ in range(40)} | {t.each(512, 2) for _ in range(40)}
    assert sizes == {16, 64} and t.each(4096, 2) == 16
    t.run()
    import json
    log = json.loads((tmp_path / "a" / "train.json").read_text())["log"]
    assert {"events recorded", "series", "faults recorded", "labelled"} <= set(log[-1]), log[-1]
    assert all(np.isfinite(v) for line in log for v in line.values()) and all(line["skipped"] == 0 for line in log)
