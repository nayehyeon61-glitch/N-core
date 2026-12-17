"""The user-facing interface (design.md §53): run configuration, xarray layout, viewer. No data directory needed."""

import json

import numpy as np
import pytest
import torch

from ncore.api import DEFAULT_CONFIG, NCore, World, expand_dates, load_config


def test_config_defaults_file_and_overrides(tmp_path):
    p = tmp_path / "run.yaml"
    p.write_text("world: pure\ndates: {start: 2020-03-01, end: 2020-03-15, every_days: 7}\noutput:\n  path: a.nc\n")
    cfg = load_config(str(p), ["lead_days=3", "output.keep_members=true", "members=2"])
    assert cfg["world"] == "pure" and cfg["lead_days"] == 3 and cfg["members"] == 2
    assert cfg["dates"] == ["2020-03-01", "2020-03-08", "2020-03-15"]
    assert cfg["output"] == {"path": "a.nc", "keep_members": True}
    assert cfg["seed"] == DEFAULT_CONFIG["seed"]
    with pytest.raises(ValueError):
        load_config(None, ["wrold=pure"])
    assert expand_dates("2020-01-01") == ["2020-01-01"]


def test_registry_names_and_sections():
    w = NCore.worlds()
    assert {"v6do", "v6dh", "pure", "climatology"} <= set(w)
    assert w["v6do"].members == 4 and w["v6do"].warm_start and w["v6do"].variant["pi_field"]["tables"].endswith(".pt")
    assert w["climatology"].spec == "clim"


def _stub(L=13, H=4, W=8):
    m = NCore.__new__(NCore)
    m.levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000][:L]
    m.lat = np.linspace(-80, 80, H)
    m.lon = np.arange(W) * 360.0 / W
    m.world = World("test", "a test world", "§0")
    m.spec, m.members, m.warm_start, m.seed = "core", 2, False, 0
    return m


def test_to_xarray_uses_weatherbench2_layout():
    m = _stub()
    N, D, L, H, W = 2, 3, 13, 4, 8
    out = np.random.default_rng(0).normal(size=(N, D, 5 * L + 1, H, W)).astype(np.float32)
    t0 = torch.tensor([1583020800.0, 1583625600.0], dtype=torch.float64)  # 2020-03-01, 2020-03-08
    mem = np.stack([out, out + 1], 1)
    ds = m.to_xarray(out, t0, members=mem)
    assert ds["geopotential"].dims == ("time", "prediction_timedelta", "level", "latitude", "longitude")
    assert np.array_equal(ds["geopotential"].values, out[:, :, 3 * L:4 * L])
    assert np.array_equal(ds["surface_pressure"].values, out[:, :, 5 * L])
    assert str(ds["valid_time"].values[1, 0])[:10] == "2020-03-09"
    assert ds["temperature_members"].sizes["number"] == 2
    assert ds.attrs["world"] == "test" and ds["level"].attrs["units"] == "hPa"


def test_viewer_writes_one_self_contained_page(tmp_path):
    from ncore.viewer import write_viewer

    m = _stub()
    N, D, L, H, W = 1, 3, 13, 4, 8
    out = np.random.default_rng(1).normal(size=(N, D, 5 * L + 1, H, W)).astype(np.float32) + 280
    t0 = torch.tensor([1583020800.0], dtype=torch.float64)
    ds = m.to_xarray(out, t0)
    scores = {"z500": {"rmse": [1.0, 2.0, 3.0], "acc": [0.9, 0.8, 0.7]}}
    base = {"init": "12 UTC", "models": {"hres": {"rmse": {"z500": [0.5, 1, 2]}, "acc": {"z500": [0.99, 0.95, 0.9]}},
                                         "climatology": {"rmse": {"z500": [5, 5, 5]}, "acc": {"z500": [0, 0, 0]}}}}
    p = write_viewer(ds, str(tmp_path / "v.html"), truth=ds, scores=scores, baselines=base,
                     lsm=np.zeros((H, W)))
    page = open(p).read()
    assert page.startswith("<!DOCTYPE html>") and "<script src" not in page
    data = json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["leads"] == 3 and set(data["fields"]) >= {"z500", "t850"}
    assert [s["kind"] for s in data["series"]] == ["own", "model", "ref"]
