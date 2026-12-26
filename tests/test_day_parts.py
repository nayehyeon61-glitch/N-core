"""What panel 1's network, the offset and the operator of the day do inside the core (design.md §65.30–65.32)."""
import numpy as np
import pytest
import torch

from ncore.manifold import SphereMesh
from ncore.stochastic.panel import FULL, DayPanel, UNet, start_signs

LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LAT, LON = np.linspace(-87.1875, 87.1875, 32), np.arange(64) * 5.625


def model(tables, initialization=None, **kw):
    from ncore.model.riemann_gcm import RiemannianGCM
    return RiemannianGCM(LEVELS, LAT, LON, mesh_level=2, vertical="sigma", orography=np.zeros((32, 64)), initialization=initialization, structure_preserving=True,
                         continuous_mesh=True, step_hours=24.0, n_substeps=16, day_means=4, pi_field={"tables": tables, "evolution": "flow", "noise": 0.0, "members": 2}, **kw).eval()


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    """Tables of a Π field without a law, and the same with an offset."""
    d = tmp_path_factory.mktemp("t")
    probe = model_layers()
    P, V, n = 2 * probe + 1, SphereMesh.icosahedral(2).n_vertices, 6
    t = {"n_max": n, "xbar": torch.zeros(3, P, V), "src": torch.zeros(3, P, V), "B": torch.zeros(n + 1, P, P), "Q": torch.eye(P).expand(n + 1, P, P).clone(),
         "sx": torch.ones(P), "sd": torch.ones(P)}
    torch.save(t, d / "plain.pt")
    off = torch.zeros(3, P, V)
    off[0, probe:2 * probe] = 0.5  # half a degree everywhere in nature's layers
    torch.save({**t, "offset": off}, d / "offset.pt")
    return str(d / "plain.pt"), str(d / "offset.pt"), P, probe


def model_layers():
    from ncore.model.riemann_gcm import RiemannianGCM
    m = RiemannianGCM(LEVELS, LAT, LON, mesh_level=2, vertical="sigma", orography=np.zeros((32, 64)), initialization=None, structure_preserving=True)
    return len(m.core.sigma)


def state(B=2):
    la, lo = torch.deg2rad(torch.tensor(LAT, dtype=torch.float32))[:, None], torch.deg2rad(torch.tensor(LON, dtype=torch.float32))[None]
    wave = torch.cos(la) ** 2 * torch.sin(3 * lo)
    p = torch.tensor(LEVELS, dtype=torch.float32)
    T = (288.0 * (p / 1000) ** 0.19)[:, None, None] + 2 * wave
    z = 287.0 * 260.0 * torch.log(1000 / p)[:, None, None] + 100 * wave
    x = {"u": (15 * torch.cos(la) + 2 * wave).expand(13, 32, 64), "v": (2 * wave).expand(13, 32, 64), "t": T, "q": torch.full((13, 32, 64), 1e-3), "z": z}
    return {**{k: v[None].repeat(B, 1, 1, 1).clone() for k, v in x.items()}, "sp": (1.0e5 + 50 * wave)[None].repeat(B, 1, 1)}


FORCE = {"time": torch.tensor([1514764800.0, 1514764800.0], dtype=torch.float64)}


def test_the_offset_is_read_off_and_does_not_go_in(rows):
    plain, offset, _, _ = rows
    a, b = model(plain), model(offset)
    x = state()
    with torch.no_grad():
        ya, yb = a(x, FORCE), b(x, FORCE)
        za, zb = a(ya, FORCE), b(yb, FORCE)
    for y, w in ((ya, yb), (za, zb)):
        d = w["t"] - y["t"]
        assert torch.allclose(d[:, 2:11], torch.full_like(d[:, 2:11], 0.5), atol=0.02)  # once, not once a day
    assert torch.equal(a._last[1].temp, b._last[1].temp) and torch.equal(a._last[1].lnps, b._last[1].lnps)


def test_the_first_day_has_the_core_of_the_lessons(rows):
    """``first_day`` (design.md §65.70): the day from an analysis is that of the core without the mendings, every later one that of the mended core."""
    col = {"bl_scalars": False, "convection": False, "condensation": False, "radiation": False, "newtonian": True}
    kw = dict(input_remap="face", output_remap="face", remap_nmax=6, lsm=np.zeros((32, 64)))
    two = {"scalar_order": 2, "pv_order": 2}
    mended = dict(dual_variables={**two, "ke_corners": -0.37, "cfl_total": 0.05}, column_physics={**col, "dry_adjustment": True}, **kw)
    a, b = model(rows[0], dual_variables=two, column_physics=col, **kw), model(rows[0], **mended)
    c = model(rows[0], first_day={"ke_corners": 0.0, "cfl_total": None, "dry_adjustment": False}, **mended)
    x = {**state(), "t2m": torch.full((2, 32, 64), 285.0)}
    same = lambda y, z: all(torch.equal(y[k], z[k]) for k in ("t", "u", "z", "sp"))  # noqa: E731
    with torch.no_grad():
        first = c(x, FORCE)
        assert same(first, a(x, FORCE)) and not same(first, b(x, FORCE)) and c.core.cfl_splits == 0
        b._last = c._last  # the mended core goes on from the same end of the day
        second = c(first, FORCE)
        assert same(second, b(first, FORCE)) and c.core.cfl_splits > 0 and c.column.opt.dry_adjustment
        assert same(c(x, FORCE), first)  # another forecast
    for wrong in ({"ke_corners": -0.2}, {"cfl": None}):
        with pytest.raises(ValueError, match="first_day"):
            model(rows[0], first_day=wrong, **mended)


def network(tmp_path, P, L, xyz, scale):
    torch.manual_seed(0)
    cin, cout = len(start_signs()) + 6, 2 * P + L
    net = UNet(cin, cout, 8)
    torch.nn.init.normal_(net.last.weight, std=1.0)
    keep = {v: {"clim": np.zeros((3, 1 if v == "sp" else 13, 32, 64), np.float32), "sd": np.full(1 if v == "sp" else 13, 1e5 if v in ("z", "sp") else 300.0), "full_mean": np.zeros(5),
                "full_sd": np.full(5, 300.0)} for v in ("u", "v", "t", "q", "z", "sp")}
    ck = {"state": net.state_dict(), "sets": "start", "cin": cin, "cout": cout, "width": 8, "blocks": 1, "keep": {"start": keep}, "xyz": xyz, "amp": np.array(scale[0]),
          "bamp": np.array(scale[1]), "qamp": np.full(L, scale[2]), "lat": LAT, "lon": LON, "land": np.zeros((32, 64)), "height": np.zeros((32, 64)), "mirror": True,
          "out_signs": np.ones(cout)}
    torch.save(ck, tmp_path / "net.pt")
    return str(tmp_path / "net.pt")


def test_the_panel_gives_the_day_its_source_and_offset(rows, tmp_path):
    plain, _, P, L = rows
    mesh = SphereMesh.icosahedral(2)
    xyz = np.asarray(mesh.xyz) / float(mesh.radius)
    unit = np.concatenate([np.full(L, 1e-6), np.full(L, 0.3), [1e-4]])
    norm = np.sqrt(4 * np.pi) * float(mesh.radius)  # what the modes give a map of rms 1
    f = network(tmp_path, P, 13, xyz, (unit * norm, unit * norm, 1e-5 * norm))
    m = model(plain, panel={"file": f, "by_day": [1.0, 0.5]})
    bare = model(plain)
    x = state()
    with torch.no_grad():
        y = m(x, FORCE)
        push, off = m.pi.push.clone(), m.offset.clone()
        S, B, q = DayPanel(m.pi, f, LEVELS)(x, torch.tensor([0, 0]))[0::2] + (None,)
        assert torch.allclose(push, S) and torch.allclose(off, B)
        z = bare(x, FORCE)
        m(y, FORCE)
    assert m.panel.day == 2 and torch.isfinite(m.pi.push).all()
    assert push.abs().max() > 0 and not torch.allclose(y["t"], z["t"], atol=1e-4)
    assert m._last[1].temp.shape == bare._last[1].temp.shape
    with torch.no_grad():
        m(state(), FORCE)  # a new forecast counts its days afresh
    assert m.panel.day == 1
    assert set(FULL) <= set(LEVELS)


def test_what_the_network_says_is_in_the_units_of_its_file(rows, tmp_path):
    plain, _, P, L = rows
    mesh = SphereMesh.icosahedral(2)
    norm = np.sqrt(4 * np.pi) * float(mesh.radius)
    unit = np.concatenate([np.full(L, 1e-6), np.full(L, 0.3), [1e-4]])
    m = model(plain)
    panel = DayPanel(m.pi, network(tmp_path, P, 13, np.asarray(mesh.xyz) / float(mesh.radius), (unit * norm, 2 * unit * norm, 1e-5 * norm)), LEVELS)
    panel.mirror = None
    ring = torch.tensor(np.sqrt(3) * np.sin(np.deg2rad(LAT)), dtype=torch.float32)[:, None]  # rms 1 on the sphere, of degree 1

    class Says(torch.nn.Module):
        def forward(self, c):
            return ring.expand(len(c), 2 * P + 13, 32, 64)

    panel.net = Says()
    push, vapour, offset = panel(state(), torch.tensor([0, 0]))
    w = torch.as_tensor(np.asarray(mesh.mass), dtype=push.dtype)
    rms = lambda x: ((x**2 * w).sum(-1) / w.sum()).sqrt()[0]  # noqa: E731
    want = torch.tensor(unit, dtype=push.dtype)
    assert torch.allclose(rms(push), want, rtol=0.03) and torch.allclose(rms(offset), 2 * want, rtol=0.03)
    assert torch.allclose(rms(vapour), torch.full((13,), 1e-5, dtype=push.dtype), rtol=0.03)
