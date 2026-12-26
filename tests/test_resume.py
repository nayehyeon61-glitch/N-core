"""A forecast that was interrupted goes on bit for bit (ncore/resume.py, design.md §65.62)."""
import copy
import subprocess
import sys

import numpy as np
import pytest
import torch
from test_day_offset import with_drift
from test_day_parts import FORCE, LAT, LEVELS, LON, model, rows, state  # noqa: F401 (rows: a fixture)

from ncore.forecast import Forecaster
from ncore.resume import Changed, Going


class Part(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net, self.table, self.board = torch.nn.Linear(2, 2), torch.arange(4.0), None
        self.dice, self.other = torch.Generator().manual_seed(1), np.random.default_rng(2)


class Whole(torch.nn.Module):
    """Values of every sort that a model carries, some of them in two places."""

    def __init__(self):
        super().__init__()
        self.part, self.seen, self.said, self.by_name = Part(), [], (torch.zeros(3), [1, 2]), {"a": np.zeros(3), "part": None}
        self.by_name["part"], self.same, self.read = self.part, self.part.table, np.broadcast_to(np.zeros(1), (5, 2))

    def go(self):
        with torch.no_grad():
            self.part.board = {"depth": torch.rand(3, generator=self.part.dice), "last": self.part.board}
            self.part.table += float(self.part.other.random())  # in its place, seen under both names
            self.said[0][1] += self.part.board["depth"].sum()
            self.said[1][0] += 1
            self.by_name["a"][2] += 0.1 * float(self.part.board["depth"][0])
            self.by_name[len(self.seen)] = self.part.net(self.part.table[:2])
            self.seen.append(self.part.board)

    def told(self):
        return [self.part.board, self.same, self.said, self.by_name["a"], [self.by_name[k] for k in range(len(self.seen))], [b["depth"] for b in self.seen]]


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else np.array_equal(a, b)


def test_what_has_changed_is_found_and_put_back(tmp_path):
    torch.manual_seed(0)
    a = Whole()
    b = copy.deepcopy(a)  # built in the same way
    was, is_ = Changed(a), Changed(b)
    assert was.now() == {}
    for _ in range(3):
        a.go()
    found = was.now()
    assert ("part", "_modules") not in found and not any("net" in p for p in found)  # what stays is not written down
    torch.save(found, tmp_path / "f.pt")
    is_.put(torch.load(tmp_path / "f.pt", weights_only=False))
    assert same(a.told(), b.told()) and b.same is b.part.table and b.seen[-1] is b.part.board and b.by_name["part"] is b.part
    a.go()
    b.go()
    assert same(a.told(), b.told())


def world(rows_, tmp_path):
    """The small core whose days remember: an annihilation that reads what the last day needed, a drift from the second day on and a random force."""
    M, V = model(rows_[0]).pi.inv.shape
    P, L = rows_[2:]
    T, tables = torch.arange(L, 2 * L), torch.load(rows_[0], weights_only=False)
    size = torch.cat([torch.full((L,), 1e-6), torch.full((L,), 0.2), torch.tensor([1e-4])])
    torch.save({**tables, "Q": tables["Q"] * size**2}, tmp_path / "forced.pt")
    days = torch.zeros(2, 3, P, M)
    days[1, 0, T, 3] = 0.1
    m = with_drift((str(tmp_path / "forced.pt"), *rows_[1:]), tmp_path, days)
    m.pi.annihilation.D[..., T, 12 * P + T] = 0.5
    m.pi.noise, m.pi.generator, m.yesterday = 1.0, torch.Generator().manual_seed(9), torch.zeros(2, P, V)
    m.yesterday[:, T] = 0.5
    fc = Forecaster.__new__(Forecaster)
    fc.L, fc.lat, fc.lon, fc.cosz, fc.models, fc.specs = len(LEVELS), LAT, LON, None, {"w": m}, {"w": "core:"}
    fc.climatology = lambda times: torch.zeros(2, 5 * len(LEVELS) + 1, len(LAT), len(LON))
    return fc, m


def test_a_forecast_goes_on_bit_for_bit(rows, tmp_path):  # noqa: F811
    with torch.no_grad():
        fc, m = world(rows, tmp_path)
        whole, kept = fc.run(state(), FORCE["time"], 5)["w"], m.needed.clone()
        assert np.isfinite(whole).all() and np.abs(whole[0] - whole[1]).max() > 0  # the members have their own random force

        def stops(day):
            told.append(day)
            if day.startswith("day 4"):
                raise KeyboardInterrupt

        told, path = [], str(tmp_path / "w.going.pt")
        fc, m = world(rows, tmp_path)
        with pytest.raises(KeyboardInterrupt):
            fc.run(state(), FORCE["time"], 5, log=stops, keep=Going(path, 2, Changed(m), "tag", {"told": told}))
        for tag, begins in (("another run", 1), ("tag", 3)):
            told = []
            fc, m = world(rows, tmp_path)
            going = Going(path, 9, Changed(m), tag, {"told": told})
            assert (going.had is None) == (begins == 1)
            out = fc.run(state(), FORCE["time"], 5, log=told.append, keep=going)["w"]
            assert told == [f"day {k}/5" for k in range(1, 6)]
            assert np.array_equal(out, whole) and torch.equal(m.needed, kept), begins
        going.over()
        assert not (tmp_path / "w.going.pt").exists()


def test_pieces_share_what_was_loaded_and_only_the_missing_ones_are_made_again(tmp_path):
    code = """
import sys
from ncore.resume import in_pieces
print("loaded", flush=True)
name, own = in_pieces(sys.argv[1], [0, 4, 8])
print("piece", name, flush=True)
if name == int(sys.argv[2]):
    sys.exit(3)
open(own + "/answer", "a").write(str(2 * name))
"""
    out = tmp_path / "world"

    def run(fails):
        r = subprocess.run([sys.executable, "-c", code, str(out), str(fails)], capture_output=True, text=True)
        return r.returncode, sorted(r.stdout.split("\n")[:-1])

    answers = lambda: {n: (tmp_path / f"world.q{n}" / "answer").exists() and (tmp_path / f"world.q{n}" / "answer").read_text() for n in (0, 4, 8)}  # noqa: E731
    assert run(4) == (1, ["loaded", "piece 0: done", "piece 4: ended with 3", "piece 8: done"])  # loaded once, and what the pieces print is in their logs
    assert answers() == {0: "0", 4: False, 8: "16"} and (tmp_path / "world.q8.log").read_text() == "piece 8\n"
    assert run(-1) == (0, ["loaded", "piece 4: done"])
    assert answers() == {0: "0", 4: "8", 8: "16"}
