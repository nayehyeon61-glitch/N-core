"""scripts/topo/crps_centred.py: two worlds of the same law, the members of one centred, those of the other independent, score alike once each has its own measured pair factor."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "scripts" / "topo" / "crps_centred.py"
DAYS, VARS, M = 2, ["z500", "t850"], 4


@pytest.fixture
def worlds(tmp_path):
    """Fields [8 dates, 4 members, 2 days, 2 variables, 16, 32] around a truth of the members' own law, and the pair factors of both ways to draw."""
    rng = np.random.default_rng(0)
    truth, d = rng.standard_normal((8, DAYS, 2, 16, 32)), rng.standard_normal((8, M, DAYS, 2, 16, 32))
    centred = (d - d.mean(1, keepdims=True)) * np.sqrt(M / (M - 1))
    for name, f, c in (("new", centred, np.sqrt((M - 1) / M)), ("ref", d, 1.0)):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / f"{name}.fields.npy", f)
        np.save(tmp_path / name / "truth.fields.npy", truth)
        json.dump({"members": M, "c": {v: [c] * DAYS for v in VARS}}, open(tmp_path / f"{name}.json", "w"))
    return tmp_path


def run(at, *files):
    r = subprocess.run([sys.executable, "-I", str(TOOL), str(at / "new"), str(at / "ref"), "--leads", "1", "2", "--vars", *VARS, "--centring", *(str(at / f) for f in files)],
                       capture_output=True, text=True)
    return r, {k: [float(x) for x in re.findall(rf"^{k} +\w+ +([+-][\d.]+)%.*?\| +([+-][\d.]+)%", r.stdout, re.M) for x in x] for k in ("fair CRPS", "measured CRPS")}


def test_each_world_has_its_own_factor(worlds):
    r, got = run(worlds, "new.json", "ref.json")
    assert r.returncode == 0 and len(got["measured CRPS"]) == 4
    assert np.abs(got["measured CRPS"]).max() < 2.0  # the same law scores alike
    assert max(got["fair CRPS"]) < -10.0  # what the fair estimate takes for skill


def test_one_file_counts_for_both(worlds):
    one, two = run(worlds, "ref.json"), run(worlds, "ref.json", "ref.json")
    assert one[0].returncode == 0 and one[0].stdout == two[0].stdout
    assert one[1]["measured CRPS"] == one[1]["fair CRPS"]


def test_other_numbers_of_members_or_files_are_refused(worlds):
    json.dump({"members": 8, "c": {v: [1.0] * DAYS for v in VARS}}, open(worlds / "eight.json", "w"))
    assert "another number of members" in run(worlds, "new.json", "eight.json")[0].stderr
    assert "one for each" in run(worlds, "new.json", "ref.json", "ref.json")[0].stderr
