"""scripts/topo/member_centring.py: how much of the members' noise stays in their mean, from groups with other random numbers."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "scripts" / "topo" / "member_centring.py"


def groups(tmp_path, n, centred):
    """Fields [3 dates, 4 members, 2 days, 2 variables, 16, 32]: the same course for all, the draws of a group with or without a sum of zero."""
    rng = np.random.default_rng(0)
    course, names = rng.standard_normal((3, 1, 2, 2, 16, 32)), []
    for g in range(n):
        d = rng.standard_normal((3, 4, 2, 2, 16, 32))
        names.append(str(tmp_path / f"{g}.npy"))
        np.save(names[-1], course + (d - d.mean(1, keepdims=True) if centred else d))
    return names


def run(files, out):
    return subprocess.run([sys.executable, "-I", str(TOOL), *files, "--vars", "z500", "t850", "--out", str(out)], capture_output=True, text=True)


@pytest.mark.parametrize("centred, share", [(True, 0.0), (False, 1.0)])
def test_the_share_of_the_noise_that_stays(tmp_path, centred, share):
    files, got = groups(tmp_path, 4, centred), {}
    for n in (2, 4):
        assert run(files[:n], tmp_path / f"{n}.json").returncode == 0
        got[n] = json.load(open(tmp_path / f"{n}.json"))
        assert got[n]["groups"] == n and got[n]["members"] == 4 and got[n]["dates"] == 3
    off = {n: np.abs(np.array([got[n]["R"][v] for v in ("z500", "t850")]) - share).max() for n in got}
    assert off[2] < 0.15 and off[4] < 0.1
    c = np.array(got[4]["c"]["z500"])
    assert np.allclose(c, np.sqrt((share + 3) / 4), atol=0.02)


def test_one_group_or_groups_of_other_shapes_are_refused(tmp_path):
    files = groups(tmp_path, 2, True)
    assert "one group alone" in run(files[:1], tmp_path / "x.json").stderr
    np.save(files[1], np.load(files[1])[:2])
    assert "shapes differ" in run(files, tmp_path / "x.json").stderr
