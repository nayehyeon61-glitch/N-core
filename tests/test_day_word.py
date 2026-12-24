"""What the word network's script measures of nature's boards (scripts/topo/day_word.py)."""
import datetime as dt
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_net as dn  # noqa: E402
import day_word  # noqa: E402


def test_natures_depths_at_every_latitude(tmp_path):
    rng = np.random.default_rng(0)
    raw = (rng.gamma(1.0, 2.0, (24, 6, 6, 8, 12)) * (rng.random((24, 6, 6, 8, 12)) < 0.6)).astype(np.float16)
    np.save(tmp_path / "2014.npy", raw)
    days = [dt.date(2014, 1, 1) + dt.timedelta(days=i) for i in range(4)]  # their four hours: the times 4 … 19 of the year
    q = day_word.depths(SimpleNamespace(boards=str(tmp_path)), days, {"kept": {"levels": np.array([0, 0.5, 1.0])}})
    assert q.shape == (12, 8, 3)
    z = np.log1p(raw[4:20, :, :2].astype(np.float32)).reshape(16, 12, 8, 12)
    turned = dn.mirror_of("pairs")[0]
    for k, y in ((0, 1), (5, 6), (11, 0)):
        v = np.concatenate([z[:, k, y].ravel(), z[:, turned[k], 7 - y].ravel()])
        np.testing.assert_allclose(q[k, y], np.quantile(v, [0, 0.5, 1]), atol=2e-3)
        np.testing.assert_allclose(q[k, y], q[turned[k], 7 - y])  # a latitude has the pairs of the other half too
