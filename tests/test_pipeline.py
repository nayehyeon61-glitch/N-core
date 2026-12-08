import numpy as np
import torch

from ncore.downscaling import FlowDownscaler
from ncore.downscaling.pipeline import Downscaler, save_stats


def test_downscaler_roundtrip(tmp_path):
    C = 5
    stats = {
        "mean": np.full((C, 1, 1), 280.0, np.float32),
        "std": np.full((C, 1, 1), 10.0, np.float32),
        "s_mean": np.zeros((2, 1, 1), np.float32),
        "s_std": np.ones((2, 1, 1), np.float32),
    }
    save_stats(tmp_path / "stats.npz", stats, np.zeros((2, 64, 128), np.float32),
               ["a", "b", "c", "d", "e"], np.linspace(-87, 87, 64))
    m = FlowDownscaler(C, 2, (64, 128), "ml", 0.5, base=8)
    torch.save(m.state_dict(), tmp_path / "fm_mu2nu_spectral.pt")
    torch.save(m.encoder.state_dict(), tmp_path / "regression.pt")
    (tmp_path / "config.json").write_text('{"base": 8}')
    lr = torch.full((2, C, 32, 64), 280.0)
    out = Downscaler(tmp_path, "fm_mu2nu_spectral")(lr, n=3, steps=2)
    assert out.shape == (2, 3, C, 64, 128)
    reg = Downscaler(tmp_path, "reg", base=8)(lr)
    assert torch.allclose(reg, torch.full_like(reg, 280.0), atol=1e-4)  # zero-init head
