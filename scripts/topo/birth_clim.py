"""ERA5 birth density of z500 lows and highs per 15° latitude band, training years 2015–2017 (design.md §65.6)."""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from ncore.manifold.persistence import diagram, grid_edges
H, W = 32, 64
E = grid_edges(H, W)
lat = np.deg2rad(np.linspace(-87.1875, 87.1875, H)); lon = np.deg2rad(np.arange(W) * 360.0 / W)
la, lo = np.meshgrid(lat, lon, indexing='ij')
xyz = np.stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
rad = 1000/6371.
bands = np.arange(-90, 91, 15)
out = {}
for sign, name in ((1.0, 'low'), (-1.0, 'high')):
    hist = np.zeros(len(bands)-1); ndays = 0
    for y in (2015, 2016, 2017):
        z = np.load(f'data/era5_5p625_daily/{y}/z.npy', mmap_mode='r')[:, 7]  # 500 hPa = level index 7?
        prev = None
        for d in range(z.shape[0]):
            Dg, pr = diagram(torch.as_tensor(np.asarray(z[d], np.float64).reshape(-1)), E, sign, 200.0)
            c = xyz[pr[:, 0]] if len(pr) else np.zeros((0, 3))
            if prev is not None and len(c):
                dd = np.arccos(np.clip(c @ prev.T, -1, 1)) if len(prev) else np.full((len(c), 1), 9.)
                born = c[dd.min(1) > rad]
                hist += np.histogram(np.degrees(np.arcsin(born[:, 2])), bands)[0]
                ndays += 1
            prev = c
    out[name] = hist / ndays
    print(name, 'births/day per 15° band (S→N):', np.round(hist / ndays, 2), 'total', round(hist.sum()/ndays, 2))
np.save('runs/topo/birth_clim_2015_2017.npy', np.stack([out['low'], out['high']]))
