"""Where births come from: share born within 1000 km of a sub-threshold extremum the day before, and their latitudes (design.md §65.6). usage: python -I scripts/topo/birth_origin.py SIGN WORLD1,WORLD2 (run from the repository root)."""
import os, sys, numpy as np, torch
sys.path.insert(0, '.')
from ncore.manifold.persistence import diagram, grid_edges
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ph_events import match
run = 'runs/topo/e12'
T = np.load(f'{run}/truth.fields.npy', mmap_mode='r'); N, D, K, H, W = T.shape
E = grid_edges(H, W)
lat = np.deg2rad(np.linspace(-87.1875, 87.1875, H)); lon = np.deg2rad(np.arange(W) * 360.0 / W)
la, lo = np.meshgrid(lat, lon, indexing='ij')
xyz = np.stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
latv = la.reshape(-1)
rad = 1000/6371.
SIGN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
WORLDS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['pure', 'law']
def bars(f):
    Dg, pr = diagram(torch.as_tensor(np.asarray(f, np.float64).reshape(-1)), E, SIGN, 0.0)
    return pr[:, 0], (Dg[:, 1]-Dg[:, 0]).numpy()
def check(seqs, name):
    nb = ns = 0; lat_b = []; grow = []; seeds_all = 0
    for seq in seqs:
        for d in range(len(seq)-1):
            v0, p0 = bars(seq[d]); v1, p1 = bars(seq[d+1])
            big0, big1 = xyz[v0[p0 > 200]], xyz[v1[p1 > 200]]
            seed0 = xyz[v0[(p0 <= 200)]]
            # births: big on d+1 not matched to big on d
            if len(big1) == 0: continue
            dd = np.arccos(np.clip(big1 @ big0.T, -1, 1)) if len(big0) else np.full((len(big1), 1), 9.)
            born = big1[dd.min(1) > rad]
            for b in born:
                nb += 1
                lat_b.append(np.degrees(np.arcsin(b[2])))
                if len(seed0) and np.arccos(np.clip(seed0 @ b, -1, 1)).min() <= rad: ns += 1
            seeds_all += len(seed0)
    lat_b = np.array(lat_b)
    print(f'{name}: births {nb}, from a sub-threshold seed within 1000 km on the day before: {ns/max(nb,1):.2f}; '
          f'|lat| of births: <30 {np.mean(np.abs(lat_b)<30):.2f} 30-60 {np.mean((np.abs(lat_b)>=30)&(np.abs(lat_b)<60)):.2f} >=60 {np.mean(np.abs(lat_b)>=60):.2f}; seeds per day {seeds_all/(len(seqs)*(D-1)):.1f}')
check([np.asarray(T[i, :, 0]) for i in range(N)], "era5")
for w in WORLDS:
    F = np.load(f'{run}/{w}.fields.npy', mmap_mode='r')
    check([np.asarray(F[i, m, :, 0]) for i in range(N) for m in range(F.shape[1])], w)
