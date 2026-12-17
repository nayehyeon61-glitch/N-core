# Offline diagnostics of the Π·Itô law (design.md §54)

Throwaway-style research scripts of the 12-17 PINN loop. They read the mode-space samples written by
`scripts/pinn_pi_fit.py prep` (path `/home/user/runs/pinn/modes.pt`, not committed: 549 days × 27 × 1955) and write the
JSON files in `docs/results/pinn/`. Train 2015–16, test 2017; NLL per real degree of freedom.

| script | question | result file |
|---|---|---|
| lim_fdt.py | stationarity FDT (Q = I − M Mᴴ) of the day propagator | lim_fdt.json |
| noise_forms.py | noise forms with the mean fixed: free Q, GFINN 2θΓ(m), mode temperatures, two baths | noise_forms_clim.json |
| split.py | largest FDT share (Q − 2θΓ ⪰ 0), alignment, state-dependent gain | split_clim.json |
| shape.py | noise diagonal in the law's own normal modes; spectral laws in \|λ\| | shape_clim.json |
| ledger.py | one-day energy ledger (core loss, law mean part, noise, annihilation) | ledger_clim.json |
| ann_gain.py | noise amplitude driven by the law's annihilated energy (κ) | ann_gain_clim.json |
| einstein.py | energy of each Kähler part vs the noise (energy metric, v6do tables) | einstein_v6do.json |
| port.py | explained share of each Kähler part of the v6do law alone / GENERIC subsets | port_v6do.json |
| churn.py | Onsager least-dissipation price λ: explained (2017) vs energy churned (W/m²) | churn_energy.json |
| check_tables.py | explained energy of a Π table through PiField (sanity check of a refit) | — |
