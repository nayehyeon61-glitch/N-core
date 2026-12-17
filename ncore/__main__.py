"""Command line of N-core (design.md §53), in the style of anemoi-inference / MPAS: one configuration file.

    python -m ncore worlds                         # the registered worlds
    python -m ncore config --world v6do > run.yaml # a starting configuration (edit it)
    python -m ncore run run.yaml                   # forecast → NetCDF/Zarr (+ scores, + viewer)
    python -m ncore run run.yaml --set dates=[2020-03-01,2020-03-08] --set output.path=f.nc
    python -m ncore view forecast.nc --out viewer.html [--data data/era5_5p625_daily] [--baselines table.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _worlds(_):
    from ncore.api import NCore

    for name, w in NCore.worlds().items():
        print(f"{name:12s} {w.section:10s} members {w.members}  {w.about}")
        if w.scores:
            print(f"{'':12s} {'':10s} reference scores: {json.dumps(w.scores)}")


def _config(a):
    import yaml

    from ncore.api import DEFAULT_CONFIG, NCore

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["world"] = a.world
    w = NCore.worlds().get(a.world)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    head = ["# N-core run configuration (python -m ncore run THIS_FILE)",
            f"# world: {a.world}" + (f" — {w.about} ({w.section})" if w else ""),
            "# dates: a list of YYYY-MM-DD, or {start: ..., end: ..., every_days: 7}",
            "# members / warm_start: null = the world's own (members 4 and warm start for the v6 worlds)",
            "# output.path: .nc (NetCDF) or .zarr; viewer: an .html path for the forecast viewer (or null)"]
    print("\n".join(head) + "\n" + text, end="")


def _run(a):
    from ncore.api import NCore, load_config

    cfg = load_config(a.config, a.set)
    m = NCore(cfg["world"], data=cfg["data"], members=cfg["members"], seed=cfg["seed"], threads=cfg["threads"],
              warm_start=cfg["warm_start"])
    ds = m.forecast(cfg["dates"], days=int(cfg["lead_days"]), keep_members=bool(cfg["output"].get("keep_members")))
    path = cfg["output"]["path"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if path.endswith(".zarr"):
        ds.to_zarr(path, mode="w")
    else:
        ds.to_netcdf(path)
    print(f"wrote {path}")
    scores = None
    if cfg["verify"]:
        try:
            scores = m.score(ds)
            for f, s in scores.items():
                print(f"{f:5s} RMSE " + " ".join(f"{x:8.2f}" for x in s["rmse"]) + "   ACC " +
                      " ".join(f"{x:5.2f}" for x in s["acc"]))
            with open(os.path.splitext(path)[0] + "_scores.json", "w") as f:
                json.dump({"config": cfg, "scores": scores}, f, indent=1)
        except ValueError as e:
            print(f"no verification: {e}")
    if cfg["viewer"]:
        from ncore.viewer import write_viewer

        write_viewer(ds, cfg["viewer"], truth=m.truth(ds) if scores is not None else None, scores=scores)
        print(f"wrote {cfg['viewer']}")


def _view(a):
    import xarray as xr

    from ncore.viewer import write_viewer

    ds = xr.open_dataset(a.forecast)
    truth = scores = None
    if a.data:
        from ncore.api import NCore

        m = NCore("climatology", data=a.data)
        m.world.name = ds.attrs.get("world", "forecast")
        truth = m.truth(ds)
        if truth is not None:
            scores = m.score(ds, truth=truth)
    base = json.load(open(a.baselines)) if a.baselines else None
    write_viewer(ds, a.out, truth=truth, scores=scores, baselines=base)
    print(f"wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ncore", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worlds", help="list the registered worlds").set_defaults(fn=_worlds)
    c = sub.add_parser("config", help="print a starting run configuration (YAML)")
    c.add_argument("--world", default="v6do")
    c.set_defaults(fn=_config)
    r = sub.add_parser("run", help="run a configuration")
    r.add_argument("config", nargs="?", default=None, help="YAML or JSON (absent: the defaults)")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a key (dotted for output.*)")
    r.set_defaults(fn=_run)
    v = sub.add_parser("view", help="write the HTML viewer of a forecast file")
    v.add_argument("forecast")
    v.add_argument("--out", default="viewer.html")
    v.add_argument("--data", default=None, help="ERA5 daily data directory: adds the analysis, errors and scores")
    v.add_argument("--baselines", default=None, help="a scripts/wb2_baselines.py score table to draw with the scores")
    v.set_defaults(fn=_view)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
