"""A self-contained HTML viewer of an N-core forecast (design.md §53), after PlaSim's model GUI (maps, zonal-mean
sections, time series) and the score pages of WeatherBench2: one file, no server, no external scripts.

    from ncore.viewer import write_viewer
    write_viewer(ds, "viewer.html", truth=truth_ds, scores=scores, baselines=wb2_table)

Panels: a map of the chosen field, initial date and lead day (forecast, ERA5 or error), the zonal-mean section of
temperature or zonal wind against latitude and pressure, the RMSE and anomaly correlation by lead day (with
WeatherBench2 baselines when given) as a chart and a table, and a configuration builder that writes the YAML of
``python -m ncore run`` (the model starter).
"""

from __future__ import annotations

import base64
import html
import json
import os

import numpy as np

FIELDS = {  # key → (variable, level or None, label, units)
    "z500": ("geopotential", 500, "Geopotential 500 hPa", "m²/s²"),
    "t850": ("temperature", 850, "Temperature 850 hPa", "K"),
    "u250": ("u_component_of_wind", 250, "Zonal wind 250 hPa", "m/s"),
    "q700": ("specific_humidity", 700, "Specific humidity 700 hPa", "kg/kg"),
    "sp": ("surface_pressure", None, "Surface pressure", "Pa"),
}
SECTIONS = {"t": ("temperature", "Temperature (zonal mean)", "K"), "u": ("u_component_of_wind",
                                                                        "Zonal wind (zonal mean)", "m/s")}


def _pack(a: np.ndarray) -> dict:
    """float array → int16 with scale and offset, base64 (NaN → −32768)."""
    a = np.asarray(a, np.float64)
    fin = np.isfinite(a)
    lo, hi = (float(a[fin].min()), float(a[fin].max())) if fin.any() else (0.0, 1.0)
    scale = (hi - lo) / 65000.0 or 1.0
    q = np.where(fin, np.round((a - lo) / scale) - 32500, -32768).astype("<i2")
    return {"b64": base64.b64encode(q.tobytes()).decode(), "lo": lo, "scale": scale, "shape": list(a.shape)}


def _sel(ds, var, level):
    x = ds[var]
    return x.sel(level=level) if level is not None else x


BASELINE_MODELS = ("hres", "ens_mean", "graphcast", "neuralgcm", "pangu", "fuxi")  # drawn (≤ 7 hues with the core)
REFERENCES = ("persistence", "climatology")  # drawn as neutral dashed reference lines


def write_viewer(ds, path: str, truth=None, scores: dict | None = None, baselines: dict | None = None,
                 lsm: np.ndarray | None = None, max_dates: int = 8, title: str | None = None,
                 baseline_models=BASELINE_MODELS) -> str:
    """Write the viewer of a forecast Dataset (ncore.api layout) to ``path``; returns the path. ``truth``: ERA5 in
    the same layout (adds the analysis and error views); ``scores``: NCore.score output; ``baselines``: a
    scripts/wb2_baselines.py table (``baseline_models`` and the references persistence and climatology are drawn
    with the core's RMSE / ACC, every model is in the table); ``lsm``: land–sea mask [lat, lon]
    for the coastline (default: the data directory's static.npz when ds.attrs has none)."""
    n = min(ds.sizes["time"], max_dates)
    ds = ds.isel(time=slice(0, n))
    truth = truth.isel(time=slice(0, n)) if truth is not None else None
    lat = ds["latitude"].values.astype(float)
    lon = ds["longitude"].values.astype(float)
    if lsm is None:
        for cand in ("data/era5_5p625_daily/static.npz", os.path.join(os.path.dirname(__file__), "..", "data",
                                                                     "era5_5p625_daily", "static.npz")):
            if os.path.exists(cand):
                lsm = np.load(cand)["land_sea_mask"]
                break
    fields, sections = {}, {}
    for k, (var, lev, label, units) in FIELDS.items():
        if var not in ds:
            continue
        f = _sel(ds, var, lev).transpose("time", "prediction_timedelta", "latitude", "longitude").values
        rec = {"label": label, "units": units, "fc": _pack(f)}
        if truth is not None:
            t = _sel(truth, var, lev).transpose("time", "prediction_timedelta", "latitude", "longitude").values
            rec["tr"] = _pack(t)
            rec["err"] = _pack(f - t)
        fields[k] = rec
    for k, (var, label, units) in SECTIONS.items():
        if var not in ds:
            continue
        f = ds[var].mean("longitude").transpose("time", "prediction_timedelta", "level", "latitude").values
        rec = {"label": label, "units": units, "fc": _pack(f)}
        if truth is not None:
            t = truth[var].mean("longitude").transpose("time", "prediction_timedelta", "level", "latitude").values
            rec["tr"] = _pack(t)
            rec["err"] = _pack(f - t)
        sections[k] = rec
    series = []
    if scores:
        series.append({"name": f"N-core {ds.attrs.get('world', '')}".strip(), "kind": "own",
                       **{f: s for f, s in scores.items()}})
    if baselines:
        models = baselines.get("models", {})
        order = [m for m in baseline_models if m in models] + [m for m in REFERENCES if m in models] + \
            [m for m in models if m not in baseline_models and m not in REFERENCES]
        for name in order:
            s = models[name]
            kind = "ref" if name in REFERENCES else ("model" if name in baseline_models else "table")
            series.append({"name": name, "kind": kind, **{f: {"rmse": s["rmse"][f], "acc": s["acc"][f]}
                                                          for f in s["rmse"]}})
    payload = {
        "title": title or f"N-core forecast — {ds.attrs.get('world', 'world')}",
        "attrs": {k: str(v) for k, v in ds.attrs.items() if k != "spec"},
        "dates": [str(np.datetime_as_string(t, unit="D")) for t in ds["time"].values],
        "leads": int(ds.sizes["prediction_timedelta"]),
        "lat": lat.tolist(), "lon": lon.tolist(), "levels": [int(p) for p in ds["level"].values],
        "lsm": None if lsm is None else np.asarray(lsm, np.float32).round(2).tolist(),
        "fields": fields, "sections": sections, "series": series,
        "baseline_note": None if not baselines else baselines.get("init"),
        "worlds": _worlds(),
    }
    page = _TEMPLATE.replace("__TITLE__", html.escape(payload["title"])).replace(
        "__DATA__", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(page)
    return path


def _worlds() -> list[dict]:
    try:
        from ncore.api import NCore

        return [{"name": w.name, "about": w.about, "members": w.members, "section": w.section}
                for w in NCore.worlds().values()]
    except Exception:  # the viewer must not depend on the data files the registry reads
        return []


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<meta name="claude:search" content="Forecast viewer of a weather model: maps of the forecast, the ERA5 analysis and their difference by lead day, a zonal-mean section, and RMSE / anomaly-correlation charts against reference forecasts. Pick a field, date and lead, press play, and build a run configuration. A one-file forecast verification dashboard.">
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10); --mid: #efefef; --coast: rgba(25,25,25,0.55);
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600;
  --series-5: #ee7fac; --series-6: #008a17; --series-7: #6a4ce2; --series-8: #ec4647;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10); --mid: #383838; --coast: rgba(239,239,239,0.6);
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10); --mid: #383838; --coast: rgba(239,239,239,0.6);
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
  --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
  min-height: 100vh; padding: 16px; }
h1 { font-size: 20px; margin: 0 0 4px; font-weight: 600; }
h2 { font-size: 15px; margin: 0 0 8px; font-weight: 600; }
.sub { color: var(--text-secondary); margin: 0 0 16px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 14px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; margin-bottom: 12px; }
.controls label { color: var(--text-secondary); font-size: 13px; display: flex; gap: 6px; align-items: center; }
select, input[type=text], input[type=number] { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--axis); border-radius: 6px; padding: 4px 6px; }
input[type=range] { width: 160px; }
button { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--axis);
  border-radius: 6px; padding: 4px 10px; cursor: pointer; }
.seg button[aria-pressed=true] { background: var(--text-primary); color: var(--surface-1); }
.grid2 { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 14px; }
@media (max-width: 860px) { .grid2 { grid-template-columns: 1fr; } }
.mapwrap { position: relative; }
canvas { width: 100%; height: auto; display: block; border-radius: 6px; }
.colorbar { display: flex; align-items: center; gap: 8px; margin-top: 8px; color: var(--text-secondary); font-size: 12px;
  font-variant-numeric: tabular-nums; }
.colorbar .bar { flex: 1; height: 10px; border-radius: 3px; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 8px; font-size: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.15); display: none;
  font-variant-numeric: tabular-nums; white-space: nowrap; }
svg text { fill: var(--text-secondary); font-size: 11px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: var(--text-secondary); margin-top: 6px; }
.legend span::before { content: ""; display: inline-block; width: 14px; height: 2px; vertical-align: middle; margin-right: 5px;
  background: var(--c); }
table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
details summary { cursor: pointer; color: var(--text-secondary); }
pre { background: var(--page); border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow: auto; font-size: 12px; }
.note { color: var(--text-secondary); font-size: 12px; margin-top: 6px; }
.form { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px; margin-bottom: 10px; }
.form label { display: flex; flex-direction: column; gap: 4px; color: var(--text-secondary); font-size: 12px; }
</style>
</head>
<body>
<div class="viz-root">
<h1 id="title"></h1>
<p class="sub" id="subtitle"></p>

<div class="card">
  <div class="controls">
    <label>Field <select id="field"></select></label>
    <label>Initial date <select id="date"></select></label>
    <label>Lead <input type="range" id="lead" min="1" value="1"><span id="leadv"></span></label>
    <button id="play" type="button" aria-label="Play the lead days">▶ Play</button>
    <span class="seg" id="viewseg"></span>
  </div>
  <div class="grid2">
    <div>
      <h2 id="maptitle"></h2>
      <div class="mapwrap"><canvas id="map" width="768" height="384"></canvas><div class="tip" id="maptip"></div></div>
      <div class="colorbar"><span id="cbmin"></span><div class="bar" id="cbar"></div><span id="cbmax"></span></div>
    </div>
    <div>
      <h2 id="sectitle"></h2>
      <div class="controls"><label>Section <select id="section"></select></label></div>
      <div class="mapwrap"><canvas id="sec" width="480" height="300"></canvas><div class="tip" id="sectip"></div></div>
      <div class="colorbar"><span id="sbmin"></span><div class="bar" id="sbar"></div><span id="sbmax"></span></div>
    </div>
  </div>
</div>

<div class="card" id="scorecard">
  <h2>Scores by lead day</h2>
  <div class="controls">
    <label>Field <select id="sfield"></select></label>
    <span class="seg" id="metseg"></span>
  </div>
  <div class="mapwrap"><svg id="chart" viewBox="0 0 760 300" width="100%" role="img" aria-label="Score by lead day"></svg>
    <div class="tip" id="charttip"></div></div>
  <div class="legend" id="legend"></div>
  <p class="note" id="scorenote"></p>
  <details><summary>Table</summary><div id="table"></div></details>
</div>

<div class="card">
  <h2>Run configuration (model starter)</h2>
  <div class="form">
    <label>World <select id="cw"></select></label>
    <label>Dates (list, or start..end/every)<input type="text" id="cd" value="2020-03-01"></label>
    <label>Lead days <input type="number" id="cl" min="1" max="30" value="10"></label>
    <label>Members (blank = world's own) <input type="number" id="cm" min="1" max="64"></label>
    <label>Output <input type="text" id="co" value="forecast.nc"></label>
    <label>Viewer <input type="text" id="cv" value="viewer.html"></label>
  </div>
  <pre id="yaml"></pre>
  <button id="copy" type="button">Copy YAML</button>
  <p class="note">Save as run.yaml and start it with <code>python -m ncore run run.yaml</code>. <span id="worldabout"></span></p>
</div>
<details class="card"><summary>About this forecast</summary><pre id="attrs"></pre></details>
</div>

<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
const D = JSON.parse(document.getElementById('data').textContent);
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const $ = id => document.getElementById(id);
function unpack(p) {
  const bin = atob(p.b64), n = bin.length / 2, out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    if (v >= 32768) v -= 65536;
    out[i] = v === -32768 ? NaN : (v + 32500) * p.scale + p.lo;
  }
  return {a: out, shape: p.shape};
}
const cache = {};
function arr(kind, key, which) {
  const id = kind + key + which;
  if (!cache[id]) cache[id] = unpack(D[kind][key][which]);
  return cache[id];
}
// colour ramps: sequential blue (steps 100..700), diverging blue - gray - red
const SEQ = ['#cce3fd','#b6d5f8','#9dc8f7','#84b9f3','#6aabf1','#519ced','#338ced','#257de0','#2370cd','#1b64be','#1757ac','#0f4a96','#0e3d7e'];
function hex(h) { return [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)]; }
function ramp(stops, t) {
  t = Math.max(0, Math.min(1, t)); const x = t * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2), f = x - i;
  const a = stops[i], b = stops[i + 1]; return [a[0]+(b[0]-a[0])*f, a[1]+(b[1]-a[1])*f, a[2]+(b[2]-a[2])*f];
}
let SEQS, DIVS;
function buildRamps() {
  SEQS = SEQ.map(hex);
  const mid = hex(css('--mid') || '#efefef');
  DIVS = [hex('#0e3d7e'), hex('#257de0'), hex('#9dc8f7'), mid, hex('#f6aaa9'), hex('#ec4647'), hex('#8f1d1e')];
}
function gradientCSS(stops) { return 'linear-gradient(90deg,' + stops.map(c => 'rgb(' + c.map(Math.round).join(',') + ')').join(',') + ')'; }
const fmt = (v, u) => { const a = Math.abs(v); const s = v === 0 ? '0' : a >= 1000 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 0.1 ? v.toFixed(2) : v.toExponential(2); return s + (u ? ' ' + u : ''); };

const st = {field: Object.keys(D.fields)[0], date: 0, lead: 1, view: 'fc', section: Object.keys(D.sections)[0], sfield: null, metric: 'rmse'};
const hasTruth = Object.values(D.fields).some(f => f.tr);
$('title').textContent = D.title;
$('subtitle').textContent = (D.attrs.world_about || '') + ' · ' + D.dates.length + ' initial date(s) · members ' + (D.attrs.members || '1') +
  ' · commit ' + (D.attrs.commit || '?') + ' · daily means on the 5.625° grid';
for (const [k, f] of Object.entries(D.fields)) $('field').add(new Option(f.label, k));
D.dates.forEach((d, i) => $('date').add(new Option(d, i)));
for (const [k, s] of Object.entries(D.sections)) $('section').add(new Option(s.label, k));
$('lead').max = D.leads;
function seg(el, items, key, cb) {
  el.innerHTML = '';
  items.forEach(([v, label]) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = label;
    b.setAttribute('aria-pressed', st[key] === v); b.onclick = () => { st[key] = v; seg(el, items, key, cb); cb(); }; el.appendChild(b); });
}
seg($('viewseg'), hasTruth ? [['fc','Forecast'],['tr','ERA5'],['err','Error']] : [['fc','Forecast']], 'view', draw);

function slice(a, shape, i, k) { const n = shape[2] * shape[3]; const off = (i * shape[1] + k) * n; return a.subarray(off, off + n); }
function range(x, diverging) {
  let lo = Infinity, hi = -Infinity; for (const v of x) if (isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (diverging) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; return [-m, m]; } return [lo, hi];
}
function drawMap() {
  const f = D.fields[st.field], which = st.view === 'err' && f.err ? 'err' : (st.view === 'tr' && f.tr ? 'tr' : 'fc');
  const P = arr('fields', st.field, which), [N, L, H, W] = P.shape;
  const x = slice(P.a, P.shape, st.date, st.lead - 1);
  // a fixed colour range per field and view over all dates and leads keeps the colours comparable
  const all = which === 'err' ? P.a : P.a; const [lo, hi] = range(all, which === 'err');
  const cv = $('map'), ctx = cv.getContext('2d'), cw = cv.width, ch = cv.height, img = ctx.createImageData(cw, ch);
  const stops = which === 'err' ? DIVS : SEQS;
  for (let py = 0; py < ch; py++) {
    const latv = 90 - 180 * (py + 0.5) / ch; // north at the top
    let fy = (latv - D.lat[0]) / (D.lat[1] - D.lat[0]); fy = Math.max(0, Math.min(H - 1, fy));
    const j0 = Math.min(Math.floor(fy), H - 2), ty = fy - j0;
    for (let px = 0; px < cw; px++) {
      const lonv = 360 * (px + 0.5) / cw; let fx = (lonv - D.lon[0]) / (D.lon[1] - D.lon[0]); fx = ((fx % W) + W) % W;
      const i0 = Math.floor(fx), i1 = (i0 + 1) % W, tx = fx - i0;
      const v = (x[j0*W+i0]*(1-tx) + x[j0*W+i1]*tx)*(1-ty) + (x[(j0+1)*W+i0]*(1-tx) + x[(j0+1)*W+i1]*tx)*ty;
      const c = ramp(stops, (v - lo) / (hi - lo || 1)), o = 4 * (py * cw + px);
      img.data[o] = c[0]; img.data[o+1] = c[1]; img.data[o+2] = c[2]; img.data[o+3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  if (D.lsm) { // coastline: edges between land and sea cells of the 5.625° mask
    ctx.strokeStyle = css('--coast'); ctx.lineWidth = 1.2; ctx.beginPath();
    const cx = i => cw * (D.lon[i] - (D.lon[1]-D.lon[0]) / 2) / 360, cy = j => ch * (90 - (D.lat[j] + (D.lat[1]-D.lat[0]) / 2)) / 180;
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const land = D.lsm[j][i] > 0.5;
      if (land !== (D.lsm[j][(i+1)%W] > 0.5)) { const xx = cx(i) + cw / W; ctx.moveTo(xx, cy(j)); ctx.lineTo(xx, cy(j) + ch / H); }
      if (j + 1 < H && land !== (D.lsm[j+1][i] > 0.5)) { ctx.moveTo(cx(i), cy(j)); ctx.lineTo(cx(i) + cw / W, cy(j)); }
    }
    ctx.stroke();
  }
  $('maptitle').textContent = f.label + ' — ' + ({fc: 'forecast', tr: 'ERA5', err: 'forecast − ERA5'})[which] + ', ' + D.dates[st.date] + ' + ' + st.lead + ' d';
  $('cbmin').textContent = fmt(lo, f.units); $('cbmax').textContent = fmt(hi, f.units); $('cbar').style.background = gradientCSS(stops);
  cv.onmousemove = e => { const r = cv.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, w = (e.clientY - r.top) / r.height;
    const lonv = 360 * u, latv = 90 - 180 * w; let j = Math.round((latv - D.lat[0]) / (D.lat[1]-D.lat[0])), i = Math.round((lonv - D.lon[0]) / (D.lon[1]-D.lon[0]));
    j = Math.max(0, Math.min(H-1, j)); i = ((i % W) + W) % W; const tip = $('maptip');
    tip.style.display = 'block'; tip.style.left = Math.min(e.clientX - r.left + 12, r.width - 150) + 'px'; tip.style.top = (e.clientY - r.top + 12) + 'px';
    tip.textContent = D.lat[j].toFixed(1) + '°, ' + D.lon[i].toFixed(1) + '°E: ' + fmt(x[j*W+i], f.units); };
  cv.onmouseleave = () => { $('maptip').style.display = 'none'; };
}
function drawSection() {
  if (!st.section) { $('sectitle').textContent = ''; return; }
  const s = D.sections[st.section], which = st.view === 'err' && s.err ? 'err' : (st.view === 'tr' && s.tr ? 'tr' : 'fc');
  const P = arr('sections', st.section, which), [N, Ld, L, H] = P.shape;
  const off = (st.date * Ld + st.lead - 1) * L * H, x = P.a.subarray(off, off + L * H);
  const [lo, hi] = range(P.a, which === 'err' || st.section === 'u');
  const cv = $('sec'), ctx = cv.getContext('2d'), cw = cv.width, ch = cv.height, padL = 40, padB = 26;
  ctx.clearRect(0, 0, cw, ch); const stops = (which === 'err' || st.section === 'u') ? DIVS : SEQS;
  const lp = D.levels.map(p => Math.log(p)), y0 = Math.log(1000), y1 = Math.log(Math.min(...D.levels));
  const pw = cw - padL - 6, ph = ch - padB - 6, img = ctx.createImageData(pw, ph);
  for (let py = 0; py < ph; py++) {
    const lnp = y1 + (y0 - y1) * (py + 0.5) / ph; let k = 0; while (k < L - 2 && !(lnp >= Math.min(lp[k], lp[k+1]) && lnp <= Math.max(lp[k], lp[k+1]))) k++;
    const tk = Math.max(0, Math.min(1, (lnp - lp[k]) / (lp[k+1] - lp[k])));
    for (let px = 0; px < pw; px++) {
      const latv = -90 + 180 * (px + 0.5) / pw; let fy = (latv - D.lat[0]) / (D.lat[1]-D.lat[0]); fy = Math.max(0, Math.min(H-1, fy));
      const j = Math.min(Math.floor(fy), H - 2), ty = fy - j;
      const a = x[k*H+j]*(1-ty) + x[k*H+j+1]*ty, b = x[(k+1)*H+j]*(1-ty) + x[(k+1)*H+j+1]*ty, v = a*(1-tk) + b*tk;
      const c = ramp(stops, (v - lo) / (hi - lo || 1)), o = 4 * (py * pw + px);
      img.data[o] = c[0]; img.data[o+1] = c[1]; img.data[o+2] = c[2]; img.data[o+3] = 255;
    }
  }
  ctx.putImageData(img, padL, 6);
  ctx.fillStyle = css('--text-secondary'); ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'right';
  [1000, 850, 500, 250, 100, 50].filter(p => p >= Math.min(...D.levels)).forEach(p => {
    const y = 6 + ph * (Math.log(p) - y1) / (y0 - y1); ctx.fillText(p + '', padL - 4, y + 4); });
  ctx.textAlign = 'center'; [-60, -30, 0, 30, 60].forEach(l => ctx.fillText((l < 0 ? -l + 'S' : l > 0 ? l + 'N' : 'Eq'), padL + pw * (l + 90) / 180, ch - 8));
  $('sectitle').textContent = s.label + ' — ' + ({fc: 'forecast', tr: 'ERA5', err: 'forecast − ERA5'})[which] + ' (hPa × latitude)';
  $('sbmin').textContent = fmt(lo, s.units); $('sbmax').textContent = fmt(hi, s.units); $('sbar').style.background = gradientCSS(stops);
  cv.onmousemove = e => { const r = cv.getBoundingClientRect(), px = (e.clientX - r.left) * cw / r.width - padL, py = (e.clientY - r.top) * ch / r.height - 6;
    if (px < 0 || py < 0 || px > pw || py > ph) { $('sectip').style.display = 'none'; return; }
    const latv = -90 + 180 * px / pw, lnp = y1 + (y0 - y1) * py / ph; let j = Math.round((latv - D.lat[0]) / (D.lat[1]-D.lat[0])); j = Math.max(0, Math.min(H-1, j));
    let k = 0, best = 1e9; lp.forEach((v, i) => { if (Math.abs(v - lnp) < best) { best = Math.abs(v - lnp); k = i; } });
    const tip = $('sectip'); tip.style.display = 'block'; tip.style.left = Math.min(e.clientX - r.left + 12, r.width - 150) + 'px'; tip.style.top = (e.clientY - r.top + 12) + 'px';
    tip.textContent = D.levels[k] + ' hPa, ' + D.lat[j].toFixed(1) + '°: ' + fmt(x[k*H+j], s.units); };
  cv.onmouseleave = () => { $('sectip').style.display = 'none'; };
}
// scores
const sfields = [...new Set(D.series.flatMap(s => Object.keys(s).filter(k => s[k] && s[k].rmse)))];
if (!D.series.length) $('scorecard').style.display = 'none';
sfields.forEach(f => $('sfield').add(new Option(f, f))); st.sfield = sfields[0];
seg($('metseg'), [['rmse','RMSE'],['acc','Anomaly correlation']], 'metric', drawChart);
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(k => span / k <= n) || 10 * mag;
  const t = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) t.push(+v.toFixed(10)); return t;
}
function drawChart() {
  if (!st.sfield) return;
  const svg = $('chart'), Wd = Math.max(320, Math.round(svg.getBoundingClientRect().width) || 760), Ht = Wd < 560 ? 260 : 300;
  const m = {l: 52, r: Wd < 560 ? 78 : 90, t: 12, b: 34};
  svg.setAttribute('viewBox', `0 0 ${Wd} ${Ht}`);
  const all = D.series.filter(s => s[st.sfield]);
  const ser = all.filter(s => s.kind !== 'table');  // drawn: the core, up to six models, the two references
  const colors = ['--series-2','--series-3','--series-4','--series-5','--series-6','--series-7','--series-8'];
  let ci = 0; ser.forEach(s => { s.color = s.kind === 'own' ? 'var(--series-1)' : s.kind === 'ref' ? 'var(--text-secondary)' : `var(${colors[ci++ % 7]})`; });
  const vals = ser.flatMap(s => s[st.sfield][st.metric]); const n = Math.max(...ser.map(s => s[st.sfield][st.metric].length));
  let lo = st.metric === 'acc' ? Math.min(0, ...vals) : 0, hi = st.metric === 'acc' ? 1 : Math.max(...vals) * 1.05;
  const tk = niceTicks(lo, hi, 5); hi = Math.max(hi, tk[tk.length - 1]);
  const stepv = tk.length > 1 ? tk[1] - tk[0] : 1, dec = stepv >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(stepv)));
  const tickfmt = v => v.toFixed(dec);
  const X = k => m.l + (Wd - m.l - m.r) * (k) / Math.max(1, n - 1), Y = v => m.t + (Ht - m.t - m.b) * (1 - (v - lo) / (hi - lo || 1));
  let g = '';
  tk.forEach(v => { const y = Y(v);
    g += `<line x1="${m.l}" x2="${Wd - m.r}" y1="${y}" y2="${y}" stroke="var(--grid)" stroke-width="1"/>` +
         `<text x="${m.l - 6}" y="${y + 4}" text-anchor="end">${tickfmt(v)}</text>`; });
  for (let k = 0; k < n; k++) g += `<text x="${X(k)}" y="${Ht - m.b + 16}" text-anchor="middle">${k + 1}</text>`;
  g += `<text x="${(m.l + Wd - m.r) / 2}" y="${Ht - 4}" text-anchor="middle">lead day</text>`;
  g += `<line x1="${m.l}" x2="${Wd - m.r}" y1="${Ht - m.b}" y2="${Ht - m.b}" stroke="var(--axis)"/>`;
  ser.slice().reverse().forEach(s => { const v = s[st.sfield][st.metric];  // the core drawn last, on top
    g += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.kind === 'own' ? 3 : 2}" ${s.kind === 'ref' ? 'stroke-dasharray="5 4"' : ''} stroke-linejoin="round" points="${v.map((y, k) => X(k) + ',' + Y(y)).join(' ')}"/>`; });
  // direct labels for the core and the references only (the legend names the rest)
  const lab = ser.filter(s => s.kind !== 'model').map(s => { const v = s[st.sfield][st.metric]; return {y: Y(v[v.length - 1]), name: s.name}; });
  lab.sort((a, b) => a.y - b.y); for (let i = 1; i < lab.length; i++) if (lab[i].y - lab[i-1].y < 13) lab[i].y = lab[i-1].y + 13;
  lab.forEach(e => { g += `<text x="${Wd - m.r + 6}" y="${e.y + 4}" style="fill: var(--text-primary)">${e.name}</text>`; });
  g += `<line id="xh" x1="0" x2="0" y1="${m.t}" y2="${Ht - m.b}" stroke="var(--axis)" visibility="hidden"/>`;
  svg.innerHTML = g;
  $('legend').innerHTML = ser.map(s => `<span style="--c: ${s.color}">${s.name}</span>`).join('');
  svg.onmousemove = e => { const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * Wd / r.width;
    const k = Math.max(0, Math.min(n - 1, Math.round((x - m.l) / ((Wd - m.l - m.r) / Math.max(1, n - 1)))));
    const xh = svg.querySelector('#xh'); xh.setAttribute('x1', X(k)); xh.setAttribute('x2', X(k)); xh.setAttribute('visibility', 'visible');
    const tip = $('charttip'); tip.style.display = 'block'; tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 220) + 'px'; tip.style.top = '10px';
    tip.innerHTML = '<b>day ' + (k + 1) + '</b><br>' + ser.map(s => s.name + ': ' + (st.metric === 'acc' ? s[st.sfield].acc[k].toFixed(3) : fmt(s[st.sfield].rmse[k], ''))).join('<br>'); };
  svg.onmouseleave = () => { $('charttip').style.display = 'none'; svg.querySelector('#xh').setAttribute('visibility', 'hidden'); };
  let t = '<table><tr><th>' + st.sfield + ' ' + st.metric.toUpperCase() + '</th>' + Array.from({length: n}, (_, k) => '<th>d' + (k + 1) + '</th>').join('') + '</tr>';
  all.forEach(s => { t += '<tr><td>' + s.name + '</td>' + s[st.sfield][st.metric].map(v => '<td>' + (st.metric === 'acc' ? v.toFixed(3) : fmt(v, '')) + '</td>').join('') + '</tr>'; });
  $('table').innerHTML = t + '</table>';
  $('scorenote').textContent = D.baseline_note ? 'Baselines: WeatherBench2 forecasts, ' + D.baseline_note + '; all scored as daily means against ERA5. Dashed: reference forecasts. Every model is in the table.' : 'Scored as daily means against ERA5.';
}
// configuration builder
D.worlds.forEach(w => $('cw').add(new Option(w.name, w.name)));
if (D.attrs.world) $('cw').value = D.attrs.world;
function yaml() {
  const w = D.worlds.find(x => x.name === $('cw').value) || {};
  const d = $('cd').value.trim(); let dates;
  const mm = d.match(/^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})(?:\/(\d+))?$/);
  if (mm) dates = `dates:\n  start: '${mm[1]}'\n  end: '${mm[2]}'\n  every_days: ${mm[3] || 1}`;
  else dates = 'dates:\n' + d.split(/[ ,]+/).filter(Boolean).map(x => `- '${x}'`).join('\n');
  const mem = $('cm').value ? $('cm').value : 'null';
  $('yaml').textContent = `# N-core run configuration (python -m ncore run run.yaml)\nworld: ${$('cw').value}\ndata: data/era5_5p625_daily\n${dates}\nlead_days: ${$('cl').value}\nmembers: ${mem}\nwarm_start: null\nseed: 0\nthreads: 4\noutput:\n  path: ${$('co').value}\n  keep_members: false\nverify: true\nviewer: ${$('cv').value || 'null'}\n`;
  $('worldabout').textContent = w.about ? w.name + ': ' + w.about + ' (' + w.section + ').' : '';
}
['cw','cd','cl','cm','co','cv'].forEach(id => $(id).addEventListener('input', yaml));
$('copy').onclick = () => { navigator.clipboard && navigator.clipboard.writeText($('yaml').textContent); $('copy').textContent = 'Copied'; setTimeout(() => $('copy').textContent = 'Copy YAML', 1200); };
$('attrs').textContent = Object.entries(D.attrs).map(([k, v]) => k + ': ' + v).join('\n');

let timer = null;
$('play').onclick = () => { if (timer) { clearInterval(timer); timer = null; $('play').textContent = '▶ Play'; return; }
  $('play').textContent = '❚❚ Pause'; timer = setInterval(() => { st.lead = st.lead % D.leads + 1; $('lead').value = st.lead; draw(); }, 900); };
$('field').onchange = e => { st.field = e.target.value; draw(); };
$('date').onchange = e => { st.date = +e.target.value; draw(); };
$('lead').oninput = e => { st.lead = +e.target.value; draw(); };
$('section').onchange = e => { st.section = e.target.value; drawSection(); };
$('sfield').onchange = e => { st.sfield = e.target.value; drawChart(); };
function draw() { $('leadv').textContent = st.lead + ' d'; drawMap(); drawSection(); }
buildRamps(); draw(); drawChart(); yaml();
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { buildRamps(); draw(); drawChart(); });
let rz = null; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(drawChart, 150); });
})();
</script>
</body>
</html>
"""
