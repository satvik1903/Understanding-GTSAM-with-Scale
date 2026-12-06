"""
Interactive viewer for Step 1: writes step1_reproduce/results/viewer.html.

Two rotatable 3D panels side by side (pick dataset + run in each, e.g.
"odometry -> LM" vs "chordal -> GN"), the stats of each run, and cost-vs-iteration
curves for the selected dataset. Open the HTML file in a browser (needs internet
for plotly.js from the CDN).

Usage: python step1_reproduce/make_viewer.py [--results step1_reproduce/results]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PAPER_NAMES = {"sphere": "sphere-a", "torus": "torus", "grid": "cube"}
INIT_LABELS = {"odometry": "odometry", "chordal": "GTSAM + chordal"}


def run_label(key: str) -> str:
    parts = key.split("/")
    if parts[0] == "init":
        return f"{INIT_LABELS.get(parts[1], parts[1])} — starting guess"
    return f"{INIT_LABELS.get(parts[1], parts[1])} → {parts[2]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "step1_reproduce" / "results")
    args = ap.parse_args()
    res = args.results

    rows = []
    if (res / "baseline.csv").exists():
        with (res / "baseline.csv").open() as f:
            rows = list(csv.DictReader(f))
    hist = json.loads((res / "histories.json").read_text()) if (res / "histories.json").exists() else {}

    data = {}
    for npz in sorted(res.glob("traj_*.npz")):
        name = npz.stem.removeprefix("traj_")
        d = np.load(npz)
        runs = {}
        for key in sorted(d.files, key=lambda k: (k.split("/")[0] != "init", k)):
            p = np.round(d[key], 3)
            info = {}
            parts = key.split("/")
            if parts[0] == "final":
                r = next((r for r in rows if r["dataset"] == name and r["init"] == parts[1]
                          and r["optimizer"] == parts[2]), None)
                if r:
                    info = {"iterations": r["iterations"],
                            "initial cost": f"{float(r['initial_error']):.4g}",
                            "final cost": f"{float(r['final_error']):.4g}",
                            "time (init + solve)": f"{float(r['t_init_s']) + float(r['t_opt_s']):.2f} s",
                            "position RMSE to best": f"{float(r['pos_rmse_to_best']):.3g}",
                            "status": r["status"],
                            "verdict": "correct" if r["correct"] == "True" else "wrong / stuck"}
            else:
                r = next((r for r in rows if r["dataset"] == name and r["init"] == parts[1]), None)
                if r:
                    info = {"cost": f"{float(r['initial_error']):.4g}",
                            "time to compute": f"{float(r['t_init_s']):.2f} s"}
            runs[key] = {"label": run_label(key), "x": p[:, 0].tolist(), "y": p[:, 1].tolist(),
                         "z": p[:, 2].tolist(), "info": info}
        hists = {k.split("/", 1)[1]: v for k, v in hist.items() if k.startswith(name + "/") and v}
        data[name] = {"title": PAPER_NAMES.get(name, name), "runs": runs, "hist": hists}

    if not data:
        raise SystemExit(f"no traj_*.npz in {res}; run step1_reproduce/run_baseline.py first")

    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = res / "viewer.html"
    out.write_text(html)
    print("wrote", out)
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Step 1 — odometry vs chordal initialization in GTSAM</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root { --text:#191919; --text2:#666; --surface:#fff; --line:#e6e6e6; }
  body { font-family: -apple-system, system-ui, sans-serif; margin: 24px; color: var(--text); background: var(--surface); }
  h1 { font-size: 20px; margin: 0 0 4px; } p.sub { color: var(--text2); margin: 0 0 16px; font-size: 13px; }
  .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .panel { border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
  .controls { display: flex; gap: 8px; margin-bottom: 8px; }
  select { font-size: 13px; padding: 4px 6px; }
  .plot3d { height: 480px; }
  table.info { font-size: 12px; border-collapse: collapse; margin-top: 6px; }
  table.info td { padding: 2px 10px 2px 0; } table.info td:first-child { color: var(--text2); }
  .bad { color: #c62828; font-weight: 600; } .good { color: #2e7d32; font-weight: 600; }
  #conv { height: 360px; margin-top: 16px; border: 1px solid var(--line); border-radius: 8px; }
</style></head><body>
<h1>Step 1 — Does the starting guess decide whether GTSAM finds the right shape?</h1>
<p class="sub">Datasets: sphere-a, torus and cube (Carlone et al., ICRA 2015). Color shows the pose index (light = start of the trajectory, dark = end). Drag to rotate, scroll to zoom.</p>
<div class="panels">
  <div class="panel"><div class="controls"><select id="ds0"></select><select id="run0"></select></div>
    <div id="p0" class="plot3d"></div><table class="info" id="info0"></table></div>
  <div class="panel"><div class="controls"><select id="ds1"></select><select id="run1"></select></div>
    <div id="p1" class="plot3d"></div><table class="info" id="info1"></table></div>
</div>
<div id="conv"></div>
<script>
const DATA = __DATA__;
const OPT_COLORS = {GN:"#257de0", LM:"#f47230", DL:"#00b894"};
const DASH = {odometry:"dash", chordal:"solid"};
const INIT_LABELS = {odometry:"odometry", chordal:"GTSAM + chordal"};

function fillDatasets(sel) {
  for (const [k, v] of Object.entries(DATA)) sel.add(new Option(v.title, k));
}
function fillRuns(sel, ds, preferred) {
  sel.innerHTML = "";
  for (const [k, v] of Object.entries(DATA[ds].runs)) sel.add(new Option(v.label, k));
  if (preferred && DATA[ds].runs[preferred]) sel.value = preferred;
}
function draw(i) {
  const ds = document.getElementById("ds" + i).value;
  const key = document.getElementById("run" + i).value;
  const r = DATA[ds].runs[key];
  const n = r.x.length;
  Plotly.react("p" + i, [{
    type: "scatter3d", mode: "lines", x: r.x, y: r.y, z: r.z,
    line: {width: 2, color: [...Array(n).keys()], colorscale: [[0, "#b7d4f5"], [1, "#0b3d80"]]},
    hovertemplate: "pose %{customdata}<br>x %{x}<br>y %{y}<br>z %{z}<extra></extra>",
    customdata: [...Array(n).keys()],
  }], {
    margin: {l: 0, r: 0, t: 30, b: 0}, title: {text: DATA[ds].title + ": " + r.label, font: {size: 14}},
    scene: {aspectmode: "data", xaxis: {showticklabels: false, title: ""},
            yaxis: {showticklabels: false, title: ""}, zaxis: {showticklabels: false, title: ""}},
  }, {responsive: true});
  const tbl = document.getElementById("info" + i);
  tbl.innerHTML = Object.entries(r.info).map(([k, v]) => {
    const cls = k === "verdict" ? (v === "correct" ? "good" : "bad") : "";
    return `<tr><td>${k}</td><td class="${cls}">${v}</td></tr>`;
  }).join("") || "<tr><td>(stats appear once the run has finished)</td></tr>";
  if (i === 0) drawConv(ds);
}
function drawConv(ds) {
  const traces = Object.entries(DATA[ds].hist).map(([k, h]) => {
    const [init, opt] = k.split("/");
    return {x: [...h.keys()], y: h, mode: "lines+markers", name: `${INIT_LABELS[init] || init} + ${opt}`,
            line: {color: OPT_COLORS[opt], dash: DASH[init], width: 2}, marker: {size: 6},
            hovertemplate: "%{fullData.name}<br>iteration %{x}<br>cost %{y:.4g}<extra></extra>"};
  });
  Plotly.react("conv", traces, {
    title: {text: DATA[ds].title + ": cost vs iteration (log scale)", font: {size: 14}},
    xaxis: {title: "iteration", gridcolor: "#e6e6e6"},
    yaxis: {title: "cost (graph.error)", type: "log", gridcolor: "#e6e6e6"},
    margin: {t: 40}, legend: {font: {size: 11}},
  }, {responsive: true});
}
for (const i of [0, 1]) {
  const ds = document.getElementById("ds" + i), run = document.getElementById("run" + i);
  fillDatasets(ds);
  const pref = i === 0 ? "final/odometry/LM" : "final/chordal/GN";
  fillRuns(run, ds.value, pref);
  ds.onchange = () => { fillRuns(run, ds.value, run.value); draw(i); };
  run.onchange = () => draw(i);
  draw(i);
}
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
