"""
Tables and plots for Step 2 (run step2_scale/run_scaling.py first).

  results/step2_scale/approach1_plots.png  : grow the graph (real-size map, travelled 1, 2, 3 ... times)
  results/step2_scale/approach1_table.png  + approach1_table.md
  results/step2_scale/approach2_plots.png  : remove loop closures from the same dataset
  results/step2_scale/approach2_table.png  + approach2_table.md
  results/step2_scale/approach{1,2}_chordal.png : the chordal starting guess on its own
                       (time, share of time, cost vs optimum, memory, start accuracy)

Usage: python step2_scale/plot_scaling.py [--approach 1|2|both]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "step2_scale" / "old_results"
PAPER_NAMES = {"sphere": "sphere-a", "torus": "torus", "grid": "cube"}
COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}   # approach 1
COLORS2 = {"sphere": "#257de0", "torus": "#f47230", "grid": "#00b894"}  # approach 2 (same order)
MARKERS = {"sphere": "o", "torus": "s", "cube": "^", "grid": "^"}
ORDER = ["sphere", "torus", "cube", "grid"]


def ordered(names):
    """Unique names in the fixed order sphere, torus, cube (whatever order the CSV has)."""
    names = set(names)
    return [k for k in ORDER if k in names] + sorted(names - set(ORDER))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BAD = "#c62828"
FAIL_COST_RATIO = 1.5  # failed run: final cost > 1.5 x the expected optimum 3 (m - n + 1)


def failed(r: dict) -> bool:
    """Local minimum / divergence: GTSAM error far above its expected value at the optimum."""
    return r["final_cost"] > FAIL_COST_RATIO * 3 * (r["n_edges"] - r["n_poses"] + 1)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def load(path: Path) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def fit_slope(x, y) -> float:
    """Exponent b of y ~ a x^b (least squares in log-log)."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def save_table(header, body, path_png, path_md, title, red_cells=()):
    path_md.write_text("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
                       + "".join("| " + " | ".join(r) + " |\n" for r in body))
    fig, ax = plt.subplots(figsize=(1.45 * len(header) + 1, 0.36 * len(body) + 1.0))
    ax.set_axis_off()
    tbl = ax.table(cellText=body, colLabels=header, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.45)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.7)
        elif (r - 1, c) in red_cells:
            cell.get_text().set_color(BAD)
            cell.get_text().set_fontweight("bold")
    ax.set_title(title, fontsize=11, pad=4)
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Approach 1: grow the graph
# ----------------------------------------------------------------------------
def approach1() -> None:
    rows = load(RES / "approach1.csv")
    kinds = ordered(r["kind"] for r in rows)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle("Step 2, approach 1 — real-size map travelled 1, 2, 3 … times: GTSAM chordal initialization "
                 "+ Gauss-Newton  (✗ = failed: far from ground truth)", fontsize=13)
    (a_t, a_split, a_mem), (a_it, a_err, a_m) = axes

    for kind in kinds:
        rs = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["n_poses"])
        n = np.array([r["n_poses"] for r in rs])
        m = np.array([r["n_edges"] for r in rs])
        tt = np.array([r["t_total_s"] for r in rs])
        ti = np.array([r["t_init_s"] for r in rs])
        to = np.array([r["t_opt_s"] for r in rs])
        mem = np.array([r["mem_peak_mb"] for r in rs]) / 1024
        it = np.array([r["iterations"] for r in rs])
        err = np.array([r["pos_rmse"] for r in rs])
        fail = np.array([failed(r) for r in rs])
        c, mk = COLORS[kind], MARKERS[kind]
        kw = dict(color=c, marker=mk, linewidth=2, markersize=7)

        b = fit_slope(n, tt)
        a_t.plot(n, tt, label=f"{kind}   time ∝ n^{b:.2f}", **kw)
        a_split.plot(n, ti, "-", label=f"{kind}: chordal init", **kw)
        a_split.plot(n, to, "--", label=f"{kind}: Gauss-Newton", **kw)
        bm = fit_slope(n, mem)
        a_mem.plot(n, mem, label=f"{kind}   memory ∝ n^{bm:.2f}", **kw)
        a_it.plot(n, it, label=kind, **kw)
        a_err.plot(n, err, label=kind, **kw)
        bmm = fit_slope(m, tt)
        a_m.plot(m, tt, label=f"{kind}   time ∝ m^{bmm:.2f}", **kw)
        for ax, ys in [(a_t, tt), (a_mem, mem), (a_it, it), (a_err, err)]:
            for xi, yi, f in zip(n, ys, fail):
                if f:
                    ax.plot(xi, yi, "o", markersize=15, markerfacecolor="none",
                            markeredgecolor=BAD, markeredgewidth=2, zorder=5)
                    ax.annotate(f"✗ {kind} failed", (xi, yi), textcoords="offset points",
                                xytext=(-6, -12), ha="right", va="top", color=BAD,
                                fontweight="bold", fontsize=9)

    for ax in (a_t, a_split, a_mem, a_m):
        ax.set_xscale("log")
        ax.set_yscale("log")
    a_it.set_xscale("log")
    a_err.set_xscale("log")
    a_err.set_yscale("log")
    a_t.set(title="total time (init + optimize)", xlabel="number of poses n", ylabel="seconds")
    a_split.set(title="where the time goes", xlabel="number of poses n", ylabel="seconds")
    a_mem.set(title="peak memory", xlabel="number of poses n", ylabel="GB")
    a_it.set(title="Gauss-Newton iterations", xlabel="number of poses n", ylabel="iterations")
    a_it.set_ylim(0, None)
    a_err.set(title="accuracy: position error vs ground truth", xlabel="number of poses n",
              ylabel="position RMSE (log)")
    a_m.set(title="total time vs number of edges", xlabel="number of edges m", ylabel="seconds")
    for ax in axes.flat:
        ax.legend(frameon=False, fontsize=9)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout()
    fig.savefig(RES / "approach1_plots.png", dpi=130)
    plt.close(fig)

    header = ["graph", "passes", "poses n", "edges m", "loops", "init (s)", "optimize (s)", "total (s)",
              "iterations", "peak mem (GB)", "pos. error", "rot. error (°)"]
    body, red = [], []
    for kind in kinds:
        for r in sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["n_poses"]):
            bad = failed(r)
            body.append([kind, f"{r.get('passes', 1):.0f}", f"{r['n_poses']:.0f}", f"{r['n_edges']:.0f}",
                         f"{r['n_loop_closures']:.0f}", f"{r['t_init_s']:.2f}",
                         f"{r['t_opt_s']:.2f}", f"{r['t_total_s']:.2f}",
                         f"{r['iterations']:.0f}", f"{r['mem_peak_mb'] / 1024:.2f}",
                         f"{r['pos_rmse']:.3g}" + (" ✗" if bad else ""),
                         f"{r['rot_err_deg']:.3g}"])
            if bad:
                red += [(len(body) - 1, 10), (len(body) - 1, 11)]
    save_table(header, body, RES / "approach1_table.png", RES / "approach1_table.md",
               "Step 2, approach 1 — GTSAM chordal init + Gauss-Newton, real-size map travelled "
               "1, 2, 3 … times (errors vs ground truth; ✗ = failed: cost > 1.5× expected optimum)", red)
    print("wrote", RES / "approach1_plots.png", "and approach1_table.png/.md")


# ----------------------------------------------------------------------------
# Approach 2: remove loop closures
# ----------------------------------------------------------------------------
def approach2() -> None:
    rows = load(RES / "approach2.csv")
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle("Step 2, approach 2 — same dataset, loop closures removed: GTSAM chordal "
                 "initialization + Gauss-Newton  (mean of 3 random seeds, bars = min–max)",
                 fontsize=13)
    panels = [("t_total_s", "total time (init + optimize)", "seconds", True),
              ("mem_peak_mb", "peak memory", "GB", True),
              ("iterations", "Gauss-Newton iterations", "iterations", False),
              ("t_init_s", "chordal initialization time", "seconds", True),
              ("t_opt_s", "Gauss-Newton time", "seconds", True),
              ("pos_rmse", "accuracy: position error vs full-graph solution", "position RMSE",
               False)]
    agg = {}
    for ds in datasets:
        for drop in sorted({r["drop_frac"] for r in rows if r["dataset"] == ds}):
            sel = [r for r in rows if r["dataset"] == ds and r["drop_frac"] == drop]
            agg[(ds, drop)] = sel
    for ax, (key, title, ylabel, logy) in zip(axes.flat, panels):
        for ds in datasets:
            drops = sorted({d for (d_, d) in agg if d_ == ds})
            scale = 1 / 1024 if key == "mem_peak_mb" else 1
            vals = [np.array([r[key] for r in agg[(ds, d)]]) * scale for d in drops]
            mean = np.array([v.mean() for v in vals])
            lo = mean - np.array([v.min() for v in vals])
            hi = np.array([v.max() for v in vals]) - mean
            ax.errorbar(np.array(drops) * 100, mean, yerr=[lo, hi], color=COLORS2[ds],
                        marker=MARKERS.get(ds, "o"), linewidth=2, markersize=7, capsize=4,
                        label=PAPER_NAMES.get(ds, ds))
        if logy:
            ax.set_yscale("log")
        if key == "iterations":
            ax.set_ylim(0, None)
        ax.set(title=title, xlabel="% of loop closures removed", ylabel=ylabel)
        ax.set_xticks([0, 15, 25, 50, 75])
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "approach2_plots.png", dpi=130)
    plt.close(fig)

    header = ["dataset", "% loops removed", "edges m", "loops", "init (s)", "optimize (s)",
              "total (s)", "iterations", "peak mem (GB)", "pos. error", "rot. error (°)"]
    body = []
    for ds in datasets:
        for drop in sorted({d for (d_, d) in agg if d_ == ds}):
            sel = agg[(ds, drop)]
            mean = lambda k: float(np.mean([r[k] for r in sel]))  # noqa: E731
            body.append([PAPER_NAMES.get(ds, ds), f"{100 * drop:.0f}", f"{mean('n_edges'):.0f}",
                         f"{mean('n_loop_closures'):.0f}", f"{mean('t_init_s'):.2f}",
                         f"{mean('t_opt_s'):.2f}", f"{mean('t_total_s'):.2f}",
                         f"{mean('iterations'):.1f}", f"{mean('mem_peak_mb') / 1024:.2f}",
                         f"{mean('pos_rmse'):.3g}", f"{mean('rot_err_deg'):.3g}"])
    save_table(header, body, RES / "approach2_table.png", RES / "approach2_table.md",
               "Step 2, approach 2 — GTSAM chordal init + Gauss-Newton with loop closures "
               "removed (mean of 3 seeds; errors vs full-graph solution)")
    print("wrote", RES / "approach2_plots.png", "and approach2_table.png/.md")


# ----------------------------------------------------------------------------
# Chordal initialization on its own (both approaches)
# ----------------------------------------------------------------------------
def chordal_figure(approach: str) -> None:
    """Time, quality, accuracy and memory of GTSAM's chordal starting guess (before GN)."""
    if approach == "1":
        rows = load(RES / "approach1.csv")
        groups = ordered(r["kind"] for r in rows)
        gkey, xkey, xlabel, colors = "kind", "n_poses", "number of poses n", COLORS
        title = ("Step 2, approach 1 — the chordal starting guess (gtsam.InitializePose3) as the "
                 "map is travelled 1, 2, 3 … times")
        out = RES / "approach1_chordal.png"
    else:
        rows = load(RES / "approach2.csv")
        groups = list(dict.fromkeys(r["dataset"] for r in rows))
        gkey, xkey, xlabel, colors = "dataset", "drop_frac", "% of loop closures removed", COLORS2
        title = ("Step 2, approach 2 — the chordal starting guess (gtsam.InitializePose3) as loop "
                 "closures are removed (mean of 3 seeds)")
        out = RES / "approach2_chordal.png"
    has_err = "init_pos_rmse" in rows[0]

    def series(g, key, f=lambda r: 1.0):
        xs = sorted({r[xkey] for r in rows if r[gkey] == g})
        ys = [float(np.mean([r[key] * f(r) if not callable(key) else key(r)
                             for r in rows if r[gkey] == g and r[xkey] == x])) for x in xs]
        xs = np.array(xs) * (100 if approach == "2" else 1)
        return xs, np.array(ys)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle(title, fontsize=13)
    (a_t, a_share, a_cost), (a_mem, a_pos, a_rot) = axes
    for g in groups:
        c, mk = colors[g], MARKERS.get(g, "o")
        kw = dict(color=c, marker=mk, linewidth=2, markersize=7)
        name = PAPER_NAMES.get(g, g) if approach == "2" else g
        x, ti = series(g, "t_init_s")
        _, to = series(g, "t_opt_s")
        a_t.plot(x, ti, "-", label=f"{name}: chordal init", **kw)
        a_t.plot(x, to, ":", label=f"{name}: Gauss-Newton (for comparison)", **kw)
        a_share.plot(x, 100 * ti / (ti + to), label=name, **kw)
        _, ratio = series(g, lambda r: r["init_cost"] / r["final_cost"])
        a_cost.plot(x, ratio, label=name, **kw)
        _, m_init = series(g, lambda r: (r["mem_graph_mb"] + r["mem_init_extra_mb"]) / 1024)
        _, m_all = series(g, lambda r: r["mem_peak_mb"] / 1024)
        a_mem.plot(x, m_init, "-", label=f"{name}: after chordal init", **kw)
        a_mem.plot(x, m_all, ":", label=f"{name}: after Gauss-Newton", **kw)
        if has_err:
            _, ep = series(g, "init_pos_rmse")
            _, epf = series(g, "pos_rmse")
            _, er = series(g, "init_rot_err_deg")
            _, erf = series(g, "rot_err_deg")
            a_pos.plot(x, ep, "-", label=f"{name}: chordal start", **kw)
            a_pos.plot(x, epf, ":", label=f"{name}: after Gauss-Newton", **kw)
            a_rot.plot(x, er, "-", label=f"{name}: chordal start", **kw)
            a_rot.plot(x, erf, ":", label=f"{name}: after Gauss-Newton", **kw)
    ref = "ground truth" if approach == "1" else "full-graph solution"
    a_t.set(title="chordal initialization time", xlabel=xlabel, ylabel="seconds")
    a_share.set(title="share of total time spent on chordal init", xlabel=xlabel, ylabel="%")
    a_share.set_ylim(0, 100)
    a_cost.set(title="quality of the start: chordal cost ÷ final optimized cost",
               xlabel=xlabel, ylabel="× above the optimum (log)")
    a_mem.set(title="peak memory", xlabel=xlabel, ylabel="GB")
    a_pos.set(title=f"accuracy of the start: position error vs {ref}", xlabel=xlabel,
              ylabel="position RMSE")
    a_rot.set(title=f"accuracy of the start: rotation error vs {ref}", xlabel=xlabel,
              ylabel="mean rotation error (°)")
    for ax in (a_t, a_cost, a_mem):
        ax.set_yscale("log")
    if approach == "1":
        for ax in axes.flat:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a_pos.set_yscale("log")
        a_rot.set_yscale("log")
    else:
        for ax in axes.flat:
            ax.set_xticks([0, 15, 25, 50, 75])
    if not has_err:
        for ax in (a_pos, a_rot):
            ax.text(0.5, 0.5, "rerun in progress —\nstart accuracy not measured yet",
                    transform=ax.transAxes, ha="center", va="center", color=TEXT2)
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", choices=["1", "2", "both"], default="both")
    args = ap.parse_args()
    if args.approach in ("1", "both"):
        approach1()
        chordal_figure("1")
    if args.approach in ("2", "both"):
        approach2()
        chordal_figure("2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
