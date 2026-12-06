"""
Plots and table for the benchmark of the existing pipeline (step2_scale/old_results/bench_gn/):

  bench_gn_scaling.png      time per phase, total time, memory at phase boundaries, peak memory,
                            iterations and time per iteration vs number of poses
  bench_gn_convergence.png  objective per residual vs optimization time (every GN iteration),
                            one panel per shape; initial vs final objective per residual
  bench_gn_table.md         every instance: sizes, degrees, times, memory, iterations,
                            objective per residual, termination / status

Colour = shape, line style = phase. Usage: python step2_scale/plot_bench.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "step2_scale" / "old_results" / "bench_gn"
KINDS = ["sphere", "torus", "cube"]
COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}
MARKERS = {"sphere": "o", "torus": "s", "cube": "^"}
BAD = "#d03030"
PHASE_STYLE = {"construction": ":", "chordal init": "-", "Gauss-Newton": "--"}


def load() -> list[dict]:
    with (DIR / "bench.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def slope(x, y) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0]) if len(x) >= 2 else float("nan")


def ok_rows(rows, kind):
    return sorted((r for r in rows if r["kind"] == kind and r["status"] == "ok"),
                  key=lambda r: r["n_poses"])


def mark_killed(ax, rows, kind, x_last, y_last):
    for r in rows:
        if r["kind"] == kind and str(r["status"]).startswith(("out of memory", "timeout", "error")):
            ax.annotate(f"✗ {kind} n≈{r['target_n']:,.0f}:\n{r['status']}", (x_last, y_last),
                        textcoords="offset points", xytext=(-6, 8), ha="right", va="bottom",
                        color=BAD, fontsize=8.5, fontweight="bold")


def scaling_figure(rows) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    (a_phase, a_tot, a_peak), (a_memph, a_it, a_tpi) = axes
    done = sum(r["status"] == "ok" for r in rows)
    fig.suptitle("Step 2, approach 1 — existing pipeline: construction → chordal init → GTSAM "
                 "Gauss-Newton (defaults: multifrontal Cholesky, COLAMD)  "
                 f"[{done} instances finished]", fontsize=13)
    for kind in KINDS:
        ok = ok_rows(rows, kind)
        if not ok:
            continue
        c, mk = COLORS[kind], MARKERS[kind]
        n = np.array([r["n_poses"] for r in ok])
        get = lambda key, s=1.0: np.array([r[key] for r in ok]) * s  # noqa: E731
        for phase, key in [("construction", "t_construction_s"), ("chordal init", "t_init_s"),
                           ("Gauss-Newton", "t_opt_s")]:
            a_phase.plot(n, get(key), PHASE_STYLE[phase], color=c, marker=mk, markersize=5,
                         linewidth=1.8)
        tt = get("t_total_s")
        a_tot.plot(n, tt, color=c, marker=mk, linewidth=2, markersize=7,
                   label=f"{kind}   total ∝ n^{slope(n, tt):.2f}")
        mark_killed(a_tot, rows, kind, n[-1], tt[-1])
        pk = get("peak_process_mb", 1 / 1024)
        a_peak.plot(n, pk, color=c, marker=mk, linewidth=2, markersize=7,
                    label=f"{kind}   peak ∝ n^{slope(n, pk):.2f}")
        mark_killed(a_peak, rows, kind, n[-1], pk[-1])
        for phase, key in [("construction", "rss_after_construction_mb"),
                           ("chordal init", "rss_after_initialization_mb"),
                           ("Gauss-Newton", "rss_after_optimization_mb")]:
            a_memph.plot(n, get(key, 1 / 1024), PHASE_STYLE[phase], color=c, marker=mk,
                         markersize=5, linewidth=1.8)
        a_it.plot(n, get("iterations"), color=c, marker=mk, linewidth=2, markersize=7, label=kind)
        tpi = get("t_per_iteration_s")
        a_tpi.plot(n, tpi, color=c, marker=mk, linewidth=2, markersize=7,
                   label=f"{kind}   ∝ n^{slope(n, tpi):.2f}")
    shape_leg = [Line2D([], [], color=COLORS[k], marker=MARKERS[k], linewidth=2, label=k)
                 for k in KINDS]
    phase_leg = [Line2D([], [], color="#555555", linestyle=s, linewidth=1.8, label=p)
                 for p, s in PHASE_STYLE.items()]
    for ax, title in [(a_phase, "time per phase"),
                      (a_memph, "resident memory at the end of each phase")]:
        l1 = ax.legend(handles=shape_leg, frameon=False, fontsize=9, loc="upper left")
        ax.add_artist(l1)
        ax.legend(handles=phase_leg, frameon=False, fontsize=9, loc="lower right")
        ax.set_title(title)
    for ax in (a_phase, a_tot, a_peak, a_memph, a_tpi):
        ax.set_xscale("log"); ax.set_yscale("log")
    a_it.set_xscale("log"); a_it.set_ylim(0, None)
    a_phase.set(xlabel="number of poses n", ylabel="seconds")
    a_tot.set(title="total time (construction + init + optimization)",
              xlabel="number of poses n", ylabel="seconds")
    a_peak.set(title="peak process memory", xlabel="number of poses n", ylabel="GB")
    a_memph.set(xlabel="number of poses n", ylabel="GB")
    a_it.set(title="Gauss-Newton iterations", xlabel="number of poses n", ylabel="iterations")
    a_tpi.set(title="time per Gauss-Newton iteration", xlabel="number of poses n",
              ylabel="seconds")
    for ax in (a_tot, a_peak, a_it, a_tpi):
        ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    out = DIR / "bench_gn_scaling.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def convergence_figure(rows) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(21, 6.6))
    fig.suptitle("Step 2, approach 1 — existing pipeline: objective per residual during "
                 "Gauss-Newton (every iteration; t = 0 is the saved chordal start)", fontsize=13)
    for ax, kind in zip(axes[:3], KINDS):
        ok = ok_rows(rows, kind)
        ramp = plt.cm.Blues(np.linspace(0.35, 1.0, max(len(ok), 1)))
        for col, r in zip(ramp, ok):
            h = json.loads((REPO / r["history_file"]).read_text())["history"]
            t = np.array([p["time_s"] for p in h])
            y = np.array([p["objective"] for p in h]) / r["n_factors"]
            t[0] = max(t[1] * 0.3 if len(t) > 1 else 1e-3, 1e-4)   # put the start on a log axis
            ax.plot(t, y, "-o", color=col, markersize=4, linewidth=1.6,
                    label=f"n = {r['n_poses']:,.0f}  ({r['iterations']:.0f} it)")
        ax.set_xscale("log")
        ax.set(title=f"{kind}", xlabel="optimization time (s, log; first point = start)",
               ylabel="objective per residual")
        ax.legend(frameon=False, fontsize=8)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, alpha=0.3)
    ax = axes[3]
    for kind in KINDS:
        ok = ok_rows(rows, kind)
        if not ok:
            continue
        n = [r["n_poses"] for r in ok]
        c, mk = COLORS[kind], MARKERS[kind]
        ax.plot(n, [r["init_objective_per_residual"] for r in ok], ":", color=c, marker=mk,
                markerfacecolor="none", linewidth=1.5, label=f"{kind}: initial (chordal)")
        ax.plot(n, [r["final_objective_per_residual"] for r in ok], "-", color=c, marker=mk,
                linewidth=2, label=f"{kind}: final")
        ax.plot(n, [r["expected_optimum_per_residual"] for r in ok], "--", color=c, alpha=0.5,
                linewidth=1, label=f"{kind}: expected optimum")
    ax.set_xscale("log")
    ax.set(title="initial vs final objective per residual", xlabel="number of poses n",
           ylabel="objective per residual")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = DIR / "bench_gn_convergence.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def table(rows) -> Path:
    head = ["shape", "target", "n", "m", "degree min/mean/max", "build (s)", "init (s)",
            "GN (s)", "total (s)", "iters", "s / iter", "RSS after build/init/GN (MB)",
            "peak (MB)", "obj/res start → end (expected)", "termination / status"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for kind in KINDS:
        for r in sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["target_n"]):
            if r["status"] != "ok":
                lines.append(f"| {kind} | {r['target_n']:.0f} |" + " |" * (len(head) - 3)
                             + f" {r['status']} |")
                continue
            lines.append(
                f"| {kind} | {r['target_n']:.0f} | {r['n_poses']:.0f} | {r['n_edges']:.0f} | "
                f"{r['deg_min']:.0f} / {r['deg_mean']:.2f} / {r['deg_max']:.0f} | "
                f"{r['t_construction_s']:.2f} | {r['t_init_s']:.2f} | {r['t_opt_s']:.2f} | "
                f"{r['t_total_s']:.2f} | {r['iterations']:.0f} | {r['t_per_iteration_s']:.3f} | "
                f"{r['rss_after_construction_mb']:.0f} / {r['rss_after_initialization_mb']:.0f} / "
                f"{r['rss_after_optimization_mb']:.0f} | {r['peak_process_mb']:.0f} | "
                f"{r['init_objective_per_residual']:.3f} → {r['final_objective_per_residual']:.3f}"
                f" ({r['expected_optimum_per_residual']:.3f}) | {r['termination']} |")
    out = DIR / "bench_gn_table.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> int:
    rows = load()
    for out in (scaling_figure(rows), convergence_figure(rows), table(rows)):
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
