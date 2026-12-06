"""
Plot the chordal-initialization stage of Step 2, approach 1 (results/step2_scale/init/init.csv):

  results/step2_scale/init/approach1_init.png
      runtime, memory and objective per residual of gtsam.InitializePose3 vs number of poses,
      plus the accuracy of the start; killed runs (out of memory / timeout) are marked.
  results/step2_scale/init/approach1_init_table.md

Usage: python step2_scale/plot_init.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "results" / "step2_scale" / "init"
COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}
MARKERS = {"sphere": "o", "torus": "s", "cube": "^"}
BAD = "#d03030"


def load() -> list[dict]:
    with (DIR / "init.csv").open() as f:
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


def table_png(rows) -> Path:
    """Presentation table (one image to paste in slides) + the same as CSV."""
    head = ["shape", "poses\nn", "edges\nm", "init time\n(s)", "peak memory\n(GB)",
            "init memory\n(GB)", "objective /\nresidual", "expected\noptimum",
            "rotation\nerror (°)"]
    body, status_rows = [], []
    for kind in ["sphere", "torus", "cube"]:
        for r in sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["target_n"]):
            if r["status"] == "ok":
                body.append([kind, f"{r['n_poses']:,.0f}", f"{r['n_edges']:,.0f}",
                             f"{r['t_init_s']:.2f}", f"{r['mem_peak_mb'] / 1024:.2f}",
                             f"{r['mem_init_extra_mb'] / 1024:.2f}",
                             f"{r['init_cost_per_residual']:.2f}",
                             f"{3 * (r['n_edges'] - r['n_poses'] + 1) / r['n_factors']:.2f}",
                             f"{r['init_rot_err_deg']:.1f}"])
            else:
                status_rows.append(len(body))
                body.append([kind, f"≈{r['target_n']:,.0f}", "", str(r["status"]), "", "", "",
                             "", ""])
    with (DIR / "approach1_init_table.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow([h.replace("\n", " ") for h in head]); w.writerows(body)
    fig, ax = plt.subplots(figsize=(13, 0.33 * len(body) + 0.9))
    ax.axis("off")
    tab = ax.table(cellText=body, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(11); tab.scale(1, 1.35)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_facecolor("#f0f0f0"); cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.9)
        elif body[i - 1][0] in COLORS and j == 0:
            cell.set_text_props(color=COLORS[body[i - 1][0]], fontweight="bold")
        if i > 0 and (i - 1) in status_rows and j == 3:
            cell.set_text_props(color=BAD, fontweight="bold")
    ax.set_title("Chordal initialization (gtsam.InitializePose3) — every instance in its own "
                 "process", fontsize=13, pad=12)
    out = DIR / "approach1_init_table.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    rows = load()
    kinds = [k for k in ["sphere", "torus", "cube"] if any(r["kind"] == k for r in rows)]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    (a_t, a_mem, a_obj), (a_extra, a_rot, a_pos) = axes
    done = sum(r["status"] == "ok" for r in rows)
    fig.suptitle("Step 2, approach 1 — chordal initialization (gtsam.InitializePose3) on its own, "
                 f"every instance in its own process  ({done} runs finished)", fontsize=13)
    for kind in kinds:
        ok = sorted((r for r in rows if r["kind"] == kind and r["status"] == "ok"),
                    key=lambda r: r["n_poses"])
        if not ok:
            continue
        n = np.array([r["n_poses"] for r in ok])
        c, mk = COLORS[kind], MARKERS[kind]
        kw = dict(color=c, marker=mk, linewidth=2, markersize=7)
        t = np.array([r["t_init_s"] for r in ok])
        a_t.plot(n, t, label=f"{kind}   time ∝ n^{slope(n, t):.2f}", **kw)
        mem = np.array([r["mem_peak_mb"] for r in ok]) / 1024
        a_mem.plot(n, mem, label=f"{kind}   memory ∝ n^{slope(n, mem):.2f}", **kw)
        extra = np.array([r["mem_init_extra_mb"] for r in ok]) / 1024
        a_extra.plot(n, extra, label=f"{kind}", **kw)
        a_obj.plot(n, [r["init_cost_per_residual"] for r in ok], label=f"{kind}: chordal start",
                   **kw)
        a_obj.plot(n, [r["truth_cost_per_residual"] for r in ok], linestyle=":", color=c,
                   marker=mk, markersize=5, markerfacecolor="none", linewidth=1.5,
                   label=f"{kind}: ground truth")
        expected = [3 * (r["n_edges"] - r["n_poses"] + 1) / r["n_factors"] for r in ok]
        a_obj.plot(n, expected, linestyle="--", color=c, linewidth=1, alpha=0.7,
                   label=f"{kind}: expected optimum 3(m−n+1)/(m+1)")
        a_rot.plot(n, [r["init_rot_err_deg"] for r in ok], label=kind, **kw)
        a_pos.plot(n, [r["init_pos_rmse"] for r in ok], label=kind, **kw)
        for r in rows:                                 # killed runs: mark at the last size
            if r["kind"] == kind and str(r["status"]).startswith(("out of memory", "timeout")):
                for ax, ys in [(a_t, t), (a_mem, mem)]:
                    ax.annotate(f"✗ {kind} n≈{r['target_n']:,.0f}: {r['status']}",
                                (n[-1], ys[-1]), textcoords="offset points", xytext=(-6, 10),
                                ha="right", color=BAD, fontsize=9, fontweight="bold")
    for ax in (a_t, a_mem, a_extra, a_pos):
        ax.set_xscale("log"); ax.set_yscale("log")
    for ax in (a_obj, a_rot):
        ax.set_xscale("log")
    a_t.set(title="initialization runtime", xlabel="number of poses n", ylabel="seconds")
    a_mem.set(title="peak memory (graph + initialization)", xlabel="number of poses n",
              ylabel="GB")
    a_extra.set(title="extra memory used by the initialization", xlabel="number of poses n",
                ylabel="GB")
    a_obj.set(title="objective per residual = GTSAM error / (m + 1)",
              xlabel="number of poses n", ylabel="error per factor")
    a_obj.set_ylim(0, None)
    a_rot.set(title="start accuracy: mean rotation error vs ground truth",
              xlabel="number of poses n", ylabel="degrees")
    a_rot.set_ylim(0, None)
    a_pos.set(title="start accuracy: position RMSE vs ground truth", xlabel="number of poses n",
              ylabel="position RMSE (log)")
    for ax in axes.flat:
        if ax is a_obj:
            from matplotlib.lines import Line2D
            l1 = ax.legend(handles=[Line2D([], [], color=COLORS[k], marker=MARKERS[k],
                                           linewidth=2, label=k) for k in kinds],
                           frameon=False, fontsize=9, loc="lower left")
            ax.add_artist(l1)
            ax.legend(handles=[Line2D([], [], color="#555555", linewidth=2, label="chordal start"),
                               Line2D([], [], color="#555555", linestyle=":", linewidth=1.5,
                                      label="ground truth"),
                               Line2D([], [], color="#555555", linestyle="--", linewidth=1,
                                      label="expected optimum 3(m−n+1)/(m+1)")],
                      frameon=False, fontsize=9, loc="lower right")
        else:
            ax.legend(frameon=False, fontsize=8.5)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    out = DIR / "approach1_init.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)

    lines = ["| shape | target | n | m | status | init (s) | peak mem (MB) | init extra (MB) | "
             "objective / residual | truth / residual | rot. err (°) | pos. RMSE |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] == "ok":
            lines.append(f"| {r['kind']} | {r['target_n']:.0f} | {r['n_poses']:.0f} | "
                         f"{r['n_edges']:.0f} | ok | {r['t_init_s']:.2f} | "
                         f"{r['mem_peak_mb']:.0f} | {r['mem_init_extra_mb']:.0f} | "
                         f"{r['init_cost_per_residual']:.3f} | "
                         f"{r['truth_cost_per_residual']:.3f} | {r['init_rot_err_deg']:.2f} | "
                         f"{r['init_pos_rmse']:.3g} |")
        else:
            lines.append(f"| {r['kind']} | {r['target_n']:.0f} | | | {r['status']} | | | | | | | |")
    (DIR / "approach1_init_table.md").write_text("\n".join(lines) + "\n")
    table_png(rows)
    print("wrote", out, "and approach1_init_table.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
