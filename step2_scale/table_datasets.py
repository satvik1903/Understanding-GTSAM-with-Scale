"""
Step 1 — table of the generated Approach 1 datasets (seed 0): target size, actual poses, edges,
loop closures, loop closures per pose, node degree, neighbour spacing and noise.

Writes results/1_datasets/datasets_table.csv / .md / .png.
Usage: python step2_scale/table_datasets.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "shared"))
from paths import DATASETS  # noqa: E402
from synthetic import NOISE, TARGET_SIZES, make_synthetic  # noqa: E402
sys.path.insert(0, str(HERE))
from bench_one import degree_stats  # noqa: E402

KINDS = ["sphere", "torus", "cube"]
COLORS = {"sphere": "#257de0", "torus": "#f47230", "cube": "#00b894"}


def main() -> int:
    DATASETS.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in KINDS:
        for tn in TARGET_SIZES:
            ds, truth = make_synthetic(kind, tn, seed=0)
            p = np.array([truth.atPose3(k).translation() for k in range(ds.n_poses)])
            step = float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            ext = p.max(axis=0) - p.min(axis=0)
            d = degree_stats(ds.n_poses, ds.edges)
            sr, st = NOISE[kind]
            rows.append({"shape": kind, "target_n": tn, "n_poses": ds.n_poses,
                         "n_edges": ds.n_edges, "n_loop_closures": ds.n_loop_closures,
                         "loops_per_pose": ds.n_loop_closures / ds.n_poses,
                         "deg_mean": d["deg_mean"], "deg_max": d["deg_max"],
                         "odometry_step": step, "extent": float(ext.max()),
                         "sigma_rot": sr, "sigma_trans": st})
            print(f"{kind:6s} {tn:6d} n={ds.n_poses} m={ds.n_edges}", flush=True)
    with (DATASETS / "datasets_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    head = ["shape", "target", "poses\nn", "edges\nm", "loop\nclosures", "loops /\npose",
            "degree\nmean / max", "odometry\nstep", "size\n(extent)", "noise\nσ_rot / σ_trans"]
    body = [[r["shape"], f"{r['target_n']:,}", f"{r['n_poses']:,}", f"{r['n_edges']:,}",
             f"{r['n_loop_closures']:,}", f"{r['loops_per_pose']:.2f}",
             f"{r['deg_mean']:.2f} / {r['deg_max']:.0f}", f"{r['odometry_step']:.3g}",
             f"{r['extent']:,.1f}", f"{r['sigma_rot']:.3g} / {r['sigma_trans']:.3g}"] for r in rows]
    md = ["| " + " | ".join(h.replace("\n", " ") for h in head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(b) + " |" for b in body]
    (DATASETS / "datasets_table.md").write_text("\n".join(md) + "\n")
    fig, ax = plt.subplots(figsize=(15, 0.32 * len(body) + 1.3))
    ax.axis("off")
    tab = ax.table(cellText=body, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10.5); tab.scale(1, 1.35)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_facecolor("#f0f0f0"); cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.8)
        elif j == 0:
            cell.set_text_props(color=COLORS[body[i - 1][0]], fontweight="bold")
    ax.set_title("Step 1 — Approach 1 datasets (seed 0): more poses, same spacing, constraints "
                 "per pose and noise", fontsize=13)
    fig.savefig(DATASETS / "datasets_table.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", DATASETS / "datasets_table.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
