"""
Step 4: look at a dataset's starting guess before optimizing anything.

Loads a dataset through the shared preprocessor, then:
  1. prints the total cost of the starting guess, split into odometry vs loop closures
  2. plots the starting guess in 3D (path + loop closures), from three viewpoints
  3. plots a histogram of how far apart loop-closure endpoints are in the guess

Usage (from the repo root):
    python convergence/src/plot_initial.py            # sphere (default)
    python convergence/src/plot_initial.py torus
    python convergence/src/plot_initial.py sphere --interactive   # + rotatable .html
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to files, no window needed
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
from preprocess import load_dataset       # noqa: E402  (the team loader)

RESULTS = REPO / "results" / "step0_explore"


def positions(values, n):
    """(n, 3) array with the x, y, z translation of poses 0..n-1."""
    return np.array([values.atPose3(k).translation() for k in range(n)])


def cost_breakdown(ds):
    """Total cost of the starting guess, split by edge type.

    GTSAM's factor.error(values) is that factor's 0.5 * e^T * Omega * e.
    The last factor in ds.graph is the prior on pose 0 (added by the preprocessor).
    """
    odo, loop, odo_err, loop_err = 0.0, 0.0, [], []
    for idx, (i, j) in enumerate(ds.edges):           # edges are in graph order
        err = ds.graph.at(idx).error(ds.initial)
        if abs(j - i) == 1:
            odo += err
            odo_err.append(err)
        else:
            loop += err
            loop_err.append(err)
    prior = ds.graph.at(ds.graph.size() - 1).error(ds.initial)
    return odo, loop, prior, np.array(odo_err), np.array(loop_err)


def plot_3d(ds, P, path, label="odometry starting guess"):
    """Three views of the starting guess: path in blue, loop closures in red."""
    loops = [(i, j) for i, j in ds.edges if abs(j - i) != 1]
    segs = np.array([[P[i], P[j]] for i, j in loops])

    views = [("oblique", 25, -60), ("top (x-y)", 90, -90), ("side (x-z)", 0, -90)]
    fig = plt.figure(figsize=(18, 6))
    for col, (title, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 3, col, projection="3d")
        ax.add_collection3d(Line3DCollection(segs, colors="tab:red",
                                             linewidths=0.3, alpha=0.15))
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color="tab:blue", lw=0.6,
                label="odometry path")
        ax.scatter(*P[0], color="black", s=30, label="pose 0 (prior)")
        ax.set_title(title)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
        ax.view_init(elev=elev, azim=azim)
        lo, hi = P.min(axis=0), P.max(axis=0)          # equal axis scale,
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2  # so shapes aren't squashed
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half, mid[2] + half)
        if elev == 90:                    # top view: z points at you, hide it
            ax.set_zticks([]); ax.set_zlabel("")
        elif elev == 0:                   # side view: y points at you, hide it
            ax.set_yticks([]); ax.set_ylabel("")
    fig.axes[0].plot([], [], color="tab:red", label=f"loop closures ({len(loops)})")
    fig.axes[0].legend(loc="upper left")
    fig.suptitle(f"{ds.name}: {label} ({ds.n_poses} poses)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_3d_interactive(ds, P, path, label="odometry starting guess"):
    """Same picture as plot_3d, as a web page you can rotate, zoom and hover."""
    import plotly.graph_objects as go     # only needed for --interactive

    # Loop closures: one trace, segments separated by None (= "lift the pen").
    xs, ys, zs = [], [], []
    for i, j in ds.edges:
        if abs(j - i) != 1:
            for axis, out in zip(range(3), (xs, ys, zs)):
                out.extend([P[i, axis], P[j, axis], None])
    n_loops = len(xs) // 3

    fig = go.Figure([
        go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=f"loop closures ({n_loops})",
                     line=dict(color="rgba(214,39,40,0.25)", width=1), hoverinfo="skip"),
        go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines+markers",
                     name="odometry path", line=dict(color="royalblue", width=3),
                     marker=dict(size=1.5, color="royalblue"),
                     text=[f"pose {k}" for k in range(len(P))],
                     hovertemplate="%{text}<br>x=%{x:.1f} y=%{y:.1f} z=%{z:.1f}<extra></extra>"),
        go.Scatter3d(x=[P[0, 0]], y=[P[0, 1]], z=[P[0, 2]], mode="markers",
                     name="pose 0 (prior)", marker=dict(size=6, color="black")),
    ])
    fig.update_layout(
        title=f"{ds.name}: {label} ({ds.n_poses} poses) "
              "— drag to rotate, scroll to zoom, click legend to hide",
        scene=dict(aspectmode="data",       # equal scale on x, y, z
                   xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]"),
        margin=dict(l=0, r=0, t=50, b=0))
    fig.write_html(path, include_plotlyjs=True)   # self-contained: works offline


def plot_loop_gaps(ds, P, path):
    """For each loop closure: distance between its endpoints in the guess vs measured."""
    guess, measured = [], []
    for idx, (i, j) in enumerate(ds.edges):
        if abs(j - i) == 1:
            continue
        guess.append(np.linalg.norm(P[j] - P[i]))
        measured.append(np.linalg.norm(ds.graph.at(idx).measured().translation()))
    guess, measured = np.array(guess), np.array(measured)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, max(guess.max(), measured.max()), 60)
    ax.hist(measured, bins=bins, alpha=0.7, label="measured (what the sensor says)")
    ax.hist(guess, bins=bins, alpha=0.7, label="in the starting guess")
    ax.set_xlabel("distance between the two poses of a loop closure [m]")
    ax.set_ylabel("number of loop closures")
    ax.set_title(f"{ds.name}: loop-closure distances, measured vs starting guess")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return guess, measured


def main(name="sphere", interactive=False):
    RESULTS.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(name)
    print(ds.summary())
    P = positions(ds.initial, ds.n_poses)
    print(f"bounding box: min {P.min(axis=0).round(1)}  max {P.max(axis=0).round(1)}")

    odo, loop, prior, odo_err, loop_err = cost_breakdown(ds)
    total = ds.graph.error(ds.initial)
    print(f"\nstarting cost (total)  : {total:,.1f}")
    print(f"  from odometry edges  : {odo:,.4f}  (max per edge {odo_err.max():.2e})")
    print(f"  from loop closures   : {loop:,.1f}")
    print(f"  from prior on pose 0 : {prior:,.4f}")
    print(f"  median loop-closure cost: {np.median(loop_err):,.1f}, "
          f"worst: {loop_err.max():,.1f}")

    plot_3d(ds, P, RESULTS / f"{name}_initial.png")
    guess, measured = plot_loop_gaps(ds, P, RESULTS / f"{name}_loop_gaps.png")
    print(f"\nloop-closure endpoint distance: measured median {np.median(measured):.2f} m, "
          f"in guess median {np.median(guess):.2f} m, max {guess.max():.2f} m")
    print(f"saved: {RESULTS / f'{name}_initial.png'}")
    print(f"saved: {RESULTS / f'{name}_loop_gaps.png'}")
    if interactive:
        html = RESULTS / f"{name}_initial.html"
        plot_3d_interactive(ds, P, html)
        print(f"saved: {html}  (open it in a browser)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Plot a dataset's starting guess")
    ap.add_argument("name", nargs="?", default="sphere", help="dataset name, e.g. sphere")
    ap.add_argument("--interactive", action="store_true",
                    help="also write a rotatable 3D .html page")
    args = ap.parse_args()
    main(args.name, args.interactive)
