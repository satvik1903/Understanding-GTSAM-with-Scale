"""
Synthetic 3D pose graphs with known ground truth, at any size (Step 2 and Step 3).

Three families, built to copy the structure of the benchmark files sphere_bignoise_vertex3.g2o
(sphere-a), torus3D.g2o and grid3D.g2o (Carlone et al., ICRA 2015) while letting us change size
and noise:

  sphere: the robot spirals over a sphere from the north pole to the south pole. The reference is
          sphere-a: 50 poses per ring x 44 rings = 2200 poses, radius ~99, step ~10. To change
          size we SCALE THE WHOLE SHAPE by s = sqrt(n / 2200): 50 s poses per ring, 44 s rings,
          radius 99 s, so the step length stays the same. As in sphere-a every pose i is linked
          to the three poses i + ppr - 1, i + ppr, i + ppr + 1 on the next ring (probability 1).

  torus : the robot spirals around the tube of a torus. The reference torus is torus3D.g2o:
          100 poses per winding x 50 windings = 5000 poses. To change size we SCALE THE
          WHOLE SHAPE by s = sqrt(n / 5000): 100 s poses per winding and 50 s windings, with
          the step length (1) and the spacing between windings (4) unchanged, so the torus is
          the same shape, just bigger. Loop closures link pose i to the same spot on the next
          winding (i + poses_per_turn) with probability 0.81, and the last winding back to the
          first (closing the big loop).
  cube  : serpentine walk through an L x L x L grid with unit steps (as in grid3D.g2o).
          Loop closures link grid neighbours that are not consecutive in time, with
          probability 0.96. Size = L^3.

The loop-closure *pattern* and density are the same at every size, so only size changes.

Measurements: for each edge (i, j), z_ij = (T_i^-1 T_j) * Exp(noise), noise ~ N(0, diag(
sigma_r^2 I3, sigma_t^2 I3)) in GTSAM's tangent order [rotation, translation].
Default noise copies each real file's information matrix: torus/cube sigma_r = 0.05 rad,
sigma_t = 0.1 (information 400 and 100); sphere sigma_r = 0.0158 rad, sigma_t = 1
(information 4000 and 1).
Odometry starting guess: chain the noisy odometry measurements from the true pose 0.
Edges are stored in time order (by later pose), as a robot would produce them.

Python:
    from synthetic import make_synthetic
    ds, truth = make_synthetic("torus", 2000, seed=0)     # Dataset + true gtsam.Values

Command line (writes data/synthetic/<kind>_n<N>_s<seed>.g2o and ..._truth.g2o):
    python shared/synthetic.py                       # default size sweep for both kinds
    python shared/synthetic.py --kind cube --sizes 1000 8000 --sigma-r 0.1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gtsam
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import Dataset, _prior_factor, data_dir  # noqa: E402

REF_POSES_PER_TURN, REF_TURNS = 100, 50      # torus3D.g2o: 5000 poses
REF_PPR, REF_RINGS, REF_RADIUS = 50, 44, 98.9  # sphere-a: 2200 poses
SPHERE_LC_PROB = 1.0
NOISE = {"sphere": (1 / np.sqrt(4000.0), 1.0), "torus": (0.05, 0.1), "cube": (0.05, 0.1)}
TORUS_LC_PROB = 0.81
CUBE_LC_PROB = 0.96
DEFAULT_SIZES = {"sphere": [550, 1250, 2200, 4950, 8800, 19800, 26950],  # scale 0.5 ... 3.5
                 "torus": [1250, 2450, 5000, 9800, 20000, 31250],    # scale 0.5 ... 2.5
                 "cube": [512, 1000, 2197, 4096, 8000, 15625, 27000]}  # 8^3 ... 30^3


# ----------------------------------------------------------------------------
# Ground-truth trajectories
# ----------------------------------------------------------------------------
def _frame(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Rotation whose x-axis points along `forward` and z-axis as close as possible to `up`."""
    x = forward / np.linalg.norm(forward)
    z = up - np.dot(up, x) * x
    if np.linalg.norm(z) < 1e-9:                       # forward parallel to up
        alt = np.array([0.0, 1.0, 0.0]) if abs(x[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        z = alt - np.dot(alt, x) * x
    z /= np.linalg.norm(z)
    return np.column_stack([x, np.cross(z, x), z])


def torus_truth(n: int) -> tuple[list[gtsam.Pose3], list[tuple[int, int]], int]:
    """Same-shape torus scaled to ~n poses. Returns (poses, candidate loop pairs, n)."""
    s = np.sqrt(n / (REF_POSES_PER_TURN * REF_TURNS))
    ppt = max(8, round(REF_POSES_PER_TURN * s))   # poses per winding
    turns = max(3, round(REF_TURNS * s))          # windings
    n = ppt * turns
    r = ppt / (2 * np.pi)                      # tube radius: unit step along the tube
    R = 2.0 * r                                # major radius: same shape at every scale
    k = np.arange(n)
    v = 2 * np.pi * k / ppt                    # angle around the tube (fast)
    u = 2 * np.pi * k / n                      # angle around the main ring (slow)
    pos = np.column_stack([(R + r * np.cos(v)) * np.cos(u),
                           (R + r * np.cos(v)) * np.sin(u),
                           r * np.sin(v)])
    normal = np.column_stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)])
    fwd = np.roll(pos, -1, axis=0) - pos
    poses = [gtsam.Pose3(gtsam.Rot3(_frame(fwd[i], normal[i])), pos[i]) for i in range(n)]
    pairs = [(i, i + ppt) for i in range(n - ppt)]
    pairs += [(i, n - ppt + i) for i in range(ppt)]   # last winding back to the first
    return poses, pairs, n


def sphere_truth(n: int) -> tuple[list[gtsam.Pose3], list[tuple[int, int]], int]:
    """Same-shape pole-to-pole spiral on a sphere, ~n poses. Returns (poses, loop pairs, n)."""
    s = np.sqrt(n / (REF_PPR * REF_RINGS))
    ppr = max(8, round(REF_PPR * s))           # poses per ring
    rings = max(3, round(REF_RINGS * s))
    n = ppr * rings
    radius = REF_RADIUS * ppr / REF_PPR        # same step length at every scale
    k = np.arange(n)
    theta = np.pi * (k / ppr + 0.5) / rings    # polar angle: north -> south (slow)
    phi = 2 * np.pi * k / ppr                  # azimuth (fast)
    normal = np.column_stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                              np.cos(theta)])
    pos = radius * normal
    fwd = np.vstack([np.diff(pos, axis=0), pos[-1] - pos[-2]])
    poses = [gtsam.Pose3(gtsam.Rot3(_frame(fwd[i], normal[i])), pos[i]) for i in range(n)]
    pairs = [(i, i + ppr + d) for d in (-1, 0, 1) for i in range(n) if i + ppr + d < n]
    return poses, pairs, n


def cube_truth(n: int) -> tuple[list[gtsam.Pose3], list[tuple[int, int]], int]:
    """Serpentine walk through an L^3 grid. Returns (poses, candidate loop pairs, n)."""
    L = max(2, round(n ** (1 / 3)))
    cells = []
    for z in range(L):
        ys = range(L) if z % 2 == 0 else range(L - 1, -1, -1)
        for y_i, y in enumerate(ys):
            row_forward = (z * L + y_i) % 2 == 0
            xs = range(L) if row_forward else range(L - 1, -1, -1)
            cells += [(x, y, z) for x in xs]
    pos = np.array(cells, dtype=float)
    n = len(pos)
    index = {c: i for i, c in enumerate(cells)}
    fwd = np.vstack([np.diff(pos, axis=0), pos[-1] - pos[-2]])
    up = np.array([0.0, 0.0, 1.0])
    poses = [gtsam.Pose3(gtsam.Rot3(_frame(fwd[i], up)), pos[i]) for i in range(n)]
    pairs = []
    for i, (x, y, z) in enumerate(cells):
        for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            j = index.get((x + d[0], y + d[1], z + d[2]))
            if j is not None and abs(j - i) > 1:
                pairs.append((min(i, j), max(i, j)))
    return poses, pairs, n


# ----------------------------------------------------------------------------
# Noisy graph
# ----------------------------------------------------------------------------
def make_synthetic(kind: str, n: int, seed: int = 0, sigma_r: float | None = None,
                   sigma_t: float | None = None, lc_prob: float | None = None,
                   add_prior: bool = True) -> tuple[Dataset, gtsam.Values]:
    """
    Build a noisy synthetic pose graph. Returns (Dataset, ground-truth Values).
    The Dataset has the same fields as shared/preprocess.load_dataset returns.
    """
    if kind == "sphere":
        truth, candidates, n = sphere_truth(n)
        p = SPHERE_LC_PROB if lc_prob is None else lc_prob
    elif kind == "torus":
        truth, candidates, n = torus_truth(n)
        p = TORUS_LC_PROB if lc_prob is None else lc_prob
    elif kind == "cube":
        truth, candidates, n = cube_truth(n)
        p = CUBE_LC_PROB if lc_prob is None else lc_prob
    else:
        raise ValueError(f"unknown kind {kind!r} (use 'sphere', 'torus' or 'cube')")
    sigma_r = NOISE[kind][0] if sigma_r is None else sigma_r
    sigma_t = NOISE[kind][1] if sigma_t is None else sigma_t

    rng = np.random.default_rng(seed)
    loops = [pq for pq in candidates if rng.random() < p]
    edges = [(i, i + 1) for i in range(n - 1)] + loops
    edges.sort(key=lambda e: (max(e), min(e)))            # time order

    sigmas = np.array([sigma_r] * 3 + [sigma_t] * 3)
    noise_model = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
    graph = gtsam.NonlinearFactorGraph()
    odom = {}
    for i, j in edges:
        z = truth[i].between(truth[j]).compose(gtsam.Pose3.Expmap(rng.normal(0.0, sigmas)))
        graph.add(gtsam.BetweenFactorPose3(i, j, z, noise_model))
        if j == i + 1:
            odom[i] = z

    initial, truth_values = gtsam.Values(), gtsam.Values()
    pose = truth[0]
    for k in range(n):
        if k > 0:
            pose = pose.compose(odom[k - 1])
        initial.insert(k, pose)
        truth_values.insert(k, truth[k])
    if add_prior:
        graph.add(_prior_factor(3, truth[0]))

    name = f"{kind}_n{n}_s{seed}"
    ds = Dataset(name=name, dim=3, path=Path(f"<synthetic:{name}>"), graph=graph,
                 initial=initial, n_poses=n, edges=edges, has_prior=add_prior)
    return ds, truth_values


def write_synthetic(ds: Dataset, truth: gtsam.Values, out_dir: Path) -> tuple[Path, Path]:
    """Write the noisy graph (vertices = odometry guess) and the ground truth as .g2o."""
    out_dir.mkdir(parents=True, exist_ok=True)
    no_prior = gtsam.NonlinearFactorGraph()
    for idx in range(ds.graph.size()):
        f = ds.graph.at(idx)
        if isinstance(f, gtsam.BetweenFactorPose3):
            no_prior.add(f)
    g2o = out_dir / f"{ds.name}.g2o"
    tru = out_dir / f"{ds.name}_truth.g2o"
    gtsam.writeG2o(no_prior, ds.initial, str(g2o))
    gtsam.writeG2o(no_prior, truth, str(tru))
    return g2o, tru


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", nargs="+", default=["sphere", "torus", "cube"],
                    choices=["sphere", "torus", "cube"])
    ap.add_argument("--sizes", nargs="+", type=int, help="target number of poses "
                    "(torus rounds to (100 s) x (50 s), cube to L^3)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma-r", type=float, default=None,
                    help="rotation noise std [rad] (default: per kind)")
    ap.add_argument("--sigma-t", type=float, default=None,
                    help="translation noise std (default: per kind)")
    ap.add_argument("--out", type=Path, default=None, help="default: data/synthetic")
    args = ap.parse_args()
    out = args.out or data_dir() / "synthetic"

    print(f"{'name':22s} {'poses':>6s} {'edges':>7s} {'loops':>7s} {'loops/pose':>10s}")
    for kind in args.kind:
        for n in (args.sizes or DEFAULT_SIZES[kind]):
            ds, truth = make_synthetic(kind, n, args.seed, args.sigma_r, args.sigma_t)
            write_synthetic(ds, truth, out)
            print(f"{ds.name:22s} {ds.n_poses:6d} {ds.n_edges:7d} {ds.n_loop_closures:7d} "
                  f"{ds.n_loop_closures / ds.n_poses:10.2f}")
    print(f"\nwrote .g2o files (noisy graph + _truth) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
