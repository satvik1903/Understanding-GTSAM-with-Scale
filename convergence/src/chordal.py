"""
Step 1: chordal initialization, written from scratch (Carlone et al., ICRA 2015, Sec. III-B,
originally Martinec & Pajdla 2007).

Idea: if rotations were known, pose-graph optimization would be a LINEAR least-squares
problem (paper Eq. 4). So:
  A. estimate all rotations first, with a linear "relaxation" (chordal), then
  B. with rotations fixed, solve for all translations (also linear).
The result is a starting guess for Gauss-Newton (step 2), not the final answer.

A. Rotations (chordal relaxation)
   Each edge measures R_ij ~= R_i^T R_j, i.e.  R_i R_ij - R_j = 0.
   Treat the 9 entries of every R_i as free numbers (forget they must be a rotation):
   then every edge gives 9 LINEAR equations. Solve all of them in least squares,
   with R_0 fixed (the anchor, like the prior), then "round" each 3x3 result M_i to the
   nearest true rotation with an SVD (paper Eq. 22-23).

B. Translations
   Each edge measures t_ij ~= R_i^T (t_j - t_i), i.e.  t_j - t_i = R_i t_ij.
   With R_i known this is linear in the t's. Fix t_0 and solve in least squares.

Both use unit weights (the paper's isotropic version), not the file's information matrices.

Usage (from the repo root):
    python convergence/src/chordal.py          # sphere
    python convergence/src/chordal.py torus
"""

import sys
import time
from pathlib import Path

import gtsam
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import load_dataset   # noqa: E402


def edge_measurements(ds):
    """List of (i, j, R_ij, t_ij) for every between-factor, in graph order."""
    out = []
    for idx, (i, j) in enumerate(ds.edges):
        Z = ds.graph.at(idx).measured()
        out.append((i, j, Z.rotation().matrix(), Z.translation()))
    return out


def project_to_SO3(M):
    """Closest rotation matrix to M (Frobenius norm), paper Eq. 23."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])   # keeps det = +1 (no mirror)
    return U @ D @ Vt


def chordal_rotations(n, meas, R0):
    """A. Linear least squares for all rotations, R_0 fixed. Returns list of n 3x3 rotations.

    Unknowns: the 9 entries of R_1..R_{n-1}, row-major: x[9*(k-1) + 3*a + c] = R_k[a, c].
    Edge (i, j): for every (a, b):  sum_c R_i[a,c] * R_ij[c,b]  -  R_j[a,b]  = 0.
    Terms that involve R_0 are known, so they move to the right-hand side.
    """
    def var(k, a, c):                     # column index of R_k[a, c]
        return 9 * (k - 1) + 3 * a + c

    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for i, j, Rij, _ in meas:
        for a in range(3):
            for b in range(3):
                known = 0.0
                for c in range(3):        # + R_i[a,c] * R_ij[c,b]
                    if i == 0:
                        known += R0[a, c] * Rij[c, b]
                    else:
                        rows.append(r); cols.append(var(i, a, c)); vals.append(Rij[c, b])
                if j == 0:                # - R_j[a,b]
                    known -= R0[a, b]
                else:
                    rows.append(r); cols.append(var(j, a, b)); vals.append(-1.0)
                rhs.append(-known)
                r += 1

    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, 9 * (n - 1)))
    b = np.array(rhs)
    x = spla.spsolve((A.T @ A).tocsc(), A.T @ b)      # normal equations: A^T A x = A^T b

    Rs = [R0]
    for k in range(1, n):
        M = x[9 * (k - 1): 9 * k].reshape(3, 3)       # relaxed: not a rotation yet
        Rs.append(project_to_SO3(M))
    return Rs


def solve_translations(n, meas, Rs, t0):
    """B. Linear least squares for all translations, rotations fixed, t_0 fixed.

    Edge (i, j):  t_j - t_i = R_i t_ij   (3 equations).
    """
    def var(k, a):
        return 3 * (k - 1) + a

    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for i, j, _, tij in meas:
        target = Rs[i] @ tij
        for a in range(3):
            known = 0.0
            if j == 0:
                known += t0[a]
            else:
                rows.append(r); cols.append(var(j, a)); vals.append(1.0)
            if i == 0:
                known -= t0[a]
            else:
                rows.append(r); cols.append(var(i, a)); vals.append(-1.0)
            rhs.append(target[a] - known)
            r += 1

    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, 3 * (n - 1)))
    x = spla.spsolve((A.T @ A).tocsc(), A.T @ np.array(rhs))
    return [t0] + [x[3 * (k - 1): 3 * k] for k in range(1, n)]


def chordal_init(ds):
    """Full chordal initialization -> gtsam.Values with one Pose3 per pose."""
    meas = edge_measurements(ds)
    p0 = ds.initial.atPose3(0)            # anchor = pose 0 where the prior puts it
    Rs = chordal_rotations(ds.n_poses, meas, p0.rotation().matrix())
    ts = solve_translations(ds.n_poses, meas, Rs, p0.translation())
    values = gtsam.Values()
    for k in range(ds.n_poses):
        values.insert(k, gtsam.Pose3(gtsam.Rot3(Rs[k]), gtsam.Point3(*ts[k])))
    return values


# ----------------------------------------------------------------------------
# Checks and comparison with GTSAM's own implementation
# ----------------------------------------------------------------------------
def rotation_cost(ds, values):
    """Paper's rotation-only cost (Problem P, Eq. 5): sum over edges of
    (angle between measured R_ij and R_i^T R_j)^2. Unweighted, in rad^2."""
    total = 0.0
    for idx, (i, j) in enumerate(ds.edges):
        Rij = ds.graph.at(idx).measured().rotation()
        pred = values.atPose3(i).rotation().between(values.atPose3(j).rotation())
        total += np.linalg.norm(gtsam.Rot3.Logmap(Rij.between(pred))) ** 2
    return total


def angle_deg(Ra, Rb):
    return np.degrees(np.linalg.norm(gtsam.Rot3.Logmap(Ra.between(Rb))))


def main(name="sphere"):
    from plot_initial import positions, plot_3d, plot_3d_interactive

    ds = load_dataset(name)
    print(ds.summary())

    t = time.perf_counter()
    ours = chordal_init(ds)
    t_ours = time.perf_counter() - t

    t = time.perf_counter()
    theirs = gtsam.InitializePose3.initialize(ds.graph)
    t_theirs = time.perf_counter() - t

    # 1) Are our rotations valid rotations?  R^T R = I, det = +1
    worst = max(np.abs(ours.atPose3(k).rotation().matrix().T
                       @ ours.atPose3(k).rotation().matrix() - np.eye(3)).max()
                for k in range(ds.n_poses))
    print(f"\n[check] max |R^T R - I| over all our rotations: {worst:.1e}")

    # 2) Same rotations as GTSAM's chordal step (rotations only, before its GN step)?
    #    Align the two solutions at pose 0, then compare every pose.
    gt_rot = gtsam.InitializePose3.computeOrientationsChordal(
        gtsam.InitializePose3.buildPose3graph(ds.graph))
    align = ours.atPose3(0).rotation().compose(gt_rot.atRot3(0).inverse())
    diffs = np.array([angle_deg(ours.atPose3(k).rotation(),
                                align.compose(gt_rot.atRot3(k)))
                      for k in range(ds.n_poses)])
    print(f"[check] chordal rotations, ours vs GTSAM (aligned at pose 0): "
          f"median {np.median(diffs):.3f} deg, max {diffs.max():.3f} deg")
    gt_rot_vals = gtsam.Values()
    for k in range(ds.n_poses):
        gt_rot_vals.insert(k, gtsam.Pose3(gt_rot.atRot3(k), gtsam.Point3(0, 0, 0)))
    print(f"[check] rotation cost of chordal rotations: ours {rotation_cost(ds, ours):.1f}, "
          f"GTSAM {rotation_cost(ds, gt_rot_vals):.1f}  (lower = better)")

    # 3) How good is each starting guess?
    print(f"\n{'starting guess':<26}{'rotation cost (rad^2)':>22}{'full cost':>18}{'time [s]':>10}")
    for label, vals, secs in [("odometry (file)", ds.initial, None),
                              ("chordal (ours)", ours, t_ours),
                              ("chordal + 1 GN (GTSAM)", theirs, t_theirs)]:
        # the prior pins pose 0 to the file's pose; GTSAM's frame may differ there,
        # so for a fair full cost leave the prior out.
        full = sum(ds.graph.at(k).error(vals) for k in range(ds.n_edges))
        s = "" if secs is None else f"{secs:.2f}"
        print(f"{label:<26}{rotation_cost(ds, vals):>22,.1f}{full:>18,.1f}{s:>10}")

    # 4) Plots of our chordal starting guess
    out = REPO / "results" / "step1_reproduce" / "our_chordal"
    P = positions(ours, ds.n_poses)
    plot_3d(ds, P, out / f"{name}_chordal.png", "chordal starting guess (ours)")
    plot_3d_interactive(ds, P, out / f"{name}_chordal.html", "chordal starting guess (ours)")
    print(f"\nsaved: {out / f'{name}_chordal.png'}\nsaved: {out / f'{name}_chordal.html'}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
