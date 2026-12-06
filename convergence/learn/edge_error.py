"""
Learning topic 2: what is the "error" of ONE edge?

Takes one loop closure from the sphere (default: the first one, pose 0 -> pose 50),
computes its error and cost by hand, step by step, then checks GTSAM gets the same.

Run from the repo root:
    python convergence/learn/edge_error.py          # edge 0 -> 50
    python convergence/learn/edge_error.py 2004 2054  # any edge i j in the file
"""
import sys
from pathlib import Path

import numpy as np
import gtsam

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))
from preprocess import load_dataset  # noqa: E402

np.set_printoptions(precision=3, suppress=True)

i, j = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (0, 50)
ds = load_dataset("sphere")
k = ds.edges.index((i, j))                 # which factor in the graph is edge (i, j)
factor = ds.graph.at(k)

print(f"=== Edge {i} -> {j}  ({'odometry' if abs(j - i) == 1 else 'loop closure'}) ===\n")

# --- Step 1: the two poses, as the STARTING GUESS has them ---------------------
xi = ds.initial.atPose3(i)
xj = ds.initial.atPose3(j)
print("STEP 1  Where the starting guess puts the two poses (world frame)")
print(f"  pose {i}: position {xi.translation()}")
print(f"  pose {j}: position {xj.translation()}\n")

# --- Step 2: what the guess PREDICTS the measurement should be -----------------
# x_i^{-1} * x_j = "pose j, as seen from pose i"  (same as xi.between(xj))
predicted = xi.inverse() * xj
print("STEP 2  PREDICTED relative pose = x_i^-1 * x_j   (pose j seen from pose i)")
print(f"  translation {predicted.translation()}   "
      f"distance {np.linalg.norm(predicted.translation()):.2f} m")
print(f"  rotation angle {np.degrees(np.linalg.norm(gtsam.Rot3.Logmap(predicted.rotation()))):.1f} deg\n")

# --- Step 3: what the sensor MEASURED -----------------------------------------
Z = factor.measured()
print("STEP 3  MEASURED relative pose Z_ij   (from the EDGE line in the file)")
print(f"  translation {Z.translation()}   "
      f"distance {np.linalg.norm(Z.translation()):.2f} m")
print(f"  rotation angle {np.degrees(np.linalg.norm(gtsam.Rot3.Logmap(Z.rotation()))):.1f} deg\n")

# --- Step 4: the error = the difference, as 6 numbers -------------------------
# Z^{-1} * predicted is "how far predicted is from measured" as a pose.
# Logmap turns that pose into 6 numbers: [3 rotation (rad), 3 translation (m)].
diff = Z.inverse() * predicted
e = gtsam.Pose3.Logmap(diff)
print("STEP 4  ERROR e = Logmap( Z^-1 * predicted )   -> 6 numbers")
print(f"  rotation part    [rad] {e[:3]}   ({np.degrees(np.linalg.norm(e[:3])):.1f} deg total)")
print(f"  translation part [m]   {e[3:]}   ({np.linalg.norm(e[3:]):.1f} m total)")
print("  (all zeros would mean the guess agrees perfectly with this measurement)\n")

# --- Step 5: weight it by the information matrix ------------------------------
R = factor.noiseModel().R()               # GTSAM stores sqrt(Omega)
Omega = R.T @ R
print("STEP 5  WEIGHTS = information matrix Omega (diagonal shown)")
print(f"  {np.diag(Omega)}")
print(f"  -> sigma = 1/sqrt(Omega): rotation {1/np.sqrt(Omega[0,0]):.4f} rad, "
      f"translation {1/np.sqrt(Omega[3,3]):.2f} m\n")

# --- Step 6: the cost of this one edge ----------------------------------------
cost_by_hand = 0.5 * e @ Omega @ e
cost_gtsam = factor.error(ds.initial)
print("STEP 6  COST of this edge = 0.5 * e^T * Omega * e")
print(f"  by hand : {cost_by_hand:,.4f}")
print(f"  GTSAM   : {cost_gtsam:,.4f}   <- factor.error(initial)")
print(f"  match   : {np.isclose(cost_by_hand, cost_gtsam)}\n")

# --- Where does the cost come from? -------------------------------------------
parts = 0.5 * e * (Omega @ e)              # contribution of each of the 6 numbers
print("WHERE THE COST COMES FROM (per component, roughly)")
print(f"  rotation    : {parts[:3].sum():>12,.1f}")
print(f"  translation : {parts[3:].sum():>12,.1f}")
