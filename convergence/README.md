# Convergence: noise, starting guess and outliers

**Question:** what decides whether GTSAM's optimizer reaches the *correct* shape, and
when does it get stuck or break?

## What we vary

- **Starting guess:** odometry chaining, chordal initialization, perturbed truth, random
- **Optimizer:** Gauss-Newton, Levenberg-Marquardt, Dogleg
- **Measurement noise:** rotation noise and translation noise, varied separately
- **Outliers:** fake loop closures, and robust cost functions (Huber, Cauchy, GNC) against them

## Method

The real datasets have no ground truth. So each dataset is optimized carefully once, and
the result is used as a **reference truth**. New measurements are then generated from it
with noise we control, which gives a known correct answer to score every run against.

**Metrics:** final cost, iterations, converged yes/no, absolute trajectory error (ATE)
after alignment, rotation error.

## Order of work

1. Sphere: plot the odometry starting guess
2. Sphere: reference truth + metrics
3. Sphere: Experiment A (starting guess × optimizer)
4. Sphere: Experiment B (measurement noise)
5. Sphere: Experiment C (outliers + robust kernels)
6. Repeat on torus, grid, parking garage and compare

Code goes in `src/`, generated plots and tables in `results/`.
