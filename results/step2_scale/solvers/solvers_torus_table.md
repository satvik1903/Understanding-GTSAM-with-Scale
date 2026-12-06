| poses n | configuration | nonlinear iterations | inner PCG iterations | construction time (s) | chordal init time (s) | optimization time (s) | total time (s) | time to target (s) | peak memory (GB) | final obj. / residual | gap to f_ref | reached target (runs) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | GN + direct (Cholesky) | 3 | — | 0.035 | 0.021 | 0.020 | 0.076 | 0.008 | 0.09 | 1.3457 | 2.9e-15 | 9/9 | converged |
| 512 | GN + PCG (block-Jacobi) | 3 | 35 | 0.035 | 0.021 | 0.019 | 0.074 | 0.010 | 0.08 | 1.3458 | 2.3e-05 | 9/9 | converged |
| 512 | LM + direct (Cholesky) | 3 | — | 0.035 | 0.021 | 0.022 | 0.077 | 0.009 | 0.09 | 1.3457 | 0.0e+00 | 9/9 | converged |
| 512 | LM + PCG (block-Jacobi) | 3 | 35 | 0.035 | 0.021 | 0.020 | 0.078 | 0.011 | 0.09 | 1.3458 | 2.3e-05 | 9/9 | converged |
| 990 | GN + direct (Cholesky) | 3 | — | 0.054 | 0.051 | 0.044 | 0.148 | 0.018 | 0.09 | 1.3323 | 9.0e-15 | 9/9 | converged |
| 990 | GN + PCG (block-Jacobi) | 3 | 86 | 0.053 | 0.051 | 0.047 | 0.151 | 0.032 | 0.09 | 1.3323 | 1.0e-05 | 9/9 | converged |
| 990 | LM + direct (Cholesky) | 3 | — | 0.054 | 0.051 | 0.048 | 0.153 | 0.020 | 0.10 | 1.3323 | 0.0e+00 | 9/9 | converged |
| 990 | LM + PCG (block-Jacobi) | 3 | 86 | 0.054 | 0.051 | 0.053 | 0.159 | 0.035 | 0.09 | 1.3323 | 1.0e-05 | 9/9 | converged |
| 2,016 | GN + direct (Cholesky) | 3 | — | 0.095 | 0.126 | 0.101 | 0.320 | 0.041 | 0.11 | 1.3292 | 1.6e-14 | 9/9 | converged |
| 2,016 | GN + PCG (block-Jacobi) | 3 | 140 | 0.094 | 0.126 | 0.090 | 0.309 | 0.060 | 0.10 | 1.3292 | 2.5e-05 | 9/9 | converged |
| 2,016 | LM + direct (Cholesky) | 3 | — | 0.093 | 0.126 | 0.111 | 0.330 | 0.045 | 0.11 | 1.3292 | 0.0e+00 | 9/9 | converged |
| 2,016 | LM + PCG (block-Jacobi) | 3 | 140 | 0.093 | 0.126 | 0.098 | 0.317 | 0.063 | 0.10 | 1.3292 | 2.5e-05 | 9/9 | converged |
