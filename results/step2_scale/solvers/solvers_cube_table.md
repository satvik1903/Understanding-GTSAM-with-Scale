| poses n | configuration | nonlinear iterations | inner PCG iterations | construction time (s) | chordal init time (s) | optimization time (s) | total time (s) | time to target (s) | peak memory (GB) | final obj. / residual | gap to f_ref | reached target (runs) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | GN + direct (Cholesky) | 3 | — | 0.038 | 0.052 | 0.043 | 0.134 | 0.017 | 0.10 | 1.8036 | 2.1e-15 | 9/9 | converged |
| 512 | GN + PCG (block-Jacobi) | 3 | 54 | 0.039 | 0.052 | 0.033 | 0.124 | 0.021 | 0.09 | 1.8037 | 4.1e-05 | 9/9 | converged |
| 512 | LM + direct (Cholesky) | 3 | — | 0.039 | 0.052 | 0.044 | 0.135 | 0.018 | 0.09 | 1.8036 | 0.0e+00 | 9/9 | converged |
| 512 | LM + PCG (block-Jacobi) | 3 | 54 | 0.039 | 0.052 | 0.035 | 0.127 | 0.022 | 0.09 | 1.8037 | 4.1e-05 | 9/9 | converged |
| 1,000 | GN + direct (Cholesky) | 3 | — | 0.060 | 0.182 | 0.138 | 0.387 | 0.052 | 0.13 | 1.8475 | 2.0e-14 | 9/9 | converged |
| 1,000 | GN + PCG (block-Jacobi) | 3 | 75 | 0.060 | 0.182 | 0.051 | 0.294 | 0.044 | 0.09 | 1.8477 | 7.9e-05 | 9/9 | converged |
| 1,000 | LM + direct (Cholesky) | 3 | — | 0.059 | 0.182 | 0.146 | 0.392 | 0.057 | 0.13 | 1.8475 | 0.0e+00 | 9/9 | converged |
| 1,000 | LM + PCG (block-Jacobi) | 3 | 75 | 0.059 | 0.182 | 0.055 | 0.297 | 0.047 | 0.09 | 1.8477 | 7.9e-05 | 9/9 | converged |
| 2,197 | GN + direct (Cholesky) | 3 | — | 0.114 | 0.852 | 0.595 | 1.562 | 0.220 | 0.25 | 1.8818 | 3.0e-14 | 9/9 | converged |
| 2,197 | GN + PCG (block-Jacobi) | 3 | 93 | 0.115 | 0.852 | 0.092 | 1.063 | 0.055 | 0.11 | 1.8818 | 1.4e-05 | 9/9 | converged |
| 2,197 | LM + direct (Cholesky) | 3 | — | 0.114 | 0.852 | 0.610 | 1.575 | 0.225 | 0.25 | 1.8818 | 0.0e+00 | 9/9 | converged |
| 2,197 | LM + PCG (block-Jacobi) | 3 | 93 | 0.114 | 0.852 | 0.098 | 1.069 | 0.055 | 0.11 | 1.8818 | 1.4e-05 | 9/9 | converged |
