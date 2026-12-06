| poses n | configuration | nonlinear iterations | inner PCG iterations | construction time (s) | chordal init time (s) | optimization time (s) | total time (s) | time to target (s) | peak memory (GB) | final obj. / residual | gap to f_ref | reached target (runs) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 499 | GN + direct (Cholesky) | 2 | — | 0.207 | 0.045 | 0.026 | 0.278 | 0.015 | 0.11 | 2.1886 | 1.1e-14 | 9/9 | converged |
| 499 | GN + PCG (block-Jacobi) | 2 | 19 | 0.208 | 0.045 | 0.019 | 0.272 | 0.014 | 0.11 | 2.1886 | 6.7e-06 | 9/9 | converged |
| 499 | LM + direct (Cholesky) | 2 | — | 0.208 | 0.045 | 0.027 | 0.282 | 0.016 | 0.11 | 2.1886 | 0.0e+00 | 9/9 | converged |
| 499 | LM + PCG (block-Jacobi) | 2 | 19 | 0.212 | 0.045 | 0.020 | 0.276 | 0.014 | 0.11 | 2.1886 | 6.7e-06 | 9/9 | converged |
| 999 | GN + direct (Cholesky) | 2 | — | 0.239 | 0.117 | 0.065 | 0.421 | 0.037 | 0.13 | 2.1560 | 4.6e-14 | 9/9 | converged |
| 999 | GN + PCG (block-Jacobi) | 2 | 26 | 0.244 | 0.117 | 0.033 | 0.394 | 0.023 | 0.12 | 2.1560 | 5.0e-06 | 9/9 | converged |
| 999 | LM + direct (Cholesky) | 2 | — | 0.242 | 0.117 | 0.070 | 0.425 | 0.039 | 0.13 | 2.1560 | 0.0e+00 | 9/9 | converged |
| 999 | LM + PCG (block-Jacobi) | 2 | 26 | 0.240 | 0.117 | 0.036 | 0.393 | 0.024 | 0.12 | 2.1560 | 5.0e-06 | 9/9 | converged |
| 1,999 | GN + direct (Cholesky) | 2 | — | 0.305 | 0.342 | 0.183 | 0.832 | 0.100 | 0.17 | 2.1696 | 0.0e+00 | 9/9 | converged |
| 1,999 | GN + PCG (block-Jacobi) | 2 | 37 | 0.303 | 0.342 | 0.060 | 0.704 | 0.041 | 0.13 | 2.1696 | 2.9e-06 | 9/9 | converged |
| 1,999 | LM + direct (Cholesky) | 2 | — | 0.303 | 0.342 | 0.190 | 0.836 | 0.103 | 0.18 | 2.1696 | 8.1e-14 | 9/9 | converged |
| 1,999 | LM + PCG (block-Jacobi) | 2 | 37 | 0.303 | 0.342 | 0.065 | 0.708 | 0.043 | 0.14 | 2.1696 | 2.9e-06 | 9/9 | converged |
