Fitted power laws y ∝ n^k (least squares in log-log over all sizes)

| shape | largest n | chordal init time | GN-direct time | GN-PCG time | GN-direct peak memory | GN-PCG peak memory | inner PCG iterations | nonlinear iterations | speed-up at largest n |
|---|---|---|---|---|---|---|---|---|---|
| sphere | 64,000 | n^1.53 | n^1.29 | n^0.99 | n^0.74 | n^0.47 | n^0.66 | 2 | 7.0x |
| torus | 64,082 | n^1.41 | n^1.18 | n^1.02 | n^0.60 | n^0.41 | n^0.67 | 3 | 1.9x |
| cube | 64,000 | n^2.20 | n^2.01 | n^0.84 | n^1.11 | n^0.48 | n^0.35 | 3 | 305.7x |
