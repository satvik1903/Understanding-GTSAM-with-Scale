| dataset | init | opt | iters | initial cost | final cost | time (s) | pos RMSE to best | correct |
|---|---|---|--:|--:|--:|--:|--:|:-:|
| sphere-a | odometry | GN | 1 | 1.66e+08 | 7.85e+08 | 0.08 | 743 | **no** |
| sphere-a | odometry | LM | 72 | 1.66e+08 | 3.76e+06 | 4.98 | 138 | **no** |
| sphere-a | odometry | DL | 100 | 1.66e+08 | 3.8e+06 | 7.71 | 148 | **no** |
| sphere-a | chordal | GN | 3 | 1.52e+06 | 1.49e+06 | 0.44 | 0 | yes |
| sphere-a | chordal | LM | 3 | 1.52e+06 | 1.49e+06 | 0.45 | 0.00321 | yes |
| sphere-a | chordal | DL | 8 | 1.52e+06 | 1.49e+06 | 0.89 | 0.0185 | yes |
| torus | odometry | GN | 1 | 2.4e+06 | 3.87e+06 | 0.13 | 17.2 | **no** |
| torus | odometry | LM | 69 | 2.4e+06 | 3e+04 | 8.27 | 8.94 | **no** |
| torus | odometry | DL | 76 | 2.4e+06 | 3e+04 | 10.69 | 8.94 | **no** |
| torus | chordal | GN | 3 | 1.24e+04 | 1.21e+04 | 0.85 | 2.12e-05 | yes |
| torus | chordal | LM | 3 | 1.24e+04 | 1.21e+04 | 0.87 | 2.28e-05 | yes |
| torus | chordal | DL | 6 | 1.24e+04 | 1.21e+04 | 1.47 | 0 | yes |
| cube | odometry | GN | 1 | 9.53e+07 | 2.95e+08 | 4.20 | 43.9 | **no** |
| cube | odometry | LM | 60 | 9.53e+07 | 2.53e+05 | 246.68 | 11.1 | **no** |
| cube | odometry | DL | 53 | 9.53e+07 | 2.45e+05 | 208.48 | 11.2 | **no** |
| cube | chordal | GN | 3 | 4.88e+04 | 4.22e+04 | 27.81 | 2.47e-05 | yes |
| cube | chordal | LM | 3 | 4.88e+04 | 4.22e+04 | 27.57 | 3.8e-05 | yes |
| cube | chordal | DL | 7 | 4.88e+04 | 4.22e+04 | 43.64 | 0 | yes |
