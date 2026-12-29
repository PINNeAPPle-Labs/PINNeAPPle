# Native backend vs the NumPy reference

Machine: Linux-7.3.9-arch1-1-x86_64-with-glibc2.44 · x86_64 · Python 3.14.10 · NumPy 2.5.5

Library: `~/.cache/pinneapple/native/00443bf8b1ac47dd/libpinneapple_native.so`
Build: `cc -O3 -fPIC -shared -std=c11 -fno-fast-math -Wall -Wextra (linux/x86_64)`

| grid | operation | C median (ms) | NumPy median (ms) | speedup (median of paired ratios) | ratio range | max abs difference |
|---|---|---|---|---|---|---|
| 129x129 | `laplacian_2d` | 0.035 | 0.122 | 3.6× | 2.4–4.1× | 0.0e+00 |
| 129x129 | `heat_step_2d` | 0.864 | 7.230 | 8.8× | 7.5–9.1× | 0.0e+00 |
| 129x129 | `jacobi_2d` | 3.340 | 25.641 | 7.6× | 7.3–9.1× | 0.0e+00 |
| 513x513 | `laplacian_2d` | 0.729 | 3.672 | 5.2× | 5.0–17.3× | 0.0e+00 |
| 513x513 | `heat_step_2d` | 16.808 | 213.284 | 12.5× | 10.4–14.0× | 0.0e+00 |
| 513x513 | `jacobi_2d` | 70.773 | 854.180 | 11.6× | 10.7–12.9× | 0.0e+00 |

11 pairs per row, the two backends timed back to back and the order alternated, on the kernels as written — the heat and Jacobi rows carry 50 and 200 steps respectively. The speedup is the median of the per-pair ratios and the range is the smallest and largest of those same ratios: on a host that is also running other work the range is wide for both backends, and a paired ratio is the only comparison that survives it. The difference column is the two backends' agreement, so a fast row that disagreed would be visible rather than reported as a win.
