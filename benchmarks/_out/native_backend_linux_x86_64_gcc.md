# Native backend vs the NumPy reference

Machine: Linux-7.3.11-arch1-2-x86_64-with-glibc2.44 · 13th Gen Intel(R) Core(TM) i7-13650HX (x86_64) · Python 3.14.10 · NumPy 2.5.5

Library: `~/.cache/pinneapple/native/00443bf8b1ac47dd/libpinneapple_native.so`
Build: `cc -O3 -fPIC -shared -std=c11 -fno-fast-math -Wall -Wextra (linux/x86_64)`
Binary compiler: `cc (GCC) 16.2.1 20260810`
Host compiler: `cc (GCC) 16.2.1 20260810`

| grid | operation | C median (ms) | NumPy median (ms) | speedup (median of paired ratios) | ratio range | max abs difference |
|---|---|---|---|---|---|---|
| 129x129 | `laplacian_2d` | 0.078 | 0.183 | 3.1× | 0.7–3.8× | 0.0e+00 |
| 129x129 | `heat_step_2d` | 0.904 | 6.947 | 7.7× | 7.3–9.0× | 0.0e+00 |
| 129x129 | `jacobi_2d` | 3.190 | 23.337 | 7.4× | 6.9–8.1× | 0.0e+00 |
| 513x513 | `laplacian_2d` | 0.888 | 4.778 | 5.6× | 5.3–18.0× | 0.0e+00 |
| 513x513 | `heat_step_2d` | 20.170 | 246.330 | 12.3× | 11.7–13.3× | 0.0e+00 |
| 513x513 | `jacobi_2d` | 80.012 | 949.894 | 11.8× | 10.5–12.7× | 0.0e+00 |

11 pairs per row, the two backends timed back to back and the order alternated, on the kernels as written — the heat and Jacobi rows carry 50 and 200 steps respectively. The speedup is the median of the per-pair ratios and the range is the smallest and largest of those same ratios: on a host that is also running other work the range is wide for both backends, and a paired ratio is the only comparison that survives it. The difference column is the two backends' agreement, so a fast row that disagreed would be visible rather than reported as a win.
