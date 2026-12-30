# Native backend vs the NumPy reference

Machine: Linux-7.3.11-arch1-2-x86_64-with-glibc2.44 · 13th Gen Intel(R) Core(TM) i7-13650HX · Python 3.14.10 · NumPy 2.5.5

Library: `~/.cache/pinneapple/native/00443bf8b1ac47dd/libpinneapple_native.so`
Build: `cc -O3 -fPIC -shared -std=c11 -fno-fast-math -Wall -Wextra (linux/x86_64)`
Compiler: `cc (GCC) 16.2.1 20260810`

| grid | operation | C median (ms) | NumPy median (ms) | speedup (median of paired ratios) | ratio range | max abs difference |
|---|---|---|---|---|---|---|
| 129x129 | `laplacian_2d` | 0.023 | 0.057 | 2.5× | 1.1–3.1× | 0.0e+00 |
| 129x129 | `heat_step_2d` | 0.542 | 4.351 | 8.1× | 7.6–8.4× | 0.0e+00 |
| 129x129 | `jacobi_2d` | 1.966 | 14.319 | 7.3× | 7.2–7.4× | 0.0e+00 |
| 513x513 | `laplacian_2d` | 0.200 | 2.692 | 12.9× | 4.2–16.3× | 0.0e+00 |
| 513x513 | `heat_step_2d` | 12.091 | 146.187 | 12.2× | 11.0–15.0× | 0.0e+00 |
| 513x513 | `jacobi_2d` | 53.045 | 362.935 | 6.9× | 6.2–7.6× | 0.0e+00 |

11 pairs per row, the two backends timed back to back and the order alternated, on the kernels as written — the heat and Jacobi rows carry 50 and 200 steps respectively. The speedup is the median of the per-pair ratios and the range is the smallest and largest of those same ratios: on a host that is also running other work the range is wide for both backends, and a paired ratio is the only comparison that survives it. The difference column is the two backends' agreement, so a fast row that disagreed would be visible rather than reported as a win.
