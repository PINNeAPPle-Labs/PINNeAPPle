# Computable answers and colliding plane waves

On the experimental branch, use a notebook cell to display an answer or
serialize it as JSON. No remote service or credentials are needed.

```python
import pinneapple as pp

answer = pp.ask("resolva x^2 = 4")
print(answer["result"])
pp.ask("colisão de ondas 0.2 0.3")
```

| Commands | Input |
|---|---|
| solve, resolva, resolver | One polynomial equality in x through degree four, real roots |
| derivative, differentiate, derivada, derive | Polynomial expressions plus sin, sen and cos |
| integral, integrate, integre | Indefinite polynomial integral with C |
| wave collision, colisão de ondas, khan-penrose | Two dimensionless, nonnegative decimal coordinates separated by spaces |

Use explicit multiplication, integer coefficients or ratios, and simple powers
0 through 8. Examples include `derive sin(x^2)` and `integral de 3*x^2`.
The symbolic chart samples the input (left minus right for equations).
The wave chart samples the line from the origin to the requested point.
This is a limited local grammar for trusted notebook users. Do not expose
unbounded symbolic computation as a public endpoint.

## Reproduce the polarization benchmark

```python
import numpy as np
from pinneapple_analysis.colliding_waves import fit_polarization, march, polarization

net = fit_polarization(seed=42)
for n in (16, 32, 64):
    grid, numerical = march(0.5, n)
    u, v = grid[:, None], grid[None, :]
    exact = polarization(u, v)
    print(n, np.max(abs(numerical-exact)), np.max(abs(net(u,v)-exact)))
```

The reduced equation uses D = 1 − u² − v² and D V_uv = u V_v + v V_u.
The network fixes the incoming data with 2 atanh(u) + 2 atanh(v) and
multiplies its correction by uv. It fits 64 output weights on 256 cell
centers using the PDE residual. The finest evaluation grid excludes all
training pairs **only if** overlapping points are explicitly removed.
For an independent evaluation use a shifted grid, as in the tests.

The reference follows [equation 3](https://doi.org/10.1088/2399-6528/aaaa7f).
The square stays away from D = 0. This does not reconstruct all metric
components or establish anything about cosmic censorship.
