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

## Studio and physics queries

Run `pinneapple studio` from the checkout. Open
[Ask](http://127.0.0.1:8765/api/studio/ask) on the default local port.
After rebuilding the Flow Studio frontend, the Ask link appears when the
Studio router is mounted. Existing server login and same-origin rules apply.
Each POST to `/api/studio/ask` accepts a JSON object with one string field
`query` (up to 160 characters). Poll `/api/studio/jobs/{job_id}` for the
result. Calculation jobs have a 30 second limit. Job inputs and results
are stored in the Studio queue. Use trusted local data only.

- `pêndulo 1 m a 60 graus` or `pendulum 100 cm at 60 deg` computes the
  full period for release from rest without drag. The graph shows two
  cycles using Jacobi elliptic functions with standard gravity.
- `luz radial 4M até 14M` or `radial light 4M to 14M` integrates an
  outgoing null geodesic. Both radii are in gravitational radii GM/c².
  The result is Schwarzschild coordinate time in GM/c³, distinct from
  the proper time measured by a local clock.
- `compare ondas` or `compare waves` runs both reduced solvers.
  Metrics cover the same 63 × 63 shifted points on the square, given by
  (i + 0.37)/126 on each axis, i = 0,…,62. The plot shows diagonal
  absolute errors. The finite difference result includes bilinear
  interpolation from a 64-cell grid. The network uses 64 random features
  and 16 × 16 collocation centers. This compares two configurations,
  without controlling for compute cost or variability across seeds.

## Measurements, matrices and scalar initial value problems

| Query | Meaning |
|---|---|
| `converta 2,5 MPa para bar` | 25 bar. Prefix case matters. Leave spaces around the value and units. |
| `convert 25 °C to K` | Absolute temperature, not a temperature difference. |
| `constante G` | SI value, standard uncertainty and SciPy version. |
| `det [[2,1],[1,2]]` | Exact determinant of an integer matrix. |
| `inversa [[2,1],[1,2]]` | Rational inverse of a nonsingular matrix. |
| `autovalores [[2,1],[1,2]]` | Exact roots with multiplicity, including complex values. |
| `EDO dx/dt=x*(1-x); x(0)=0.1; t=10` | Final state and 101 samples of the logistic trajectory. |

Unit conversions use `pinneapple_data.physical_units` with single-token units.
Constants are case-sensitive: c, G, h, hbar, k_B, N_A, e, m_e, m_p, alpha,
epsilon_0, mu_0. The reported uncertainty is the one in the installed SciPy table.
Use JSON square matrices of size 1–4, integer entries up to 10000 in absolute
value. English aliases include determinant, inverse and eigenvalues.

ODE/EDO accepts a scalar autonomous polynomial in x through degree four.
Use a decimal point, |x(0)| < 10000, coefficients of magnitude at most
1000 and a final time in [1e-6, 100]. DOP853 uses rtol=1e-9 and atol=1e-11.
The evaluation budget is 20000. A failed integration does not establish
a singularity. Hover over the Studio chart to read the nearest sampled point.

## Coupled dynamics, heat flow and two-level quantum dynamics

These examples work in the Studio Ask panel and in Python. Times are positive.
Each response contains a plot and numerical checks with explicit limits.

- `sistema [[0,1],[-1,0]]; x0=[1,0]; t=6.28` or the English prefix
  `system` solves x' = Ax for a real constant 2×2 matrix. The two plotted
  states are checked against the matrix exponential at 101 samples.
  Use 1e-6 ≤ t ≤ 100, max |Aij| ≤ 1000, max |x0| ≤ 10000 and t‖A‖∞ ≤ 40.
- `calor alpha=0.01 t=1` or `heat alpha=0.01 t=1` returns centerline
  temperature excess in kelvin and a profile on a one-meter rod with zero
  boundary excess. Alpha is diffusivity in m²/s and time is in seconds.
  The two-mode initial profile appears in the answer. The solver evolves
  the discrete Laplacian by sine transform and compares with continuous
  mode decay on 32, 64 and 128 cells. The absolute tolerance applies to
  the finest grid only. Use 1e-10 ≤ alpha ≤ 1, 1e-6 ≤ t ≤ 1e8 and
  1e-8 ≤ alpha t ≤ 2 in these units.
- `rabi omega=2 delta=0 t=1.570796` evolves a closed two-level system
  from state zero, with constant coupling and detuning in rad/s. The
  final excited-state probability is checked against the Rabi formula.
  The total population must remain one within 1e-8. Use frequencies
  up to 1e6 in magnitude, nonnegative omega, 1e-9 ≤ t ≤ 1e4 seconds
  and 0 < t hypot(omega, delta) ≤ 40.

To record a separate numerical evidence entry, rerun the benchmark:

```python
from pinneapple_veriphysics.critical_events import record_dynamics
from pinneapple_veriphysics.ledger import EvidenceLedger

ledger = EvidenceLedger()
entry = record_dynamics(ledger, "heat alpha=0.01 t=1")
print(entry.valid, entry.passed)
```

PASS covers only the sampled numerical comparisons. It confers no
experimental validation or engineering authorization.

## Field benchmarks

Use the following commands in Ask or with `record_dynamics`. These
are fixed initial-value experiments. The chart compares numerical and
analytical values at the requested time.

| Query | Scalar result | Reference |
|---|---|---|
| `onda 1d c=1 t=0.25` | Normalized displacement at the midpoint | Fundamental standing wave on a fixed unit string |
| `wave 2d c=1 t=0.25` | Normalized displacement at the center | Product sine mode on a square membrane |
| `Schrödinger t=0.1` | Mean position in a unit infinite well | Equal mixture of amplitudes of the first two stationary states, initially in phase |
| `burgers nu=0.1 t=1` | Maximum sampled absolute velocity | Cole–Hopf solution with positive potential 1 + 0.5 exp(−νt) cos(x) |

Wave speed c is in m/s, time in seconds. The initial velocity is zero.
Use 1e-4 ≤ c ≤ 1e4, 0 < t ≤ 1e4 and 1e-6 ≤ ct ≤ 4. Each side has 128
cells. The 2D chart is a central cut. The JSON field is indexed [y][x]
with increasing coordinates. The Studio map places the origin at bottom left.
Wave and quantum runs use centered finite differences in space and exact
evolution of the discrete sine modes. For the quantum run use ℏ=m=L=1,
256 cells, 0 < t ≤ 2. The error check compares complex amplitudes.

The nondimensional periodic viscous Burgers solver uses 128 nodes, centered
conservative fluxes and second-order explicit time stepping. Use 0.01 ≤ ν ≤ 0.5
and 0 < t ≤ 2. This smooth benchmark does not resolve inviscid shocks.

## Nonlinear dynamics and bifurcations

- `lorenz rho=28 t=60`: x′=10(y−x), y′=x(ρ−z)−y, z′=xy−8z/3. Use 0 ≤ ρ ≤ 40.
- `Rössler c=5.7 t=60`: x′=−y−z, y′=x+0.2y, z′=0.2+z(x−c). Use 4 ≤ c ≤ 8.
- `bifurcação logística` or `logistic bifurcation`: iterate x → rx(1−x)
  for 601 rates from 2.5 through 4. Discard 1000 iterates and plot 64
  per rate. The two-cycle at 3.2 is a regression test. A single seed,
  finite transient and floating-point rounding can hide other behavior.

Both flows start at (1,1,1). After 30 transient units the plotted time
restarts at zero. Choose 10 ≤ t ≤ 120 for the measurement window. Drag
the Studio projection to rotate the trajectory. Use Restore view
(Restaurar vista) to return to the default orientation.

DOP853 integrates the state, tangent frame and divergence. QR steps
at intervals ≤ 0.25 give running log growth rates in qr_history.
The result is the largest QR estimate over this finite window. The
check compares the sum to the time-averaged divergence within 1e-6.
A pass checks volume contraction consistency only. Repeat with longer
windows before interpreting signs near zero. A positive estimate
alone does not prove chaos or convergence.

## CPU learning experiments

These commands work with Ask and the optional VeriPhysics
`record_dynamics` adapter. Their checks apply to the stated experiments only.

### Modal heat PINN

`pinn calor alpha=0.01 t=1` or `pinn heat alpha=0.01 t=1` uses the two-mode
unit rod of the heat benchmark. The sine basis already contains the exact
spatial modes. A fixed 48-unit tanh layer (seed 42) maps normalized time
s = t/T to two amplitudes. Only the output weights are learned. A linear
least-squares solve fits the modal heat residual at 96 midpoint times,
without interior temperature labels. Initial amplitudes and zero boundaries
are imposed by construction. Use 1e-8 ≤ alpha ≤ 1, 1e-6 ≤ T ≤ 1e6 and
1e-5 ≤ alpha T ≤ 0.1, in SI units.

The plot compares the final profile with 128-cell finite differences.
The exact solution is evaluated separately on 65 × 129 points. This is a
specialized basis comparison without a matched compute budget. The JSON
model is specific to the requested alpha and T. Replay it with NumPy:

```python
import numpy as np
import pinneapple as pp

m = pp.ask("pinn heat alpha=0.01 t=1")["model"]
s = 0.5
a = m["initial"] + s * np.tanh(s * np.array(m["w"]) + m["bias"]) @ m["output"]
profile = a @ np.sin(np.pi * np.outer(m["modes"], np.linspace(0, 1, 129)))
```

### Estimate diffusivity from readings

`difusividade dt=1 [10,9.06,8.21,7.44,6.74]` (English prefix
`diffusivity`) assumes **only the first sine mode** in a 1 m rod with
zero excess at the ends. Do not feed it the two-mode experiment above.
Enter 4–24 positive midpoint excess temperatures in K as a JSON array,
equally spaced by dt seconds. The example readings are synthetic. Linear
regression of log temperature excludes the last reading. Fit and holdout
relative errors above 5% trigger REVIEW. The returned estimate is in m²/s.
This is a model-dependent fit without a measurement uncertainty estimate.

### Sparse equation discovery

`sindy logística` or `sindy logistic` uses the library's discover_ode on
301 synthetic noiseless samples over [0, 6] with x(0)=0.1, a quadratic
library, seven-point derivative window and 24 bootstrap fits. The learned
coefficients drive a new integration starting at 0.25. The plot compares
this independent trajectory with the exact logistic solution. The check
does not assess robustness on noisy experimental data.

### Train both network layers

Use `pinn completa calor alpha=0.01 t=1` or `pinn full heat alpha=0.01 t=1`
for a 10-unit hidden layer with trainable slopes, biases and both output
columns. The same two spatial sine modes and exact initial conditions
remain fixed. SciPy Levenberg–Marquardt uses the analytic parameter
Jacobian of the residual at 96 times. The export includes training
RMS, weight changes and termination status. Status zero means the
1500-evaluation budget was exhausted, even if the independent numerical
checks passed. Replay with the same formula as the fixed-feature model.

### Fit a scalar ODE from CSV

In Studio open **Descobrir equação de um CSV**, select a UTF-8 file and
choose **Ajustar equação**. Studio persists submitted text and results in
the job queue. For local in-memory fitting, use Python:

```python
import numpy as np
import pinneapple as pp

times = np.linspace(0, 6, 301)
csv_text = "t,x\n" + "".join(f"{t},{1/(1+9*np.exp(-t))}\n" for t in times)
answer = pp.ask("sindy csv", csv_text=csv_text)
print(answer["result"], answer["numerical_status"])
```

Use a comma delimiter, decimal points, header t,x and 100–1000 finite
uniformly spaced observations (64 KiB maximum). Time must increase.
The first 80% (rounded down) feed discovery including smoothing and model
selection. The last training state seeds a free rollout over the remainder.
The graph compares predictions with the withheld observations. REVIEW
indicates normalized RMSE above 5% of training range or a selected term
appearing in fewer than 80% of 24 bootstrap refits. This scalar autonomous
quadratic library cannot identify hidden variables or external forcing.

### Coupled CSVs and field identification

The same `pp.ask("sindy csv", csv_text=text)` accepts these additional
UTF-8 layouts within the 64 KiB total. Studio provides two synthetic
downloads in the CSV panel. The queue retains uploaded data.

- Use `t,x,y` or `t,x,y,z` for 100–1000 uniform times. Each state must
  vary in training. SINDy fits a joint autonomous quadratic library
  including cross terms. The last training vector initializes a single
  coupled rollout. Select a variable to compare predicted and observed
  samples, or inspect every channel in `series`. Each channel must meet
  the 5% range-normalized error criterion. The oscillator example uses
  x = cos(t), y = −sin(t). Predictions on one orbit alone cannot
  establish uniqueness of the learned equations.
- For one scalar spatial field, use `t` followed by 33–81 increasing
  numeric spatial coordinates as column headers. Each of 50–160 rows
  contains a time and a complete profile. Both axes must be uniform.
  The endpoints must remain fixed. Supply smooth, low-noise data in
  consistent units. PDE-FIND considers only a constant source, advection
  and diffusion. Negative diffusion is rejected. No smoothing is applied.
  The outer time split excludes the last 20% before all fitting and
  internal checks. A matrix exponential advances the identified equation
  from the last training profile with frozen boundary data. The final
  profile appears on the chart and `forecast` contains every test profile.
  REVIEW flags failed internal checks, RMSE above 5% of the training
  range or RMSE exceeding half the frozen-profile baseline error.

The synthetic diffusion download combines three sine modes with diffusivity
0.03. On the 49-position, 65-time example, the strong form estimated
0.03024. The weak form selected an additional constant term. This warrants
REVIEW even with low prediction error. Inspect `weak_equation` and
`failed_checks` before interpreting coefficients.
