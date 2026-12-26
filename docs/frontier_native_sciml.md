# Frontier ecosystem comparison: optional native SciML

This review used the following exact upstream source revisions, without copying their implementation:
* [DimensionLab frontier-jax](https://github.com/DimensionLab/frontier-jax/tree/54e14a59166c37baef74ed64794563c197b4be22) — 54e14a59166c37baef74ed64794563c197b4be22.
* [DimensionLab frontier-julia](https://github.com/DimensionLab/frontier-julia/tree/272d7e7fbc5cdfd838fa621a83e71bdf59015d58) — 272d7e7fbc5cdfd838fa621a83e71bdf59015d58.

The upstream projects are Apache-2.0. PINNeAPPle uses independent native package APIs, not the Frontier runtime. The comparison below distinguishes existing capabilities from new native research models and candidates.

| Upstream package | Status in PINNeAPPle |
|---|---|
| Exponax | Existing JAX scientific bridge for periodic vorticity. |
| JaxSSO | Existing differentiable structural bridge. |
| PDEquinox (MIT, [official source/API](https://github.com/Ceyron/pdequinox)) | New native ClassicFNO for uniform periodic Cartesian fields. |
| Jinns (Apache-2.0, [official source/API](https://gitlab.com/mia_jinns/jinns)) | New native PINN_MLP steady scalar Poisson reference. |
| XLB ([Apache-2.0](https://github.com/Autodesk/XLB/blob/main/LICENSE)) | Candidate. Needs native lattice-Boltzmann mass/momentum, no-slip wall and convergence qualification before exposure. |
| Tatva ([LGPL-3.0-or-later](https://github.com/smec-ethz/tatva)) | Candidate; commercial distribution compliance and native solid-mechanics regression remain pending. Existing FluxFEM and JaxSSO cover bounded solid examples; no redundant mock. |
| WaterLily | Existing direct native flow adapter. |
| NeuralPDE.jl ([MIT](https://github.com/SciML/NeuralPDE.jl/blob/master/LICENSE.md)) | Candidate for PINNs, fixed civil benchmark and audited project required. |
| NeuralOperators.jl ([MIT](https://github.com/SciML/NeuralOperators.jl/blob/main/LICENSE)) | Candidate for FNO/DeepONet; requires native split/shape regression. |
| Lux.jl ([MIT](https://github.com/LuxDL/Lux.jl)) | New native Julia affine baseline with QR fitting and Lux.Dense inference. |
| DiffEqFlux.jl ([MIT](https://github.com/SciML/DiffEqFlux.jl)) | Candidate for differentiable ODE inference; verify project and provenance before exposing. |

Gridap and NetworkDynamics are also already available as direct Julia packages; PhiFlow, FluxFEM, JAX-MD, JAX-SPH and Diffrax/Optimistix are complementary existing native integrations.

## Native JAX

In a separate Python environment that already has PINNeAPPle installed, install the explicitly tested package versions:

```sh
python -m pip install 'jax[cpu]==0.12.2' equinox==0.13.8 optax==0.2.9 pdequinox==0.1.2 jinns==1.10.2
python -m pytest -q -s tests/test_frontier_native_sciml.py
```

Do not upgrade an existing Exponax/JAX bridge's tested runtime blindly. These two adapters reject unvalidated versions. The optional modules are loaded only on invocation, and missing runtimes fail explicitly. No package is installed automatically.

```python
from pinneapple_simulation.external_solvers.jax_sciml import (
    fit_pdequinox_fno, fit_jinns_poisson,
)
import numpy as np

# Independently manufactured periodic diffusion trajectories. Dimensionless.
s = np.linspace(0, 2*np.pi, 16, endpoint=False)
a = np.linspace(-1, 1, 16)
x = a[:,None,None] * np.sin(s)[None,None,:]
y = np.exp(-0.1) * x
train, held = np.arange(0,16,2), np.arange(1,16,2)
fno = fit_pdequinox_fno(
    x[train], y[train], x[held], y[held],
    train_ids=[str(i) for i in train],
    holdout_ids=[str(i) for i in held],
    steps=200,
)
prediction = fno.predict(x[held])

# -u'' = 2, u(0)=u(1)=0; no training labels.
report = fit_jinns_poisson(lambda x: 2., steps=1000)
```

The FNO accepts channel-first batches (1–3 spatial dimensions, uniform Cartesian periodic grid); callers must provide admitted physical data and independent physical-group labels, not cell-level ids. The wrapper checks groups and exact duplicate inputs across the holdout and training sets; normalization uses train only. A holdout is evaluated once, never used for optimization. This is not an automatic leak audit for near-duplicate geometry, nor a solver. For operational use, persist geometry/field units, coordinate/mesh provenance, and train/locked split records, and apply VeriPhysics/UQ separately. Native model weights can be written with `fno.save_weights(path)`; save the model architecture, scaling values and version metadata with weights. Native Jinns model/parameter objects are returned to enable caller-side serialization and further verification.

### Actual native CPU regression on the stated versions

* PDEquinox: 8 train groups, 8 held-out groups; 200 optimizer steps; held-out RMSE 0.0039772; train-mean baseline RMSE 0.393255. This is interpolation in a simple periodic Fourier mode, not an industrial CFD accuracy estimate.
* Jinns: 1000 optimizer steps, train residual MSE 0.0000167798; independent grid max absolute residual 0.0146937, hard boundary error zero. Analytical displacement-like dimensionless Poisson error was below the predeclared absolute 0.01 criterion.
* Public Python import/regression suite: 3 passes using the native libraries, no mocks.

No physical experiment or industrial qualification is claimed; these are numerical research demonstrations. Do not confuse neural surrogates with a verified high-fidelity solver. No Frontier runtime dependency, no vendored third-party code.

## Native Julia Lux baseline

An explicit separate Julia 1.10.10 project is required; the Python adapter never
installs it automatically. Create a directory, copy the shipped
`src/pinneapple_simulation/julia/LuxProject.toml` into its `Project.toml`, and run:

```sh
julia --project=/path/to/lux-env -e 'using Pkg; Pkg.instantiate()'
PINNEAPPLE_TEST_LUX_PROJECT=/path/to/lux-env python -m pytest -q -s tests/test_frontier_lux_affine.py
```

```python
from pinneapple_simulation.julia.lux_linear import fit_lux_affine
import numpy as np
x = np.array([[.01],[.02],[.03],[.04]])
h = np.array([[.015],[.025],[.035]])
result = fit_lux_affine(
    '/path/to/lux-env', x, 200*x, h, 200*h,
    train_ids=list('abcd'), holdout_ids=list('efg'),
)
```

The script receives only numerical arrays in a private temporary directory and
calls native Julia QR fitting and Lux.Dense evaluation. It rejects rank-deficient
designs, group leakage, nonfinite data, wrong runtime/package versions, and
missing executables/projects. There is no fallback to Python. The coefficients
are portable numerical weights and bias, not a deep model or a full FEM solver.
This is an engineering-first affine baseline, suitable for comparison to
more complex surrogates when a relationship is expected to be linear.

Measured on Julia 1.10.10 and Lux 1.4.2: four independent training strains,
three held-out strains for dimensionless Hooke law, training RMSE
1.17495e-15, held-out RMSE 8.88178e-16, training-mean baseline RMSE
1.63299. Two public entrypoint tests passed, including the missing-runtime
failure. Julia package precompilation was included in the 85.53-second
first-run suite; it is not an inference performance benchmark.

This does not yet provide NeuralPDE, NeuralOperators or DiffEqFlux. Treat these
as future native projects requiring their own pinned dependency, analytical
reference, shape/split contract, and experimental qualification where relevant.
