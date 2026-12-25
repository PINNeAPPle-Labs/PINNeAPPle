# Native differentiable JAX solver adapters

Optional real numerical libraries, not Arena hard-coded demos and not a backend substitution.
Diffrax solves general caller-defined **ODEs**; Optimistix performs local root/equilibrium and nonlinear least-squares solutions. Inputs/outputs are native JAX PyTrees. All native status and statistics are retained. No global JAX precision setting changed, no implicit fallback, neural model, external device or experimental validation.

Upstream: [Diffrax](https://github.com/patrick-kidger/diffrax) (Apache-2.0), [Optimistix](https://github.com/patrick-kidger/optimistix) (Apache-2.0). Public APIs: [Diffrax diffeqsolve](https://docs.kidger.site/diffrax/api/diffeqsolve/), [Optimistix root_find](https://docs.kidger.site/optimistix/api/root_find/), [least_squares](https://docs.kidger.site/optimistix/api/least_squares/). No upstream source vendored. Tested CPU JAX/JAXlib 0.8.2, Diffrax 0.7.2, Optimistix 0.1.0, Equinox 0.13.2, Lineax 0.1.0, Python 3.12. Install separately from the project's core dependencies to avoid conflicting accelerator stacks.

```bash
python -m pip install -r examples/jax_native_solvers/requirements.txt
# PINNeAPPle core dependencies must already be installed.
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python examples/jax_native_solvers/run.py --out numerical_evidence
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true pytest -q tests/test_native_jax_solvers.py
```

```python
import jax
import jax.numpy as jnp
from pinneapple_tools.compute_backends.jax_solvers import (
    ODEConfig, RootConfig, LeastSquaresConfig, solve_ode, solve_root,
    solve_least_squares, export_ode,
)
jax.config.update("jax_enable_x64", True)  # caller opts in; module does not mutate config
cfg = ODEConfig(rtol=1e-8, atol=1e-10)
def terminal(rate):
    sol = solve_ode(lambda t,y,k: -k*y, jnp.array(1.), rate,
                    t0=0., t1=1., save_times=jnp.linspace(0,1,11), config=cfg)
    return sol.ys[-1]
value = jax.jit(terminal)(jnp.array(.5))
gradient = jax.grad(terminal)(jnp.array(.5))
root = solve_root(lambda x,p: x*x-p, jnp.array(1.), jnp.array(2.))
# residual can be overdetermined: nonzero optimum residual is legitimate.
A = jnp.array([[1.,0.],[1.,1.],[1.,2.]])
b = jnp.array([1.,2.,4.])
fit = solve_least_squares(lambda theta,args: args[0]@theta-args[1],
                         jnp.zeros(2),(A,b))
```

Native `Solution` objects are returned unchanged. Close over static config when using JIT. Solver methods: Tsit5, Dopri5, Dopri8 and Kvaerno5; explicit adaptive PID tolerances and save vector, optional native dense evaluation. Checkpoint adjoint (reverse), ForwardMode (JVP), or DirectAdjoint; the caller is responsible for precision and well-conditioned math. Root Newton/Chord and least-squares LM/GaussNewton use native implicit adjoint. A returned success flag is not proof of uniqueness or accuracy. Independently assess residuals, gradients and identifiability for each application. Native failures raise by default; `throw=False` supports explicit inspection, and host-side NPZ/JSON exports reject non-success/NaN/shape mismatch and refuse overwrite. Exported tree paths/shape/dtype are for numeric inspection, not executable PyTree reconstruction; native config supplied at export is a caller declaration.

The existing Arena `infer_diffrax` remains a single benchmark demonstration and is not reimplemented or changed. No core dependencies modified; no SDE/CDE/DAE/event or GPU validation claim. Pure mathematical decay/exchange, scalar stiff control, nonlinear root and overdetermined least-squares evidence only. No operational, physical or medical claims.
