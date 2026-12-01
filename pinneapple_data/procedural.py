"""Periodic PDE datasets generated on demand, with the difficulty of the task as a parameter.

Benchmarks that ship their data as files (The Well, PDEBench) settle the resolution, the coefficient and the split
before anyone trains on them, and a 15 TB download is a workflow of its own. APEBench (Kohl et al., "APEBench: A
Benchmark for Autoregressive Neural Emulators of PDEs") makes the opposite trade: the data are produced by a spectral
reference solver from seeded random initial conditions, so a scenario at any resolution, coefficient or time step is a
function call, and the interesting axis -- how hard the problem is -- becomes a number instead of a choice of file.

That difficulty is a *normalised* coefficient. For a term of order ``j`` with coefficient ``a_j`` on a periodic box of
side ``L`` resolved by ``N`` points in ``D`` dimensions, stepping with ``dt``,

    gamma_j = alpha_j N^j 2^(j-1) D,     alpha_j = a_j dt / L^j

so ``gamma_j`` is the coefficient in the units the solver actually sees: the largest wavenumber is ``~N/L``,
``2^(j-1)`` counts the modes a real, symmetric term spreads over and ``D`` the dimensions. Two runs with the same
``gamma_j`` are the same problem at different resolutions, which is what makes a difficulty reportable.
:func:`extract_normalized_coefficients_from_difficulty` inverts the relation, as Exponax's function of that name does.

Why the solver is the one already in the repository: :class:`~pinneapple_simulation.numerical_solvers.etdrk4.ETDRK4`
integrates the stiff linear part exactly and is limited by the nonlinearity rather than by ``max|L|``, which is what a
diffusion or hyperdiffusion term needs, and it is already cross-validated against Exponax to round-off on
Kuramoto-Sivashinsky (``tests/test_rea_harvest_numerics.py``). Every scenario here is semilinear with a diagonal
Fourier-space linear part, so each one is a choice of ``L`` and of the nonlinear term -- and the linear scenarios come
out exact: for advection and diffusion ETDRK4 *is* ``exp(L t)``, and the tests check every generated dataset against
the closed-form Fourier solution to 1e-10, in one, two and three dimensions.

What the tests do not do: they do not compare against Exponax trajectories. The cross-check against a second solver is
the one that already exists, on the integrator; comparing datasets would put JAX in the way of the data path.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as _dc_field

import numpy as np

from pinneapple_core.errors import BadValue
from pinneapple_simulation.numerical_solvers.etdrk4 import ETDRK4

__all__ = [
    "Scenario",
    "SCENARIOS",
    "ProceduralDataset",
    "generate",
    "extract_normalized_coefficients_from_difficulty",
    "difficulty_from_coefficients",
    "rollout_metrics",
    "persistence_rollout",
]


# --------------------------------------------------------------------------- the difficulty parameterisation
def extract_normalized_coefficients_from_difficulty(difficulty: float | Sequence[float], *, n: int, length: float,
                                                    dt: float, dim: int,
                                                    orders: Sequence[int] | None = None) -> np.ndarray:
    """The physical coefficients ``a_j`` behind normalised difficulties ``gamma_j``.

    ``gamma_j = a_j dt (N / L)^j 2^(j-1) D`` (see the module docstring), so ``a_j = gamma_j (L / N)^j / (dt 2^(j-1)
    D)``. ``orders`` says which term each entry of ``difficulty`` refers to and defaults to ``1, 2, ...``, the order
    APEBench uses for its vectors.
    """
    gamma = np.atleast_1d(np.asarray(difficulty, dtype=float))
    j = np.arange(1, gamma.size + 1) if orders is None else np.asarray(orders, dtype=float)
    if j.shape != gamma.shape:
        raise BadValue(f"{gamma.size} difficulties but {j.size} orders",
                       fix="pass one order per difficulty, e.g. orders=(1, 2) for advection + diffusion")
    if np.any(j < 1):
        raise BadValue("orders start at 1: the 2^(j-1) normalisation is not defined for a constant term",
                       fix="give the order of each term (1 for advection, 2 for diffusion, 4 for hyperdiffusion)")
    if n < 2 or length <= 0 or dt <= 0 or dim < 1:
        raise BadValue(f"n={n}, L={length}, dt={dt}, dim={dim} cannot define a difficulty",
                       fix="all of them have to be positive, and n at least 2")
    return gamma * (length / n) ** j / (dt * 2.0 ** (j - 1) * dim)


def difficulty_from_coefficients(coefficients: float | Sequence[float], *, n: int, length: float, dt: float,
                                 dim: int, orders: Sequence[int] | None = None) -> np.ndarray:
    """The normalised difficulty ``gamma_j = a_j dt (N / L)^j 2^(j-1) D`` of physical coefficients.

    The inverse of :func:`extract_normalized_coefficients_from_difficulty`; the round trip is exact to round-off.
    """
    a = np.atleast_1d(np.asarray(coefficients, dtype=float))
    j = np.arange(1, a.size + 1) if orders is None else np.asarray(orders, dtype=float)
    if j.shape != a.shape:
        raise BadValue(f"{a.size} coefficients but {j.size} orders", fix="pass one order per coefficient")
    if np.any(j < 1):
        raise BadValue("orders start at 1", fix="give the order of each term")
    if n < 2 or length <= 0 or dt <= 0 or dim < 1:
        raise BadValue(f"n={n}, L={length}, dt={dt}, dim={dim} cannot define a difficulty",
                       fix="all of them have to be positive, and n at least 2")
    return a * dt * (n / length) ** j * 2.0 ** (j - 1) * dim


# --------------------------------------------------------------------------- grids
def _wavenumbers(shape: tuple[int, ...], length: float) -> list[np.ndarray]:
    """Angular wavenumbers of the periodic grid, in ``np.fft.rfftn`` order (real transform on the last axis)."""
    ks = [2 * np.pi * np.fft.fftfreq(n, length / n) for n in shape[:-1]]
    ks.append(2 * np.pi * np.fft.rfftfreq(shape[-1], length / shape[-1]))
    return np.meshgrid(*ks, indexing="ij", sparse=True)


def _dealias(shape: tuple[int, ...]) -> np.ndarray:
    """The 2/3 mask in ``rfftn`` order -- the convention the repository's Kuramoto-Sivashinsky solver uses."""
    last = len(shape) - 1
    mask = np.ones(shape[:-1] + (shape[-1] // 2 + 1,))
    for axis, n in enumerate(shape):
        m = np.fft.fftfreq(n) * n
        if axis == last:
            m = m[: n // 2 + 1]
        keep = (np.abs(m) < int((2 / 3) * (n // 2))).astype(float)
        mask = mask * keep.reshape([-1 if i == axis else 1 for i in range(last + 1)])
    return mask


def _random_initial_condition(rng: np.random.Generator, shape: Sequence[int], length: float, *,
                              modes: int, amplitude: float) -> np.ndarray:
    """A smooth, seeded, band-limited state: a sum of ``modes`` random plane waves with random phase.

    Built in physical space from integer wavenumbers, so it is periodic by construction and real without a
    Hermitian-symmetry correction, and the same seed always gives the same field.
    """
    x = [length * np.arange(n) / n for n in shape]
    grids = np.meshgrid(*x, indexing="ij", sparse=True)
    band = max(2, min(shape) // 8)
    u = np.zeros(tuple(shape))
    for _ in range(modes):
        m = rng.integers(1, band + 1, size=len(shape))
        phase = rng.uniform(0.0, 2 * np.pi)
        wave = np.zeros(tuple(shape))
        for g, mi in zip(grids, m, strict=True):
            wave = wave + mi * 2 * np.pi * g / length
        u += np.cos(wave + phase)
    return amplitude * u / modes


# --------------------------------------------------------------------------- scenarios
@dataclass(frozen=True)
class Scenario:
    """One periodic PDE: its equation, the dimensions it is defined in, and the numbers that make a default run.

    ``coefficients`` names the physical parameters ``difficulty`` may set, in order, with their term order ``j`` in
    ``orders``; a scenario with no normalisable coefficient leaves both empty and takes ``parameters=`` only.
    """

    name: str
    equation: str
    dims: tuple[int, ...]
    cite: str
    coefficients: tuple[str, ...]
    orders: tuple[int, ...]
    defaults: dict[str, float]
    length: float
    n: int
    dt: float
    steps: int
    components: int = 1
    channels: tuple[str, ...] = ("u",)


#: The scenarios, all on a periodic box of side ``length`` with ``n`` points per axis.
SCENARIOS: dict[str, Scenario] = {s.name: s for s in (
    Scenario("advection", "u_t + c u_x = 0", (1, 2, 3),
             "the linear advection equation along x; the transport a scheme is first measured against",
             ("c",), (1,), {"c": 1.0}, length=2 * np.pi, n=64, dt=0.01, steps=100),
    Scenario("diffusion", "u_t = nu lap(u)", (1, 2, 3),
             "the heat equation; the stiff linear term ETDRK4 integrates exactly",
             ("nu",), (2,), {"nu": 0.1}, length=2 * np.pi, n=64, dt=0.01, steps=100),
    Scenario("burgers", "u_t + u u_x = nu u_xx", (1, 2, 3),
             "viscous Burgers in conservative form; steep gradients form and the viscosity sets their width",
             ("nu",), (2,), {"nu": 0.05}, length=2 * np.pi, n=128, dt=1e-3, steps=500),
    Scenario("kdv", "u_t + u u_x + u_xxx = 0", (1,),
             "Korteweg-de Vries: solitons, and a dispersive linear part ETDRK4 keeps exact",
             (), (), {}, length=2 * np.pi, n=128, dt=1e-3, steps=500),
    Scenario("ks", "u_t + u u_x + u_xx + u_xxxx = 0", (1,),
             "Kuramoto-Sivashinsky in the Kassam-Trefethen setup; a chaotic attractor from a smooth start",
             (), (), {}, length=32 * np.pi, n=128, dt=0.25, steps=40),
    Scenario("gray_scott", "u_t = Du lap(u) - u v^2 + F (1 - u);  v_t = Dv lap(v) + u v^2 - (F + k) v", (1, 2),
             "Gray-Scott reaction-diffusion: spots, stripes and bubbles as F and k move",
             ("Du", "Dv"), (2, 2), {"Du": 2e-5, "Dv": 1e-5, "F": 0.04, "k": 0.06},
             length=2 * np.pi, n=64, dt=1.0, steps=100, components=2, channels=("u", "v")),
    Scenario("swift_hohenberg", "u_t = r u - (1 + lap)^2 u - u^3", (1, 2),
             "Swift-Hohenberg: a band of unstable wavenumbers and the stripes or hexagons that grow out of it",
             (), (), {"r": 0.3}, length=64.0, n=128, dt=0.1, steps=100),
)}


def _operator(name: str, k: list[np.ndarray], mask: np.ndarray, shape: tuple[int, ...],
              p: dict[str, float]) -> tuple[np.ndarray, Callable]:
    """``(L, N)`` of one scenario: ``L`` is the diagonal linear part in ``rfftn`` order, ``N(uh, t)`` the rest."""
    kx = k[0]
    k2 = sum(ki ** 2 for ki in k)
    rfftn = np.fft.rfftn

    def irfftn(uh: np.ndarray) -> np.ndarray:
        # the explicit s (and axes) is what makes an odd grid right, and NumPy 2 deprecated s without axes
        return np.fft.irfftn(uh, s=shape, axes=tuple(range(len(shape))))

    def nothing(uh: np.ndarray, t: float) -> np.ndarray:
        return np.zeros_like(uh)

    def conservative_burgers(uh: np.ndarray, t: float) -> np.ndarray:
        """``-(u^2 / 2)_x`` in conservative form: the term Burgers, KdV and KS differ only by their ``L``."""
        return -0.5j * kx * rfftn(irfftn(uh) ** 2) * mask

    if name == "advection":
        return -1j * p["c"] * kx, nothing
    if name == "diffusion":
        return -p["nu"] * k2, nothing
    if name == "burgers":
        return -p["nu"] * k2, conservative_burgers
    if name == "kdv":
        return 1j * kx ** 3, conservative_burgers
    if name == "ks":
        return kx ** 2 - kx ** 4, conservative_burgers
    if name == "swift_hohenberg":
        return p["r"] - (1.0 - k2) ** 2, lambda uh, t: -rfftn(irfftn(uh) ** 3) * mask
    if name == "gray_scott":
        def reaction(uh: np.ndarray, t: float) -> np.ndarray:
            u, v = irfftn(uh[0]), irfftn(uh[1])
            uvv = u * v * v
            return np.stack([rfftn(-uvv + p["F"] * (1.0 - u)), rfftn(uvv - (p["F"] + p["k"]) * v)])

        return np.stack([-p["Du"] * k2, -p["Dv"] * k2]), reaction
    raise BadValue(f"unknown scenario '{name}'", fix=f"known: {sorted(SCENARIOS)}")


@dataclass
class ProceduralDataset:
    """A generated scenario: ``fields`` is ``(S, T, C, *spatial)``, ``S`` seeded samples of one problem.

    ``parameters`` are the physical coefficients the run used and ``difficulty`` the normalised ones, so a dataset says
    how hard it is as well as what it is. ``coordinates`` holds the grid values of x, y and z -- only x in 1-D -- and
    the arrays index them in reverse, so the last axis is x, as in every dense-volume array in this repository.
    """

    name: str
    seed: int
    dt: float
    times: np.ndarray
    fields: np.ndarray
    channels: list[str]
    coordinates: list[np.ndarray]
    parameters: dict[str, float]
    equation: str
    difficulty: np.ndarray | None = None
    notes: list[str] = _dc_field(default_factory=list)

    @property
    def ndim(self) -> int:
        """Number of spatial axes."""
        return len(self.coordinates)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.fields.shape)

    def sample(self, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """``(frames, times)`` of one sample, shaped ``(T, C, *spatial)`` -- the dense-volume format."""
        return self.fields[index], self.times


def generate(name: str, *, seed: int = 0, dim: int | None = None, n: int | None = None,
             length: float | None = None, dt: float | None = None, steps: int | None = None,
             save_every: int = 1, n_samples: int = 1, modes: int = 3, amplitude: float = 1.0,
             parameters: dict[str, float] | None = None,
             difficulty: float | Sequence[float] | None = None) -> ProceduralDataset:
    """Generate a scenario from seeded random initial conditions.

    Every input is an argument, nothing is read from the environment or from disk, and the generator is consumed in a
    fixed order -- so ``generate`` with the same arguments returns the same dataset bit for bit. ``difficulty`` sets
    the scenario's tuneable coefficients through
    :func:`extract_normalized_coefficients_from_difficulty` (overriding ``parameters`` for those) and is recorded on
    the result, so a table of runs can be read by problem difficulty instead of by coefficient.
    """
    if name not in SCENARIOS:
        raise BadValue(f"unknown scenario '{name}'", fix=f"known: {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]
    dim = sc.dims[0] if dim is None else int(dim)
    if dim not in sc.dims:
        raise BadValue(f"'{name}' is defined in {list(sc.dims)}-D, not {dim}-D",
                       fix="pick one of those dimensions, or another scenario")
    n = sc.n if n is None else int(n)
    length = sc.length if length is None else float(length)
    dt = sc.dt if dt is None else float(dt)
    steps = sc.steps if steps is None else int(steps)
    if save_every < 1:
        raise BadValue("save_every must be at least 1", fix="1 saves every step")
    if n_samples < 1:
        raise BadValue("n_samples must be at least 1", fix="ask for one sample")

    p = dict(sc.defaults)
    p.update(parameters or {})
    gamma: np.ndarray | None = None
    if difficulty is not None:
        if not sc.coefficients:
            raise BadValue(f"'{name}' has no coefficient the difficulty formula normalises",
                           fix=f"set parameters= directly for this scenario: {sorted(p)}")
        values = extract_normalized_coefficients_from_difficulty(difficulty, n=n, length=length, dt=dt, dim=dim,
                                                                orders=sc.orders)
        p.update(dict(zip(sc.coefficients, (float(v) for v in values), strict=True)))
        gamma = difficulty_from_coefficients(values, n=n, length=length, dt=dt, dim=dim, orders=sc.orders)

    shape = (n,) * dim
    linear, nonlinear = _operator(name, _wavenumbers(shape, length), _dealias(shape), shape, p)
    scheme = ETDRK4(linear, nonlinear, dt=dt)
    rng = np.random.default_rng(seed)
    frames: list[np.ndarray] = []
    times = np.array([0.0])                                     # replaced by the solver's own time axis below
    for _ in range(n_samples):
        u0 = _random_initial_condition(rng, shape, length, modes=modes, amplitude=amplitude)
        u0_hat = np.fft.rfftn(u0)
        if sc.components > 1:
            # a second species from the same field: one perturbation, two reactants, as Gray-Scott needs
            u0_hat = np.stack([np.fft.rfftn(1.0 - 0.25 * u0), np.fft.rfftn(0.25 * u0)])
        result = scheme.solve(u0_hat, steps * dt, save_every=save_every)
        if result.blew_up is not None:
            raise BadValue(f"'{name}' blew up at t={result.blew_up.t:g} with these parameters",
                           fix="lower dt, the amplitude or the leading coefficient and try again")
        values = np.fft.irfftn(result.u, s=shape, axes=tuple(range(-dim, 0)))
        values = values if sc.components > 1 else values[:, None]      # (T, C, *spatial)
        frames.append(values.transpose(0, 1, *range(1 + dim, 1, -1)))  # x fastest, as in every dense-volume array
        times = np.asarray(result.t)
    return ProceduralDataset(
        name=name, seed=seed, dt=dt, times=times, fields=np.stack(frames), channels=list(sc.channels),
        coordinates=[length * np.arange(n) / n] * dim, parameters=p, equation=sc.equation, difficulty=gamma,
        notes=[sc.cite, f"2/3-dealiased ETDRK4 on a periodic box of side {length:g}"])


# --------------------------------------------------------------------------- what a rollout is scored with
def rollout_metrics(pred: np.ndarray, target: np.ndarray, *, ndim: int) -> dict[str, np.ndarray]:
    """nRMSE and VRMSE per rollout step, each a ``(H,)`` array over the leads the rollout was scored for.

    ``pred`` and ``target`` are ``(S, H, C, *spatial)`` and each step is averaged over samples and channels, which is
    how a rollout curve is reported: the error at lead time ``h`` is a number, not a heat map. The definitions are the
    ones :func:`pinneapple_analysis.validation.field_metrics.field_error_metrics` already publishes.
    """
    from pinneapple_analysis.validation.field_metrics import field_error_metrics

    p = np.asarray(pred, dtype=float)
    t = np.asarray(target, dtype=float)
    if p.shape != t.shape:
        raise BadValue(f"shape mismatch {p.shape} vs {t.shape}", fix="score the same leads for both")
    if p.ndim != ndim + 3:
        raise BadValue(f"expected (samples, leads, channels, *{ndim} spatial axes), got {p.shape}",
                       fix="reshape the rollout, or pass the ndim it was run in")
    nrmse, vrmse = np.empty(p.shape[1]), np.empty(p.shape[1])
    for h in range(p.shape[1]):
        report = field_error_metrics(p[:, h], t[:, h], ndim=ndim)
        nrmse[h], vrmse[h] = report.nrmse, report.vrmse
    return {"nrmse": nrmse, "vrmse": vrmse}


def persistence_rollout(dataset: ProceduralDataset, *, horizon: int | None = None,
                        start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``u(start + h)`` predicted by ``u(start)``, for ``h = 1 .. horizon``: the reference an emulator is scored against.

    Both arrays are ``(S, horizon, C, *spatial)`` and go straight into :func:`rollout_metrics`, which is the point:
    persistence keeps the initial state, so its error at lead ``h`` is how far the true trajectory had moved by then.
    """
    n_time = dataset.fields.shape[1]
    h = n_time - 1 - start if horizon is None else int(horizon)
    if not 0 <= start < n_time - 1:
        raise BadValue(f"start {start} is outside 0..{n_time - 2}", fix="start before the last save point")
    if not 1 <= h <= n_time - 1 - start:
        raise BadValue(f"horizon {h} is outside 1..{n_time - 1 - start}",
                       fix="the trajectory has that many save points after the start; ask for fewer")
    pred = np.repeat(dataset.fields[:, start:start + 1], h, axis=1)
    return pred, dataset.fields[:, start + 1:start + 1 + h]
