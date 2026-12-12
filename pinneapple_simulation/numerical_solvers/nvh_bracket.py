"""A bracket family swept into a frequency-response dataset, and the surrogate that answers the design question.

:mod:`pinneapple_simulation.numerical_solvers.modal_fem` gives one bracket its modes and its FRF. A design question --
does the mount amplify at the motor order, and does the answer survive a thicker plate -- needs that FRF over a
*family* of designs, and then a model of the family that is cheap enough to answer it in a loop. This module is the
family, the three numbers a response curve is judged on, and the wiring that turns a sweep of it into a
:class:`pinneapple_autolab.study.dataset.StudyDataset` and a comparison of surrogates
(:func:`pinneapple_autolab.study.benchmark.benchmark`).

**The family.** A bracket is a plate of length ``L``, section ``width x thickness``, clamped at its root, with a rib
standing on the root half of the plate (half the width, half the length) -- the stiffener a casting has where the
bending moment is largest. Three parameters move the response: the plate ``thickness``, the plate ``width`` and the
``rib_height``. The mesh is two structured hexahedral blocks that share the nodes of the plate's top face inside the
rib's footprint (a conforming mesh, no hanging nodes), so the rib is part of the same ``K phi = lambda M phi`` as the
plate; :func:`plate_with_rib_mesh` builds it, and with ``rib_height=0`` it is the plain plate, which is how the family
is tied back to the verified cantilever.

**The three numbers.** On the excitation band (:data:`BAND_HZ`, 100-1200 Hz -- the motor-order band a mount is asked
about) the FRF of one design is reduced to the frequency of its largest amplification, that amplification, and the
integral of the magnitude over the band:

* ``peak_freq_hz`` -- where the response is largest, refined by a parabola through the three grid points around the
  discrete maximum in log magnitude (so the number is the peak of the curve, not of the grid);
* ``peak_amp_m_per_N`` -- the amplification there, in metres of tip displacement per newton of tip force;
* ``band_integral_m_per_N_hz`` -- the area under ``|H|`` across the band, the "how much response in total" number a
  broadband excitation cares about.

The surrogate is asked for the whole curve as well: the field is ``frf_db``, ``20 log10(|H| / (1 m/N))`` on the
frequency grid, which is what an NVH engineer reads -- and a surrogate of the logarithmic curve cannot predict the
negative magnitude a linear basis over the raw one can.

    from pinneapple_simulation.numerical_solvers.nvh_bracket import bracket_case, simulator

    case = bracket_case({"thickness": 0.003, "width": 0.030, "rib_height": 0.003})
    case.outputs["peak_freq_hz"], case.outputs["peak_amp_m_per_N"]     # 523.1 Hz, 1.54e-4 m/N
    sim = simulator()                                                  # for pinneapple_autolab.study

What this is not: the same envelope as the modal solver. Linear, small strain, no contact, first-order elements on a
mesh whose convergence is quoted rather than assumed, and a damping ratio that is an assumption about the joint (see
``docs/guides/nvh.md``).
"""
from __future__ import annotations

import numpy as np

from .modal_fem import harmonic_response, solve_modes
from .solid_fem import HexMesh

__all__ = ["STEEL", "BAND_HZ", "DAMPING_ZETA", "N_FREQUENCY", "VARIABLES", "OUTPUTS", "FIELD", "BracketDesign",
           "plate_with_rib_mesh", "frf_metrics", "FrfCase", "bracket_case", "simulator", "frequency_points", "space",
           "physics_checks", "certify"]

#: Structural steel, the material of every case here.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}

#: The excitation band the three metrics are read on, Hz. A motor mount is asked about this range; every design of
#: the family puts its first bending mode inside it (measured 206-945 Hz over the corners of the design space).
BAND_HZ = (100.0, 1200.0)

#: Damping ratio assumed at every frequency (Rayleigh ``C = alpha M + beta K`` with ``alpha = zeta omega``,
#: ``beta = zeta / omega``, i.e. a constant ratio). An assumption about the joint, not a material constant.
DAMPING_ZETA = 0.02

#: Points on the frequency grid: 1.83 Hz apart, against the 8.2 Hz half-power bandwidth of the sharpest peak in the
#: family, so the peak is resolved and the parabolic refinement of :func:`frf_metrics` has three points to work with
#: (measured on a single-degree-of-freedom curve at ``zeta = 0.02``: peak frequency to 6e-5, amplitude to 5e-4).
N_FREQUENCY = 601

#: name: (low, high, unit, description). The order is the order of the design vector.
VARIABLES: dict[str, tuple[float, float, str, str]] = {
    "thickness": (0.002, 0.005, "m", "plate thickness"),
    "width": (0.020, 0.040, "m", "plate width (across the bending direction)"),
    "rib_height": (0.0005, 0.006, "m", "height of the rib standing on the root half of the plate"),
}

#: The scalars a surrogate is scored on, and how each is read off the curve.
OUTPUTS = ("peak_freq_hz", "peak_amp_m_per_N", "band_integral_m_per_N_hz")

#: The field a surrogate is scored on: the response curve itself, in dB relative to 1 m/N.
FIELD = "frf_db"


class BracketDesign:
    """One bracket: a clamped plate with a rib on its root half.

    ``length``, ``rib_length_frac``, ``rib_width_frac`` and the mesh resolution are fixed for the family; the three
    swept parameters are ``thickness``, ``width`` and ``rib_height``. The rib is centred across the width and sits at
    the clamped end, which is where a bracket casting carries its stiffener.
    """

    def __init__(self, thickness: float, width: float, rib_height: float, *, length: float = 0.10,
                 rib_length_frac: float = 0.5, rib_width_frac: float = 0.5, nx: int = 16, ny: int = 4, nz: int = 2,
                 nz_rib: int = 2):
        if thickness <= 0 or width <= 0 or length <= 0:
            raise ValueError("thickness, width and length must be positive")
        if rib_height < 0:
            raise ValueError("rib_height must be non-negative (0 is the plain plate)")
        self.thickness, self.width, self.rib_height = float(thickness), float(width), float(rib_height)
        self.length, self.rib_length_frac, self.rib_width_frac = float(length), float(rib_length_frac), \
            float(rib_width_frac)
        self.nx, self.ny, self.nz, self.nz_rib = int(nx), int(ny), int(nz), int(nz_rib)

    @classmethod
    def from_params(cls, params, **kw) -> BracketDesign:
        """A design from ``{"thickness": ..., "width": ..., "rib_height": ...}``."""
        return cls(**{k: float(params[k]) for k in VARIABLES}, **kw)

    @property
    def rib_length(self) -> float:
        return self.rib_length_frac * self.length

    @property
    def rib_width(self) -> float:
        return self.rib_width_frac * self.width

    @property
    def volume(self) -> float:
        """Plate plus rib, m^3: what ``total_mass`` has to reproduce."""
        return self.length * self.width * self.thickness + self.rib_length * self.rib_width * self.rib_height

    def mesh(self) -> HexMesh:
        return plate_with_rib_mesh(self.length, self.width, self.thickness, self.rib_height, self.nx, self.ny,
                                   self.nz, self.nz_rib, self.rib_length_frac, self.rib_width_frac)

    def tip_node(self, mesh: HexMesh) -> int:
        """The node the force drives: the free end (``x = L``), on the mid-plane of the plate (``y = 0, z = t/2``).

        Driving at mid-thickness keeps the excitation out of the plate's own bending-about-``z`` family, so the FRF
        in ``z`` is the bending mode an out-of-balance rotor excites.
        """
        return int(np.argmin(np.linalg.norm(mesh.nodes - np.array([self.length, 0.0, 0.5 * self.thickness]), axis=1)))

    def __repr__(self) -> str:
        return (f"BracketDesign(thickness={self.thickness * 1e3:.2f} mm, width={self.width * 1e3:.1f} mm, "
                f"rib_height={self.rib_height * 1e3:.2f} mm)")


def plate_with_rib_mesh(L: float, W: float, H: float, rib_height: float, nx: int, ny: int, nz: int, nz_rib: int,
                        rib_length_frac: float = 0.5, rib_width_frac: float = 0.5) -> HexMesh:
    """A conforming hexahedral mesh of a plate ``[0, L] x [-W/2, W/2] x [0, H]`` with a rib on its root half.

    Two structured blocks: the plate, and the rib standing on the plate's top face over ``x in [0, rib_length_frac L]``
    and the centred strip ``y in [-rib_width_frac W/2, rib_width_frac W/2]``. The rib's footprint snaps to whole plate
    elements (``round(frac * n)`` of them) and its bottom layer *is* the plate's top layer, so the interface nodes are
    shared and the two blocks are one mesh -- no hanging nodes, nothing to tie. ``rib_height = 0`` gives the plain
    plate, which is the case :func:`~pinneapple_simulation.numerical_solvers.modal_fem.cantilever_frequencies` holds
    to a closed form.
    """
    if rib_height < 0:
        raise ValueError("rib_height must be non-negative")
    if min(nx, ny, nz) < 1 or (rib_height > 0 and nz_rib < 1):
        raise ValueError("the mesh needs at least one element in every direction")
    xs = np.linspace(0.0, L, nx + 1)
    ys = np.linspace(-W / 2, W / 2, ny + 1)
    zs = np.linspace(0.0, H, nz + 1)
    kx = max(1, min(nx, int(round(rib_length_frac * nx))))
    ky = max(1, min(ny, int(round(rib_width_frac * ny))))
    j0 = (ny - ky) // 2
    nodes: list[tuple[float, float, float]] = []
    index: dict[tuple[int, int, int], int] = {}

    def nid(i: int, j: int, k: int) -> int:
        key = (i, j, k)
        if key not in index:
            z = zs[k] if k <= nz else H + rib_height * (k - nz) / nz_rib
            index[key] = len(nodes)
            nodes.append((xs[i], ys[j], z))
        return index[key]

    def block(i, j, k):
        return [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]

    elements = [block(i, j, k) for i in range(nx) for j in range(ny) for k in range(nz)]
    if rib_height > 0:
        elements += [block(i, j, k) for i in range(kx) for j in range(j0, j0 + ky) for k in range(nz, nz + nz_rib)]
    return HexMesh(np.asarray(nodes, float), np.asarray(elements, int), (nx, ny, nz), (L, W, H))


def frf_metrics(freqs_hz, magnitude, *, band=BAND_HZ) -> dict:
    """The three NVH numbers of one response curve, with the peak refined off the grid.

    ``magnitude`` is ``|H|`` at ``freqs_hz`` (metres per newton). The largest sample is refined by the parabola through
    it and its two neighbours in ``log |H|`` -- a resonance is a Lorentzian in ``H``, i.e. a parabola to second order
    in ``log |H|`` near its top -- so ``peak_freq_hz`` and ``peak_amp_m_per_N`` describe the curve rather than the
    grid spacing. ``band_integral_m_per_N_hz`` is the trapezoidal area under ``|H|`` between ``band[0]`` and
    ``band[1]``. ``peak_at_edge`` is True when the largest sample is the first or the last of the band, where there
    is nothing to interpolate: the peak is then reported as the sample and the caller should widen the band.
    """
    f = np.asarray(freqs_hz, float).ravel()
    m = np.asarray(magnitude, float).ravel()
    if f.shape != m.shape:
        raise ValueError("freqs_hz and magnitude must have the same length")
    keep = (f >= band[0]) & (f <= band[1])
    if keep.sum() < 3:
        raise ValueError(f"the band {band} holds {int(keep.sum())} points: at least 3 are needed")
    f, m = f[keep], m[keep]
    i = int(np.argmax(m))
    at_edge = i == 0 or i == len(m) - 1
    peak_f, peak_a = float(f[i]), float(m[i])
    if not at_edge:
        y = np.log(np.maximum(m[i - 1:i + 2], 1e-300))
        den = y[0] - 2.0 * y[1] + y[2]
        if den < 0:                                   # a genuine maximum: the parabola opens downwards
            delta = 0.5 * (y[0] - y[2]) / den
            if abs(delta) < 1.0:
                peak_f = float(f[i] + delta * (f[i + 1] - f[i]))
                peak_a = float(np.exp(y[1] - 0.25 * (y[0] - y[2]) * delta))
    integral = float(np.trapezoid(m, f)) if hasattr(np, "trapezoid") else float(np.trapz(m, f))
    return {"peak_freq_hz": peak_f, "peak_amp_m_per_N": peak_a, "band_integral_m_per_N_hz": integral,
            "peak_index": i, "peak_sample_hz": float(f[i]), "peak_sample_m_per_N": float(m[i]),
            "peak_at_edge": bool(at_edge), "band_hz": (float(band[0]), float(band[1]))}


class FrfCase:
    """One bracket solved: its design, its modes, its response curve and the three numbers read off it."""

    def __init__(self, design: BracketDesign, modes, freqs_hz: np.ndarray, magnitude: np.ndarray, phase_deg,
                 metrics: dict, driven: tuple[int, int, float]):
        self.design = design
        self.modes = modes
        self.freqs_hz = np.asarray(freqs_hz, float)
        self.magnitude = np.asarray(magnitude, float)
        self.phase_deg = np.asarray(phase_deg, float)
        self.metrics = metrics
        self.driven = driven

    @property
    def outputs(self) -> dict[str, float]:
        return {k: float(self.metrics[k]) for k in OUTPUTS}

    @property
    def db(self) -> np.ndarray:
        """``20 log10(|H| / (1 m/N))``: the curve the field surrogate is trained on."""
        return 20.0 * np.log10(np.maximum(self.magnitude, 1e-30))

    @property
    def first_mode_hz(self) -> float:
        return float(self.modes.frequencies_hz[0])

    def __repr__(self) -> str:
        o = self.outputs
        return (f"FrfCase({self.design!r}: peak {o['peak_freq_hz']:.1f} Hz at "
                f"{o['peak_amp_m_per_N']:.3e} m/N)")


def bracket_case(params, *, band=BAND_HZ, n_frequency: int = N_FREQUENCY, zeta: float = DAMPING_ZETA,
                 n_modes: int = 8, force: float = 1.0, design: BracketDesign | None = None,
                 checks: bool = False, **design_kw) -> FrfCase:
    """Solve one design: modes by ``solve_modes``, the FRF by ``harmonic_response``, the numbers by
    :func:`frf_metrics`.

    ``params`` carries the three swept parameters (anything in :data:`VARIABLES`); ``design_kw`` overrides the rest of
    :class:`BracketDesign` (the mesh resolution, the rib footprint) and ``design`` replaces the design outright. The
    force is ``force`` newtons at the tip node in ``z``, and the damping is the constant ratio ``zeta``: Rayleigh
    coefficients for the same ratio at one frequency, which is exactly ``alpha = zeta omega``, ``beta = zeta / omega``.
    """
    d = design if design is not None else BracketDesign.from_params(params, **design_kw)
    mesh = d.mesh()
    modes = solve_modes(mesh, E=STEEL["E"], nu=STEEL["nu"], rho=STEEL["rho"], fixed=mesh.face_nodes("x-"),
                        n_modes=n_modes, dense_max=600, checks=checks)
    freqs = np.linspace(float(band[0]), float(band[1]), int(n_frequency))
    node = d.tip_node(mesh)
    f_ref = 0.5 * (band[0] + band[1])
    resp = harmonic_response(modes, [(node, 2, float(force))], freqs, damping=(zeta, f_ref, zeta, f_ref))
    mag = np.abs(resp["displacement"][:, 0])
    metrics = frf_metrics(freqs, mag, band=band)
    metrics["first_mode_hz"] = float(modes.frequencies_hz[0])
    return FrfCase(d, modes, freqs, mag, resp["phase_deg"][:, 0], metrics, (node, 2, float(force)))


def simulator(n_frequency: int = N_FREQUENCY, **design_kw):
    """A :class:`pinneapple_autolab.simulator.FunctionSimulator` of :func:`bracket_case` for
    :func:`pinneapple_autolab.study.campaign.run_campaign`, refusing designs outside the variables' bounds.

    ``design_kw`` goes to :class:`BracketDesign` (the mesh resolution, chiefly: the test suite runs a coarser one) and
    ``n_frequency`` sets the grid the field is returned on. The field is :data:`FIELD` on that grid, and
    ``field_points`` returns the matching coordinates.
    """
    from pinneapple_autolab.simulator import FunctionSimulator

    def checker(params):
        return [f"{k} = {params[k]:g} outside [{lo:g}, {hi:g}]" for k, (lo, hi, *_) in VARIABLES.items()
                if k in params and not lo - 1e-12 <= params[k] <= hi + 1e-12]

    def fn(params):
        case = bracket_case(params, n_frequency=n_frequency, **design_kw)
        return {**case.outputs, "__fields__": {FIELD: case.db}}

    freqs = np.linspace(BAND_HZ[0], BAND_HZ[1], int(n_frequency))
    return FunctionSimulator(fn, OUTPUTS, name="NVH bracket, modal FE on the library's own hex mesh",
                             checker=checker, field_names=(FIELD,), points=frequency_points(freqs))


def frequency_points(freqs_hz) -> np.ndarray:
    """The frequency grid as the ``(n, 3)`` coordinate array a field surrogate takes (``f`` in column 0)."""
    f = np.asarray(freqs_hz, float).ravel()
    return np.stack([f, np.zeros_like(f), np.zeros_like(f)], axis=1)


def space():
    """The design space as a :class:`pinneapple_data.contracts.ParameterSpace`."""
    from pinneapple_data.contracts import Parameter, ParameterSpace

    return ParameterSpace(name="NVH bracket", parameters=[Parameter(name=k, low=lo, high=hi, unit=u, description=d)
                                                          for k, (lo, hi, u, d) in VARIABLES.items()])


def physics_checks(measured: dict | None = None, n: int = 256, seed: int = 0) -> dict[str, list]:
    """``{target: [check(predict) -> Check]}`` for :func:`pinneapple_autolab.study.benchmark.benchmark`.

    What a surrogate of this family has to respect, on a Sobol sample of the training region (inputs in the unit cube,
    in the order of :data:`VARIABLES`):

    * ``peak_freq_hz`` -- inside the excitation band, and rising with the plate thickness (a thicker plate is stiffer
      in bending at the same width, so its first mode moves up);
    * ``peak_amp_m_per_N`` -- positive, and inside the band the campaign measured (widened by 50 %), because the
      amplification of a linear structure with a fixed damping ratio is bounded by its stiffness;
    * ``band_integral_m_per_N_hz`` -- positive;
    * ``frf_db`` (the curve) -- finite, below the campaign's largest measured level plus 20 % of its dynamic range,
      and with its own maximum strictly inside the band on at least 90 % of the sample: a curve that peaks at an edge
      is not the curve of a resonance.

    ``measured`` is ``{target: (min, max)}`` from the campaign; the band checks are skipped without it. Each returned
    check carries its ``name``, so a caller can say which one contradicted.
    """
    from scipy.stats import qmc

    from pinneapple_analysis.trust import Check

    names = list(VARIABLES)
    U = qmc.Sobol(len(names), seed=seed).random(n)
    src = "surrogate predictions on a Sobol sample of the training region"

    def _c(name, ok, value, limit, reason):
        return Check(name, "supports" if ok else "contradicts", value=value, limit=limit, source=src, reason=reason)

    def positive(target):
        def chk(predict):
            m, _ = predict(U)
            return _c(f"{target}_positive", bool(np.all(m > 0)), float(np.min(m)), 0.0, f"min predicted {target}")
        chk.name = f"{target}_positive"
        return chk

    def moves(target, var, sign):
        j = names.index(var)

        def chk(predict):
            m, _ = predict(U)
            U2 = U.copy()
            U2[:, j] = np.minimum(U2[:, j] + 0.05, 1.0)
            m2, _ = predict(U2)
            moved = U2[:, j] > U[:, j]
            frac = float(np.mean((np.sign(m2 - m) == sign)[moved]))
            word = "rises" if sign > 0 else "falls"
            return _c(f"{target}_{word}_with_{var}", frac >= 0.9, frac, 0.9,
                      f"share of the sample where {target} {word} when {var} rises by 5 % of its range")
        chk.name = f"{target}_{'rises' if sign > 0 else 'falls'}_with_{var}"
        return chk

    def inside_band(target):
        def chk(predict):
            m, _ = predict(U)
            ok = bool(np.all((m >= BAND_HZ[0]) & (m <= BAND_HZ[1])))
            return _c(f"{target}_inside_band", ok, float(m.min()), BAND_HZ[0],
                      f"predicted {target} inside the excitation band {BAND_HZ} Hz")
        chk.name = f"{target}_inside_band"
        return chk

    def band(target, lo, hi):
        w = 0.5 * (hi - lo)

        def chk(predict):
            m, _ = predict(U)
            ok = bool(np.all((m >= lo - w) & (m <= hi + w)))
            return _c(f"{target}_in_measured_band", ok, float(np.max(np.abs(m - 0.5 * (lo + hi)))),
                      0.5 * (hi - lo) + w,
                      f"predicted {target} within the campaign's range [{lo:.4g}, {hi:.4g}] widened by 50 %")
        chk.name = f"{target}_in_measured_band"
        return chk

    def peak_inside():
        def chk(predict):
            m, _ = predict(U)
            i = np.argmax(m, axis=1)
            frac = float(np.mean((i > 0) & (i < m.shape[1] - 1)))
            return _c("frf_db_peak_inside_band", frac >= 0.9, frac, 0.9,
                      "share of the sample whose predicted curve peaks strictly inside the band")
        chk.name = "frf_db_peak_inside_band"
        return chk

    def below(level):
        def chk(predict):
            m, _ = predict(U)
            return _c("frf_db_below_measured_level", bool(np.all(np.isfinite(m)) and np.max(m) <= level), float(np.max(m)),
                      level, "largest predicted level against the campaign's largest, plus 20 % of its dynamic range")
        chk.name = "frf_db_below_measured_level"
        return chk

    out: dict[str, list] = {
        "peak_freq_hz": [inside_band("peak_freq_hz"), moves("peak_freq_hz", "thickness", +1)],
        "peak_amp_m_per_N": [positive("peak_amp_m_per_N")],
        "band_integral_m_per_N_hz": [positive("band_integral_m_per_N_hz"),
                                     moves("band_integral_m_per_N_hz", "thickness", -1)],
    }
    measured = measured or {}
    for t, (lo, hi) in measured.items():
        if t in out:
            out[t].append(band(t, lo, hi))
    if FIELD in measured:
        lo, hi = measured[FIELD]
        out[FIELD] = [peak_inside(), below(hi + 0.2 * (hi - lo))]
    return out


def certify(board, ds, target: str, family: str | None = None, r2_min: float = 0.9, l2_max: float = 0.15,
            ledger=None, tool: str = "pinneapple_simulation.numerical_solvers.nvh_bracket") -> dict:
    """The checks of one surrogate as a trust decision and as entries of a VeriPhysics evidence ledger.

    Checks: each physics check of the benchmark (critical); on the held-out test designs the accuracy -- ``R^2 >=
    r2_min`` for a scalar target, the mean relative L2 ``<= l2_max`` for the curve (critical) -- and the coverage of
    the conformal 90 % interval at least ``0.9 - 2 sqrt(0.09 / n)`` (two binomial standard deviations below nominal
    for ``n`` designs); the same two on the extrapolation designs, not critical, since that is the region the
    surrogate was not fitted on. The decision is
    :class:`pinneapple_analysis.trust.TrustReport`'s (APPROVED / REVIEW / REJECT) and every check is recorded in
    ``ledger`` under ``f"{target}/..."`` with the SHA-256 of the dataset as its inputs.
    """
    import math

    from pinneapple_analysis.trust import Check, TrustReport
    from pinneapple_veriphysics.ledger import EvidenceLedger, record_checks, sha256_json, utc_now

    family = family or board.select()["choice"][target]
    key = f"{target}/{family}"
    row = board.rows[key]
    started = utc_now()
    checks = [Check(c["name"], "supports" if c["passed"] else "contradicts", critical=True, value=c["value"],
                    limit=c["limit"], source="benchmark physics check", reason=c["reason"])
              for c in board.physics.get(key, [])]
    for split, critical in (("test", True), ("extrapolation", False)):
        m = row.get(split)
        if not m or not m.get("n"):
            checks.append(Check(f"{split}_accuracy", "not_run", reason=f"no {split} designs"))
            continue
        n = m["n"]
        if "r2" in m:
            checks.append(Check(f"{split}_r2", "supports" if m["r2"] >= r2_min else "contradicts", critical=critical,
                                value=m["r2"], limit=r2_min, source=f"{n} {split} designs solved by the modal FE",
                                reason=f"R^2 of the surrogate on the {split} designs"))
        else:
            checks.append(Check(f"{split}_rel_l2", "supports" if m["rel_l2_mean"] <= l2_max else "contradicts",
                                critical=critical, value=m["rel_l2_mean"], limit=l2_max,
                                source=f"{n} {split} designs solved by the modal FE",
                                reason=f"mean relative L2 of the predicted curve on the {split} designs"))
        cov_min = 0.9 - 2 * math.sqrt(0.09 / n)
        checks.append(Check(f"{split}_coverage90",
                            "supports" if m["coverage90_conformal"] >= cov_min else "contradicts", critical=critical,
                            value=m["coverage90_conformal"], limit=cov_min,
                            source=f"{n} {split} designs solved by the modal FE",
                            reason="share of the designs inside the conformal 90 % interval (binomial 2-sigma floor)"))
    report = TrustReport(checks, model=key)
    led = ledger if ledger is not None else EvidenceLedger()
    inputs = sha256_json({"ids": ds.ids, "X": ds.X.tolist(), "Y": ds.Y.tolist(), "split": ds.split})
    record_checks(led, [{"name": c.name, "passed": None if c.status == "not_run" else c.status == "supports",
                         "value": c.value, "threshold": c.limit, "critical": c.critical, "detail": c.reason}
                        for c in checks], prefix=target, inputs_sha256=inputs, started_at=started,
                  finished_at=utc_now(), tool=tool)
    return {"target": target, "family": family, "decision": report.decisao, "score": report.score,
            "reasons": report.motivos,
            "checks": [{"name": c.name, "status": c.status, "critical": c.critical, "value": c.value,
                        "limit": c.limit, "reason": c.reason} for c in checks],
            "ledger_status": {c.name: led.status(f"{target}/{c.name}") for c in checks}, "ledger": led}
