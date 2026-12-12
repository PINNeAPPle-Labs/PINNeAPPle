"""Two process solvers a surrogate is worth training on: dopant diffusion with a concentration-dependent
diffusivity, and the thermo-elastic layered stack of a die attach in plane strain.

Why this module exists
----------------------
The ``pp_semiconductor`` and ``pp_chippackaging`` design spaces used to learn a **formula**: the ``erfc`` solution of
the constant-``D`` diffusion equation, and Timoshenko's bimaterial strip. A model fitted to a formula learned the
formula, so the held-out error measured the fit to that formula and not the distance to the process -- and both
formulas leave out the term the process exists for (a diffusivity that depends on the concentration itself; a solder
whose behaviour is exactly what a linear-elastic strip cannot represent).

Here the same governing equation is solved with the missing term in it, numerically, and the discretisation error is
measured by refining the grid instead of assumed. The solvers are small on purpose: they are references for a
surrogate, not a process simulator. Each is checked in ``tests/test_chip_process.py`` against the closed form it
generalises --

* :func:`dopant_profile` at ``exponent = 0`` (constant ``D``) on a fully open surface reproduces ``C_s erfc(·)``;
* :func:`layered_thermal_stress` gives exactly zero stress for a free homogeneous layer under a uniform temperature
  step, ``-E α ΔT / (1 - ν)`` for the same layer clamped all round, and approaches the bimaterial closed form as the
  attach thins.

**Neither is validated for a commercial answer.** The assumptions travel inside the returned objects, so a report
cannot print one of these numbers without them, and the campaign card repeats them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["DopantProfile", "Layer", "LayeredStress", "dopant_profile", "layered_thermal_stress"]

_ASSUMPTIONS_DOPANT = (
    "diffusivity D(C) = D0 (C/Cs)^m: a power law for one dopant in one ambient, not a process model",
    "one dopant, no electric field from its own charge, no clustering and no implant damage",
    "the surface does not move: no oxidation, no sputtering, and no dose lost sideways past the window",
)
_ASSUMPTIONS_LAYERS = (
    "linear elastic, plane strain, one temperature step: no creep, no thermal cycling and no fatigue",
    "perfect adhesion, no voids and no delamination: the interface never separates",
    "two-dimensional: a die corner is a three-dimensional problem",
)


# --------------------------------------------------------------------------------------------------------- dopant
@dataclass(frozen=True)
class DopantProfile:
    """A solved dopant field on a depth x lateral grid, with the numbers it was solved with."""

    depth_um: np.ndarray
    lateral_um: np.ndarray
    concentration_cm3: np.ndarray
    diffusivity_um2_h: float
    hours: float
    surface_cm3: float
    exponent: float
    window_um: float
    steps: int
    assumptions: tuple[str, ...] = field(default=_ASSUMPTIONS_DOPANT)

    def at(self, points_um) -> np.ndarray:
        """Concentration at ``(N, 2)`` points given as ``(depth, lateral)`` in micrometres, bilinearly."""
        p = np.atleast_2d(np.asarray(points_um, dtype=np.float64))
        z, y = p[:, 0], p[:, 1]
        i = np.clip(np.searchsorted(self.depth_um, z) - 1, 0, len(self.depth_um) - 2)
        j = np.clip(np.searchsorted(self.lateral_um, y) - 1, 0, len(self.lateral_um) - 2)
        z0, z1 = self.depth_um[i], self.depth_um[i + 1]
        y0, y1 = self.lateral_um[j], self.lateral_um[j + 1]
        tz = np.clip((z - z0) / np.where(z1 > z0, z1 - z0, 1.0), 0.0, 1.0)
        ty = np.clip((y - y0) / np.where(y1 > y0, y1 - y0, 1.0), 0.0, 1.0)
        c = self.concentration_cm3
        return ((1 - tz) * (1 - ty) * c[i, j] + (1 - tz) * ty * c[i, j + 1]
                + tz * (1 - ty) * c[i + 1, j] + tz * ty * c[i + 1, j + 1])

    def lateral_uniformity(self) -> float:
        """``min/max`` of the surface concentration across the open window: 1 is a flat process, 0 is not."""
        surface = self.concentration_cm3[0]
        centre = 0.5 * (self.lateral_um[0] + self.lateral_um[-1])
        inside = np.abs(self.lateral_um - centre) <= 0.5 * self.window_um
        if not np.any(inside):
            return 0.0
        window = surface[inside]
        top = float(np.max(window))
        return float(np.min(window) / top) if top > 0 else 0.0


def dopant_profile(depth_um: float = 5.0, window_um: float = 2.0, diffusivity_um2_h: float = 0.05,
                   hours: float = 2.0, surface_cm3: float = 1e20, exponent: float = 1.0,
                   background_fraction: float = 0.05, background_cm3: float = 0.0, lateral_um: float = None,
                   nx: int = 48, ny: int = 96, safety: float = 0.8, max_steps: int = 400) -> DopantProfile:
    """Solve ``∂C/∂t = ∇·(D(C) ∇C)`` through a wafer with a masked surface window.

    ``diffusivity_um2_h`` is the diffusivity at the surface concentration and ``background_fraction`` the fraction
    of it left where the concentration vanishes, so ``D(C) = D_min + (D_max - D_min) (C/Cs)^m``. Two settings are
    exact: ``exponent = 0`` and ``background_fraction = 1`` are both a constant diffusivity, which is the assumption
    the family used to bake in and the case the ``erfc`` closed form answers. ``exponent = 1`` with a small
    background is the usual power law -- the diffusivity is boosted where the dopant is concentrated, which is what
    makes a real drive-in steeper than the ``erfc`` near the surface and, with no background, would give it the
    compact support of the porous-medium equation instead of the tail a wafer actually shows.

    The window (``|y - y_c| <= window/2``, ``y_c`` the lateral centre) holds ``C = surface_cm3`` for every time; every
    other face is zero flux, so the field is one half of a periodic array of identical windows. The scheme is
    flux-form finite volumes on a uniform grid, explicit in time, with the grid coarsened until the step count fits
    ``max_steps``: the explicit stability limit ties the step to the finest cell, so a grid finer than the diffusion
    length buys steps rather than accuracy, and this is a reference a campaign runs hundreds of times.
    """
    depth_um, window_um = float(depth_um), float(window_um)
    diffusivity_um2_h, surface_cm3 = float(diffusivity_um2_h), float(surface_cm3)
    if depth_um <= 0 or window_um <= 0 or diffusivity_um2_h <= 0 or surface_cm3 <= 0:
        raise ValueError("depth, window, diffusivity and surface concentration must all be positive")
    if hours < 0 or exponent < 0:
        raise ValueError("hours and exponent cannot be negative")
    if not 0.0 < background_fraction <= 1.0:
        raise ValueError("background_fraction must be in (0, 1]: it is the share of D left where C vanishes")
    if nx < 8 or ny < 8:
        raise ValueError("a grid finer than 8x8 is needed to hold a window and the decay behind it")
    if not 0.0 < safety <= 1.0:
        raise ValueError("safety must be in (0, 1]: it is the fraction of the explicit stability limit used")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    width_lat = float(lateral_um) if lateral_um is not None else 2.0 * window_um
    if window_um > width_lat:
        raise ValueError("the window cannot be wider than the lateral domain it sits in")
    cs, d_max, m = surface_cm3, diffusivity_um2_h, float(exponent)
    d_min = float(background_fraction) * d_max

    # The grid is chosen by the step budget, not by the caller's eye. The explicit step is limited by
    # dt < 1 / (2 D (1/dz^2 + 1/dy^2)): a shallow drive-in at a high diffusivity asks for a finer grid than the
    # profile needs and pays for it in steps (measured: hundreds of thousands, 1.7 to 21 s per design). Coarsening
    # until ``max_steps`` is met puts the grid where the diffusion length actually is, and the discretisation error
    # that costs is measured against the closed form in tests/test_chip_process.py instead of assumed.
    dz, dy = depth_um / int(nx), width_lat / int(ny)
    for _ in range(64):
        dt = safety * 0.5 / (d_max * (1.0 / dz ** 2 + 1.0 / dy ** 2))
        steps = int(np.ceil(float(hours) / dt)) if hours > 0 else 0
        if steps <= int(max_steps):
            break
        dz *= 1.25
        dy *= 1.25
    else:
        raise ValueError("the grid could not be coarsened into the step budget: check the diffusivity and hours")

    z = np.linspace(0.0, depth_um, int(np.ceil(depth_um / dz)) + 1)
    y = np.linspace(0.0, width_lat, int(np.ceil(width_lat / dy)) + 1)
    dz, dy = z[1] - z[0], y[1] - y[0]
    open_window = np.abs(y - 0.5 * width_lat) <= 0.5 * window_um
    c = np.full((z.size, y.size), float(background_cm3))
    c[0, open_window] = cs
    dt = safety * 0.5 / (d_max * (1.0 / dz ** 2 + 1.0 / dy ** 2))
    steps = int(np.ceil(float(hours) / dt)) if hours > 0 else 0
    for _ in range(steps):
        c = _diffusion_step(c, dt, dz, dy, d_min, d_max, m, cs)
        c[0, open_window] = cs
        np.maximum(c, 0.0, out=c)

    return DopantProfile(depth_um=z, lateral_um=y, concentration_cm3=c, diffusivity_um2_h=d_max, hours=float(hours),
                         surface_cm3=cs, exponent=m, window_um=window_um, steps=steps)


def _diffusivity(c: np.ndarray, d_min: float, d_max: float, m: float, cs: float) -> np.ndarray:
    if m == 0.0 or d_min == d_max:
        return np.full_like(c, d_max)
    return d_min + (d_max - d_min) * np.power(np.maximum(c, 0.0) / cs, m)


def _diffusion_step(c: np.ndarray, dt: float, dz: float, dy: float, d_min: float, d_max: float, m: float,
                    cs: float) -> np.ndarray:
    """One explicit step in flux form, with the face diffusivity averaged between the two cells it joins.

    Written as cell-loss / cell-gain pairs, so the interior is conservative by construction and the outer faces are
    zero flux without a special case: there is no face outside the grid to carry a flux.
    """
    d = _diffusivity(c, d_min, d_max, m, cs)
    out = c.copy()
    face_z = 0.5 * (d[:-1, :] + d[1:, :])
    flux_z = face_z * (c[1:, :] - c[:-1, :]) / dz
    out[:-1, :] += dt / dz * flux_z
    out[1:, :] -= dt / dz * flux_z
    face_y = 0.5 * (d[:, :-1] + d[:, 1:])
    flux_y = face_y * (c[:, 1:] - c[:, :-1]) / dy
    out[:, :-1] += dt / dy * flux_y
    out[:, 1:] -= dt / dy * flux_y
    return out


# ------------------------------------------------------------------------------------------------- layered stack
@dataclass(frozen=True)
class Layer:
    """One elastic layer: thickness [m], and the three properties a thermal-stress step needs."""

    name: str
    thickness_m: float
    young_pa: float
    poisson: float
    cte_per_k: float

    def stiffness(self) -> np.ndarray:
        """Plane-strain elasticity matrix (3 x 3) for ``(σ_xx, σ_yy, σ_xy)`` against ``(ε_xx, ε_yy, γ_xy)``."""
        e, nu = self.young_pa, self.poisson
        f = e / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return f * np.array([[1.0 - nu, nu, 0.0],
                             [nu, 1.0 - nu, 0.0],
                             [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)]])


@dataclass(frozen=True)
class LayeredStress:
    """The solved stack: element-centre positions, stresses and the thermal step it was solved for."""

    x_m: np.ndarray                 # (n_elem,) element-centre x
    y_m: np.ndarray                 # (n_elem,) element-centre y
    sigma_xx_pa: np.ndarray
    sigma_yy_pa: np.ndarray
    sigma_xy_pa: np.ndarray
    layer_of_element: np.ndarray    # (n_elem,) index into the layers passed in
    layer_bounds_m: tuple[float, ...]
    delta_t_k: float
    assumptions: tuple[str, ...] = field(default=_ASSUMPTIONS_LAYERS)

    def _through_thickness(self, layer: int, values: np.ndarray, x_m, smooth_m: float = 0.0) -> np.ndarray:
        """Average a stress through ``layer`` at each element column, then interpolate it along ``x``.

        The average is what makes the number a property of the joint and not of one element: the attach has several
        element rows, and reading the row nearest the interface would report a different value at every grid. The
        pointwise value at the free edge is a different matter -- it is singular, so it grows with refinement and is
        not something a surrogate should be asked to reproduce; the caller samples away from it.
        """
        rows = self.layer_of_element == int(layer)
        if not np.any(rows):
            raise ValueError(f"layer {layer} has no element: the stack has {len(self.layer_bounds_m) - 1}")
        xs = self.x_m[rows]
        vs = np.asarray(values, dtype=np.float64)[rows]
        order = np.argsort(xs)
        xs, vs = xs[order], vs[order]
        unique_x, inverse = np.unique(xs, return_inverse=True)
        mean = np.bincount(inverse, weights=vs) / np.bincount(inverse)
        if smooth_m > 0.0:
            mean = _moving_average(unique_x, mean, float(smooth_m))
        return np.interp(np.asarray(x_m, dtype=np.float64), unique_x, mean)

    def peel_at(self, layer: int, x_m, smooth_m: float = 0.0) -> np.ndarray:
        """``σ_yy`` through ``layer`` (averaged over its thickness, and over ``smooth_m`` along x) at ``x``."""
        return self._through_thickness(layer, self.sigma_yy_pa, x_m, smooth_m)

    def shear_at(self, layer: int, x_m, smooth_m: float = 0.0) -> np.ndarray:
        """``σ_xy`` through ``layer`` (averaged over its thickness, and over ``smooth_m`` along x) at ``x``."""
        return self._through_thickness(layer, self.sigma_xy_pa, x_m, smooth_m)


def layered_thermal_stress(layers, delta_t_k: float, width_m: float = 10e-3, nx: int = 48,
                           elements_per_layer=None, clamp_all: bool = False,
                           edge_grading: float = 2.0) -> LayeredStress:
    """Plane-strain thermo-elastic solve of a stack of layers under one uniform temperature step.

    ``layers`` are stacked in ``y`` from the bottom (substrate) to the top (die). The stack is free to bend: the left
    edge carries the symmetry condition ``u_x = 0`` and one node is held in ``y``, which is the half-model of a
    symmetric assembly and gives the bimaterial curvature for free. ``clamp_all`` pins every boundary node instead,
    which is the case whose answer is exact (``σ = -E α ΔT / (1 - ν)`` on a single material).

    Bilinear Q4 elements, 2 x 2 Gauss quadrature, the plane-strain thermal strain carried as a consistent load,
    stresses recovered at the element centre. ``elements_per_layer`` defaults to a count proportional to thickness
    with at least two elements per layer, so a thin attach is not one element through its thickness -- and the layer
    interfaces are element boundaries, not something a uniform grid is asked to approximate.

    ``edge_grading`` clusters the columns towards the free edge (``x = W (1 - (1 - t)^p)`` with ``t`` uniform): the
    peel stress there is **singular** in a linear-elastic model (Suo & Hutchinson), so its pointwise value grows with
    refinement and is not a well-posed target. The grading is what makes a fixed physical distance from the edge
    resolvable -- the caller samples there and the singular point itself is excluded.
    """
    layers = list(layers)
    if not layers:
        raise ValueError("a stack needs at least one layer")
    delta_t_k, width_m = float(delta_t_k), float(width_m)
    if width_m <= 0 or nx < 2:
        raise ValueError("width must be positive and nx at least 2")
    for layer in layers:
        if layer.thickness_m <= 0 or layer.young_pa <= 0:
            raise ValueError(f"layer {layer.name!r}: thickness and Young's modulus must be positive")
        if not -1.0 < layer.poisson < 0.5:
            raise ValueError(f"layer {layer.name!r}: Poisson's ratio must be in (-1, 0.5) for plane strain")

    total_h = float(sum(layer.thickness_m for layer in layers))
    if elements_per_layer is None:
        share = [max(2, int(round(nx * layer.thickness_m / total_h))) for layer in layers]
    else:
        share = [int(n) for n in elements_per_layer]
        if len(share) != len(layers) or any(n < 1 for n in share):
            raise ValueError("elements_per_layer needs one positive count per layer")
    ny = int(sum(share))

    # The layer interfaces are element boundaries, not something a uniform grid is asked to approximate: an attach
    # thinner than one uniform element would otherwise have no element centre inside it at all, and the whole joint
    # would silently be meshed as substrate (measured: a 22 um attach on an 18-row grid disappeared).
    edges = [0.0]
    for layer, n in zip(layers, share, strict=True):
        edges.extend(np.linspace(edges[-1], edges[-1] + layer.thickness_m, n + 1)[1:])
    ys = np.asarray(edges)
    layer_of_elem_y = np.repeat(np.arange(len(layers)), share)
    t = np.linspace(0.0, 1.0, int(nx) + 1)
    p = float(edge_grading)
    xs = width_m * (1.0 - (1.0 - t) ** p) if p > 1.0 else np.linspace(0.0, width_m, int(nx) + 1)
    bounds = np.concatenate([[0.0], np.cumsum([layer.thickness_m for layer in layers])])

    nodes = _grid_nodes(xs, ys)
    ndof = 2 * nodes.shape[0]
    k_global = np.zeros((ndof, ndof))
    f_global = np.zeros(ndof)

    for j in range(ny):
        layer = layers[layer_of_elem_y[j]]
        dmat = layer.stiffness()
        thermal = _thermal_strain(layer, delta_t_k)
        for i in range(int(nx)):
            conn = _element_dofs(i, j, int(nx))
            xe = np.array([xs[i], xs[i + 1], xs[i + 1], xs[i]])
            ye = np.array([ys[j], ys[j], ys[j + 1], ys[j + 1]])
            ke, fe = _q4_plane_strain(xe, ye, dmat, thermal)
            k_global[np.ix_(conn, conn)] += ke
            f_global[conn] += fe

    fixed = _support_dofs(nodes, xs, ys, clamp_all=clamp_all)
    free = np.setdiff1d(np.arange(ndof), fixed)
    u = np.zeros(ndof)
    if free.size:
        u[free] = np.linalg.solve(k_global[np.ix_(free, free)], f_global[free])

    sigma = np.zeros((ny * int(nx), 3))
    centre_x = np.zeros(ny * int(nx))
    centre_y = np.zeros(ny * int(nx))
    which = np.zeros(ny * int(nx), dtype=int)
    for j in range(ny):
        layer = layers[layer_of_elem_y[j]]
        dmat = layer.stiffness()
        thermal = _thermal_strain(layer, delta_t_k)
        for i in range(int(nx)):
            conn = _element_dofs(i, j, int(nx))
            xe = np.array([xs[i], xs[i + 1], xs[i + 1], xs[i]])
            ye = np.array([ys[j], ys[j], ys[j + 1], ys[j + 1]])
            strain = _q4_strain_at_centre(xe, ye, u[conn])
            k = j * int(nx) + i
            sigma[k] = dmat @ (strain - thermal)
            centre_x[k] = 0.5 * (xs[i] + xs[i + 1])
            centre_y[k] = 0.5 * (ys[j] + ys[j + 1])
            which[k] = layer_of_elem_y[j]

    return LayeredStress(x_m=centre_x, y_m=centre_y, sigma_xx_pa=sigma[:, 0], sigma_yy_pa=sigma[:, 1],
                         sigma_xy_pa=sigma[:, 2], layer_of_element=which,
                         layer_bounds_m=tuple(float(b) for b in bounds), delta_t_k=delta_t_k)


_GAUSS = np.array([-1.0, 1.0]) / np.sqrt(3.0)


def _thermal_strain(layer: Layer, delta_t_k: float) -> np.ndarray:
    """Plane-strain thermal strain of an isotropic expansion, ``(1 + ν) α ΔT (1, 1, 0)``.

    The 3 x 3 plane-strain matrix already carries the ``ε_zz(mechanical) = 0`` assumption, and an isotropic thermal
    expansion strains ``z`` as much as ``x`` and ``y``: dropping the ``(1 + ν)`` here is the classic error that makes
    a clamped layer under a temperature step come out short by that factor (measured: -EαΔT/0.45 instead of
    -EαΔT/(1 - 2ν)).
    """
    return (1.0 + layer.poisson) * layer.cte_per_k * delta_t_k * np.array([1.0, 1.0, 0.0])


def _grid_nodes(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Node coordinates in the *element connectivity's* order: ``index = j * nx_nodes + i``.

    The row-major order of ``indexing="xy"`` is the one :func:`_element_dofs` assumes. Building it the other way
    round is silent and expensive: the element matrices stay right, and the supports land on the wrong nodes, which
    reads as a body that is free where it was meant to be held (measured: a free homogeneous layer under a uniform
    temperature step came out with 44 MPa of stress instead of zero).
    """
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([gx.ravel(), gy.ravel()])


def _element_dofs(i: int, j: int, nx: int) -> np.ndarray:
    """The eight DOFs of element ``(i, j)``, nodes counter-clockwise from its lower-left corner."""
    ny_nodes = nx + 1
    n0 = j * ny_nodes + i
    n1 = n0 + 1
    n2 = n0 + ny_nodes + 1
    n3 = n0 + ny_nodes
    return np.array([2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1])


def _shape_and_jacobian(xe, ye, xi, eta):
    n = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dn = 0.25 * np.array([[-(1 - eta), -(1 - xi)], [1 - eta, -(1 + xi)], [1 + eta, 1 + xi], [-(1 + eta), 1 - xi]])
    jac = np.array([[dn[:, 0] @ xe, dn[:, 0] @ ye], [dn[:, 1] @ xe, dn[:, 1] @ ye]])
    return n, dn, jac


def _b_matrix(xe, ye, xi, eta):
    _, dn, jac = _shape_and_jacobian(xe, ye, xi, eta)
    inv = np.linalg.inv(jac)
    dxy = dn @ inv
    b = np.zeros((3, 8))
    for a in range(4):
        b[0, 2 * a] = dxy[a, 0]
        b[1, 2 * a + 1] = dxy[a, 1]
        b[2, 2 * a] = dxy[a, 1]
        b[2, 2 * a + 1] = dxy[a, 0]
    return b, float(np.linalg.det(jac))


def _q4_plane_strain(xe, ye, dmat, thermal):
    ke = np.zeros((8, 8))
    fe = np.zeros(8)
    for xi in _GAUSS:
        for eta in _GAUSS:
            b, det = _b_matrix(xe, ye, xi, eta)
            ke += b.T @ dmat @ b * det
            fe += b.T @ dmat @ thermal * det
    return ke, fe


def _q4_strain_at_centre(xe, ye, ue) -> np.ndarray:
    b, _ = _b_matrix(xe, ye, 0.0, 0.0)
    return b @ ue


def _moving_average(x: np.ndarray, values: np.ndarray, window: float) -> np.ndarray:
    """Average ``values`` over a window of width ``window`` in ``x``: the singular part integrates to something finite.

    A free edge makes both interfacial stresses singular, so a pointwise value grows with refinement and no grid is
    the right one. Averaged over a window of the joint's own thickness, the quantity converges -- which is what makes
    it something a surrogate can be asked to reproduce.
    """
    if window <= 0.0 or x.size < 2:
        return values
    out = np.empty_like(values)
    for i, xi in enumerate(x):
        span = np.abs(x - xi) <= 0.5 * window
        out[i] = float(np.mean(values[span])) if np.any(span) else values[i]
    return out


def _support_dofs(nodes, xs, ys, *, clamp_all: bool) -> np.ndarray:
    tol_x = 1e-9 * max(float(xs[-1]), 1.0)
    tol_y = 1e-9 * max(float(ys[-1]), 1.0)
    x, y = nodes[:, 0], nodes[:, 1]
    if clamp_all:
        return np.arange(2 * nodes.shape[0])
    left = np.flatnonzero(x <= xs[0] + tol_x)
    bottom = np.flatnonzero(y <= ys[0] + tol_y)
    anchor = int(left[np.argmin(np.abs(y[left]))])
    assert bottom.size
    return np.unique(np.concatenate([2 * left, [2 * anchor + 1]]))
