"""Parametric hull forms: one analytic family of displacement hulls, its hydrostatics, its closed surface and the
fluid domain a resistance computation needs.

The half-breadth is a product of a waterline curve and a section curve::

    y(s, eta) = (B/2) * W(s) * S(eta),   s = 2x/L in [-1, 1],   eta = -z/T in [0, 1]

    W(s) = (1 - |s|**k)**a        the waterline (plan) curve
    S(eta) = (1 - eta**e)**(1/n)  the section curve, shared by every station

so the hull is a *separable* form: the block coefficient is the product of the two means, ``Cb = mean(W) * mean(S)``,
the prismatic coefficient is ``Cp = mean(W)`` and the midship coefficient is ``Cm = mean(S)``, every one of them in
closed form through the Euler beta function. For a target ``Cb`` the waterline fullness ``a`` is solved for, so a
design is described by quantities a naval architect reads directly: length, L/B, B/T, Cb and speed (Froude number).

``k = 2, a = 1, n = 1, e = 2`` is exactly the classical **Wigley** hull, ``y = (B/2)(1 - s^2)(1 - eta^2)``, the
form used for decades as a towing-tank and CFD validation case (Wigley 1941; ITTC resistance tests). The family
therefore contains that validation case at one corner, and full hulls (``n > 1`` for U-shaped sections, ``a > 1``
for fuller waterlines) elsewhere.

What it is not: no bow flare, no transom, no skeg, no bulb, no LCB shift (every form here is symmetric fore and aft,
LCB at midship), and the deck is the waterline plane. Those are the usual next parameters; each one costs its own
geometry work, and none of them is needed to make a resistance surrogate.

    hull = HullForm(L=3.0, L_B=10.0, B_T=1.6, cb=4.0 / 9.0)      # the Wigley model
    hull.volume, hull.wetted_area, hull.waterplane_area           # hydrostatics, mesh-free and mesh-based
    V, F = hull.surface(n_stations=80, n_sections=24)             # closed, outward, watertight
    regions, roles = hull.fluid_domain(speed=1.5)                 # what FreeSurfaceFlow meshes

References: Wigley, W.C.S. (1941) *Calculated and measured wave resistance of a series of forms defined
algebraically*; the family's closed-form hydrostatics follow from the beta integral
``int_0^1 (1 - u**p)**q du = (1/p) B(1/p, q + 1)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

__all__ = ["HullForm", "RHO_WATER", "NU_WATER", "beta_rel", "waterline_mean", "section_mean",
           "fluid_domain", "sections", "waterline"]

RHO_WATER = 998.2          # kg/m3, fresh water at 20 C (ITTC 7.5-02-01-03)
NU_WATER = 1.004e-6        # m2/s, same

MAX_STATIONS = 400
MAX_SECTIONS = 200


def beta_rel(p: float, q: float) -> float:
    """Relative beta function ``B(p, q) = Gamma(p) Gamma(q) / Gamma(p + q)``, by log-gamma (positive p, q)."""
    if p <= 0 or q <= 0:
        raise ValueError(f"beta_rel: arguments must be positive, got ({p}, {q})")
    return math.exp(math.lgamma(p) + math.lgamma(q) - math.lgamma(p + q))


def waterline_mean(a: float, k: float) -> float:
    """``mean over s in [0, 1] of (1 - s**k)**a``: the half-breadth mean along the length."""
    return beta_rel(1.0 / k, a + 1.0) / k


def section_mean(n: float, e: float) -> float:
    """``mean over eta in [0, 1] of (1 - eta**e)**(1/n)``: the section-area mean over the draft."""
    return beta_rel(1.0 / e, 1.0 + 1.0 / n) / e


@dataclass(frozen=True)
class HullForm:
    """A separable hull: length ``L`` (m), ``L_B`` = L/B, ``B_T`` = B/T, block coefficient ``cb``, and the three shape
    exponents (``waterline_exponent`` k, ``fullness`` n, ``section_exponent`` e; see the module docstring).

    The defaults are the Wigley model hull used in towing tanks: L = 3 m, B = 0.3 m, T = 0.1875 m, Cb = 4/9, which
    is ``L_B = 10``, ``B_T = 1.6``, k = 2, n = 1, e = 2. ``wb`` (m/s) and ``nu`` are not part of the form; speed enters
    through :meth:`froude` and :meth:`reynolds`."""
    L: float = 3.0
    L_B: float = 10.0
    B_T: float = 1.6
    cb: float = 4.0 / 9.0
    waterline_exponent: float = 2.0        # k
    fullness: float = 1.0                  # n: 1 = V-shaped Wigley sections, > 1 fuller (U-shaped)
    section_exponent: float = 2.0          # e: vertical exponent of the section curve

    def __post_init__(self):
        if self.L <= 0:
            raise ValueError(f"HullForm: L must be positive, got {self.L}")
        if self.L_B <= 0 or self.B_T <= 0:
            raise ValueError(f"HullForm: L_B and B_T must be positive, got ({self.L_B}, {self.B_T})")
        if self.waterline_exponent <= 0 or self.fullness <= 0 or self.section_exponent <= 0:
            raise ValueError("HullForm: shape exponents must be positive")
        # Cp = mean(W) must be in (0, 1) and Cm = mean(S) in (0, 1): Cb has to fit between them
        cm = self.cm
        if not 0.0 < self.cb < cm:
            raise ValueError(f"HullForm: cb = {self.cb} must be inside (0, {cm:.4f}): the waterline cannot be "
                             f"fuller than 1 with these section exponents")

    # ------------------------------------------------------------------ dimensions
    @property
    def B(self) -> float:
        """Beam (m)."""
        return self.L / self.L_B

    @property
    def T(self) -> float:
        """Draft (m)."""
        return self.B / self.B_T

    @property
    def half_length(self) -> float:
        return 0.5 * self.L

    # ------------------------------------------------------------------ coefficients
    @property
    def cm(self) -> float:
        """Midship section coefficient: the section-area mean."""
        return section_mean(self.fullness, self.section_exponent)

    @property
    def cp(self) -> float:
        """Prismatic coefficient: ``cb / cm``, i.e. the waterline mean."""
        return self.cb / self.cm

    @property
    def a(self) -> float:
        """Waterline fullness exponent that realises ``cb`` with the section exponents of this form."""
        return _solve_waterline(round(self.cp, 12), float(self.waterline_exponent))

    # ------------------------------------------------------------------ hydrostatics
    @property
    def volume(self) -> float:
        """Displacement volume (m3): ``cb L B T``."""
        return self.cb * self.L * self.B * self.T

    @property
    def waterplane_area(self) -> float:
        """Waterplane area (m2): ``cp L B``."""
        return self.cp * self.L * self.B

    @property
    def midship_area(self) -> float:
        """Immersed midship section area (m2): ``cm B T``."""
        return self.cm * self.B * self.T

    @property
    def wetted_area(self) -> float:
        """Wetted surface below z = 0 (m2), from a fine quadrature of the parametric surface (not the display mesh)."""
        return float(self._wetted_area(240, 80))

    # ------------------------------------------------------------------ conditions
    def froude(self, speed: float) -> float:
        """Froude number ``U / sqrt(g L)`` (g = 9.81)."""
        return float(speed) / math.sqrt(9.81 * self.L)

    def speed_for_froude(self, fr: float) -> float:
        """Speed (m/s) at Froude number ``fr``."""
        return float(fr) * math.sqrt(9.81 * self.L)

    def reynolds(self, speed: float, nu: float = NU_WATER) -> float:
        """Reynolds number on the length."""
        return float(speed) * self.L / nu

    def ittc57_cf(self, re: float) -> float:
        """ITTC-57 (1957) skin-friction line ``0.075 / (log10(Re) - 2)**2``: the friction the whole field is compared
        against, and the standard naval-architecture breakdown of measured resistance into friction and the rest."""
        if re <= 0:
            raise ValueError(f"ittc57_cf: Re must be positive, got {re}")
        return 0.075 / (math.log10(re) - 2.0) ** 2

    # ------------------------------------------------------------------ shape
    def half_breadth(self, s, eta):
        """Half-breadth (m) at ``s`` (along the length, -1 stern ... +1 bow) and ``eta`` (0 waterline ... 1 keel)."""
        s = np.clip(np.asarray(s, float), -1.0, 1.0)
        eta = np.clip(np.asarray(eta, float), 0.0, 1.0)
        w = np.power(np.maximum(1.0 - np.abs(s) ** self.waterline_exponent, 0.0), self.a)
        sec = np.power(np.maximum(1.0 - eta ** self.section_exponent, 0.0), 1.0 / self.fullness)
        return 0.5 * self.B * w * sec

    def waterline_half_breadth(self, s):
        """Half-beam of the waterline (m) at ``s``."""
        return self.half_breadth(s, np.zeros_like(np.asarray(s, float)))

    def sectional_area(self, s):
        """Immersed area (m2) of the section at ``s``: ``B T W(s) mean(S)``."""
        s = np.asarray(s, float)
        return self.B * self.T * np.power(np.maximum(1.0 - np.abs(np.clip(s, -1, 1)) ** self.waterline_exponent, 0.0),
                                          self.a) * self.cm

    def _wetted_area(self, n_stations: int = 240, n_sections: int = 80) -> float:
        """Wetted area by Gauss-Legendre quadrature over (s, eta) of the parametric surface, |dA| = |r_s x r_eta|."""
        s, ws = np.polynomial.legendre.leggauss(n_stations)
        eta, we = np.polynomial.legendre.leggauss(n_sections)
        eta = 0.5 * (eta + 1.0)                     # [0, 1]
        we = 0.5 * we
        S, E = np.meshgrid(s, eta, indexing="ij")
        h = 1e-6
        dPs = (self._points(S + h, E) - self._points(S - h, E)) / (2 * h)
        dPe = (self._points(S, np.clip(E + h, 0, 1)) - self._points(S, np.clip(E - h, 0, 1))) / (2 * h)
        jac = np.linalg.norm(np.cross(dPs, dPe), axis=-1)      # dA/ds/deta
        return 2.0 * float((jac * np.outer(ws, we)).sum())     # two sides

    def _points(self, s, eta) -> np.ndarray:
        """Surface points (..., 3) in the hull frame: x amidships at 0, z = 0 at the waterline, y >= 0."""
        s, eta = np.broadcast_arrays(np.asarray(s, float), np.asarray(eta, float))
        return np.stack([0.5 * self.L * s, self.half_breadth(s, eta), -self.T * np.clip(eta, 0.0, 1.0)], axis=-1)

    # ------------------------------------------------------------------ mesh
    def surface(self, n_stations: int = 81, n_sections: int = 24,
                tip: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
        """Closed, watertight, outward-oriented triangulation of the hull plus its deck at the waterline (z = 0).

        ``n_stations`` points along the length, ``n_sections + 1`` points from the waterline down to the keel.
        Watertight by construction: vertices on the centreplane (the keel line, the deck centreline) are emitted once
        and shared by the two sides.

        ``tip`` truncates the stem and the stern: the stations run over ``|s| <= 1 - tip`` and each end is closed by a
        vertical cap. A vessel with a knife-edge stem has a line, not a surface, at the ends, and a triangulation of it
        is degenerate there (zero-area and duplicated triangles, which no surface check accepts and which leak cells
        through snappyHexMesh). ``tip`` = 0.002 shortens the hull by 0.2 % of L and gives each end a cap 0.1 % of the
        beam wide, far below the boundary-layer and the wave resolution of any mesh that follows."""
        n_stations, n_sections = int(n_stations), int(n_sections)
        if not 3 <= n_stations <= MAX_STATIONS or not 2 <= n_sections <= MAX_SECTIONS:
            raise ValueError(f"surface: n_stations in [3, {MAX_STATIONS}] and n_sections in [2, {MAX_SECTIONS}]")
        if not 0.0 <= tip < 0.1:
            raise ValueError(f"surface: tip must be in [0, 0.1), got {tip}")
        si = -np.cos(np.linspace(0.0, math.pi, n_stations)) * (1.0 - float(tip))   # dense at both ends
        ej = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_sections + 1)))       # 0 waterline ... 1 keel
        pts = self._points(si[:, None], ej[None, :])                        # (n_stations, n_sections+1, 3), y >= 0
        keep: list[list[float]] = []
        ids: dict[tuple, int] = {}

        def add(p) -> int:
            keep.append([float(p[0]), float(p[1]), float(p[2])])
            return len(keep) - 1

        def hull_vid(i: int, j: int, sign: int) -> int:
            p = pts[i, j]
            on_centre = abs(p[1]) < 1e-12
            key = (i, j) if on_centre else (i, j, sign)
            if key not in ids:
                ids[key] = add([p[0], 0.0 if on_centre else sign * p[1], p[2]])
            return ids[key]

        def deck_cid(i: int) -> int:
            key = ("deck", i)
            if key not in ids:
                ids[key] = add([0.5 * self.L * si[i], 0.0, 0.0])
            return ids[key]

        F: list[list[int]] = []
        for i in range(n_stations - 1):
            for sign in (1, -1):
                for j in range(n_sections):                    # hull: outward normal away from the centreplane
                    a, b = hull_vid(i, j, sign), hull_vid(i + 1, j, sign)
                    c, d = hull_vid(i + 1, j + 1, sign), hull_vid(i, j + 1, sign)
                    tris = [[a, b, c], [a, c, d]]
                    F.extend(tris if sign > 0 else [t[::-1] for t in tris])
                e0, e1 = hull_vid(i, 0, sign), hull_vid(i + 1, 0, sign)
                c0, c1 = deck_cid(i), deck_cid(i + 1)
                tris = [[c0, e1, e0], [c0, c1, e1]]            # deck: normal +z on the +y side
                F.extend(tris if sign > 0 else [t[::-1] for t in tris])
        F.extend(_tip_caps(hull_vid, deck_cid, n_stations, n_sections, keep, add))
        V, F = _weld(np.asarray(keep, float), np.asarray(F, np.int64))
        if _signed_volume(V, F) < 0:
            F = F[:, ::-1]
        return V, F

    def surface_double_body(self, n_stations: int = 81, n_sections: int = 24,
                            tip: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
        """The closed solid a *double-body* (rigid lid) resistance case needs: the hull and its mirror image about the
        waterline, with no deck between them.

        This is the same physical model as a symmetry plane at z = 0 and it needs no symmetry patch, no freeboard and
        no special snappy type: the flow simply sees the mirrored hull, and the waterline plane is a plane of symmetry
        by construction. What it gives up is the free surface -- the waves of the real case are replaced by their
        image, so the wave resistance is not in the answer (see
        :mod:`pinneapple_simulation.naval.ship_double_body`)."""
        V, F = self.surface(n_stations, n_sections, tip=tip)
        # The deck cap is the set of triangles whose three corners all sit on the waterline: a wall in the single-body
        # case, an interior sheet here. It goes -- from both halves, or its rim would be an edge shared by three
        # triangles.
        keep = ~np.all(V[F][:, :, 2] >= -1e-12, axis=1)
        F = F[keep]
        mir = V.copy()                                     # the mirror image, welded to the waterline ring in _weld
        mir[:, 2] = -mir[:, 2]
        return _weld(np.concatenate([V, mir], axis=0), np.concatenate([F, F[:, ::-1] + len(V)], axis=0))

    def check(self) -> list[str]:
        """Geometric consistency, in words: watertight, outward, and the mesh hydrostatics against the closed forms
        (volume, waterplane area, midship area) within the discretisation error of the display mesh."""
        issues: list[str] = []
        V, F = self.surface()
        edges: dict[tuple[int, int], int] = {}
        for t in F:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                k = (min(a, b), max(a, b))
                edges[k] = edges.get(k, 0) + 1
        bad = [k for k, n in edges.items() if n != 2]
        if bad:
            issues.append(f"surface not closed or non-manifold: {len(bad)} edges not shared by exactly two triangles")
        vol = _signed_volume(V, F)
        if vol <= 0:
            issues.append("surface encloses no positive volume (inward normals)")
        elif abs(vol - self.volume) > 0.02 * self.volume:
            issues.append(f"mesh volume {vol:.6g} m3 against cb L B T = {self.volume:.6g} m3 "
                          f"({100 * (vol / self.volume - 1):+.2f} %, more than the 2 % a display mesh may miss)")
        deck = _deck_area(V, F)
        if abs(deck - self.waterplane_area) > 0.02 * self.waterplane_area:
            issues.append(f"waterplane area {deck:.6g} m2 against cp L B = {self.waterplane_area:.6g} m2")
        if not np.all(np.isfinite(V)):
            issues.append("non-finite vertex coordinates")
        return issues

    # ------------------------------------------------------------------ domain
    def fluid_domain(self, speed: float = 1.5, *, upstream: float = 1.5, downstream: float = 4.0,
                     half_width: float = 1.5, below: float = 1.0, above: float = 0.5,
                     n_stations: int = 81, n_sections: int = 24):
        """The fluid domain around the hull, as the ``regions``/``roles`` pair :class:`FreeSurfaceFlow` meshes.

        One box in lengths ``L``: ``upstream`` ahead of the stem, ``downstream`` behind the stern, ``half_width`` to
        each side, ``below`` under the keel and ``above`` over the waterline. Every box face is its own region so it can
        take its own role; the hull is the wall. Returns ``(regions, roles, info)`` where ``info`` carries the
        reference quantities a resistance coefficient needs and the inlet velocity."""
        V, F = self.surface(n_stations, n_sections)
        regions = fluid_domain(self, upstream=upstream, downstream=downstream, half_width=half_width, below=below,
                              above=above, hull_mesh=(V, F))
        roles = {"inlet": "inlet", "outlet": "outlet", "atmosphere": "atmosphere", "hull": "wall",
                 "bottom": "slip", "side_left": "slip", "side_right": "slip"}
        info = {"speed": float(speed), "inlet_velocity": (float(speed), 0.0, 0.0), "level": 0.0,
                "ref_area": self.midship_area, "ref_length": self.L,
                "froude": self.froude(speed), "Froude": self.froude(speed), "reynolds": self.reynolds(speed),
                "Re": self.reynolds(speed)}
        return regions, roles, info


def _solve_waterline(target: float, k: float) -> float:
    """The exponent ``a`` with ``mean_W(a, k) = target``, by bisection on a monotone bracket (mean_W falls with a)."""
    return _solve_waterline_cached(float(target), float(k))


@lru_cache(maxsize=1024)
def _solve_waterline_cached(target: float, k: float) -> float:
    from scipy.optimize import brentq
    lo, hi = 1e-4, 60.0
    if not waterline_mean(hi, k) < target < waterline_mean(lo, k):
        raise ValueError(f"no waterline exponent gives a waterline mean of {target} for k = {k}")
    return float(brentq(lambda a: waterline_mean(a, k) - target, lo, hi, xtol=1e-10, maxiter=200))


def _signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    """Volume enclosed by a triangulated surface through the divergence theorem (positive when outward)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _deck_area(V: np.ndarray, F: np.ndarray) -> float:
    """Area of the triangles lying in the deck plane z = 0 (the waterplane)."""
    z = V[F][:, :, 2]
    deck = np.all(np.abs(z) < 1e-12, axis=1)
    tri = V[F[deck]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return float(0.5 * np.linalg.norm(n, axis=1).sum())


def _weld(V: np.ndarray, F: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Merge exactly coincident vertices, drop degenerate triangles, and drop a triangle that repeats another one.

    All three happen at the stem and the stern, where a station lies on the centreplane: the keel and the deck
    centreline are shared by the two sides, so a triangle built from shared vertices appears twice (once per side)
    and slivers of zero area appear between near-keel points. A duplicated sliver would leave an edge traversed twice
    in the same direction, which is what a non-manifold check sees first."""
    if len(V) == 0:
        return V, F
    key = np.round(V / max(tol, 1e-15)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(first), np.int64)
    rank[order] = np.arange(len(first))
    newF = rank[inverse][F]
    good = (newF[:, 0] != newF[:, 1]) & (newF[:, 1] != newF[:, 2]) & (newF[:, 0] != newF[:, 2])
    newF = newF[good]
    seen: set[tuple[int, ...]] = set()
    keep: list[np.ndarray] = []
    for t in newF:
        k = tuple(sorted(int(v) for v in t))
        if k not in seen:
            seen.add(k)
            keep.append(t)
    return V[first][order], np.asarray(keep, np.int64) if keep else np.zeros((0, 3), np.int64)


def _tip_caps(hull_vid, deck_cid, n_stations: int, n_sections: int, keep: list[list[float]],
              add) -> list[list[int]]:
    """The two vertical caps that close the truncated stem and stern: a fan from the section's centroid to its
    outline, with every triangle's normal pointing away from the hull (``-x`` at the stern, ``+x`` at the bow)."""
    out: list[list[int]] = []
    for i, axis in ((0, -1), (n_stations - 1, 1)):
        outline = [hull_vid(i, j, 1) for j in range(n_sections, -1, -1)]      # keel -> waterline, +y side
        outline.append(deck_cid(i))                                          # across the deck
        outline += [hull_vid(i, j, -1) for j in range(0, n_sections + 1)]     # waterline -> keel, -y side
        loop: list[int] = []
        for v in outline:                                                    # drop repeated vertices of the loop
            if not loop or loop[-1] != v:
                loop.append(v)
        if len(loop) > 1 and loop[0] == loop[-1]:
            loop.pop()
        if len(loop) < 3:
            continue
        P = np.asarray([keep[v] for v in loop], float)
        centre = add(P.mean(0))
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            if a == b:
                continue
            n = np.cross(np.asarray(keep[b]) - np.asarray(keep[a]),
                         np.asarray(keep[centre]) - np.asarray(keep[a]))
            if abs(n[0]) < 1e-18:                                            # sliver: no area facing the flow
                continue
            out.append([centre, a, b] if n[0] * axis > 0 else [centre, b, a])
    return out


def waterline(hull: HullForm, n: int = 201) -> np.ndarray:
    """The waterline as a polyline (n, 3) from stern to bow at z = 0, both sides."""
    s = np.linspace(-1.0, 1.0, int(n))
    half = hull.waterline_half_breadth(s)
    xs = 0.5 * hull.L * s
    P = np.stack([xs, half, np.zeros_like(xs)], axis=-1)
    Q = np.stack([xs[::-1], -half[::-1], np.zeros_like(xs)], axis=-1)
    return np.concatenate([P, Q], axis=0)


def sections(hull: HullForm, n_stations: int = 11, n_points: int = 41) -> dict[float, np.ndarray]:
    """Section curves ``{s: (n, 3)}`` over the half breadth, for drawing and for the midship check."""
    out = {}
    for s in np.linspace(-1.0, 1.0, int(n_stations)):
        eta = np.linspace(0.0, 1.0, int(n_points))
        p = hull._points(np.full_like(eta, s), eta)
        out[round(float(s), 6)] = np.stack([p[:, 0], p[:, 1], p[:, 2]], axis=-1)
    return out


def fluid_domain(hull: HullForm, *, upstream: float = 1.5, downstream: float = 4.0, half_width: float = 1.5,
                 below: float = 1.0, above: float = 0.5,
                 hull_mesh: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The six box faces of the fluid domain plus the hull, as ``{region: (V, F)}`` with outward normals.

    ``upstream``, ``downstream``, ``half_width``, ``below``, ``above`` in lengths ``L``, measured from the hull: the
    stem is at ``x = +L/2``, the waterline at ``z = 0``. ``hull_mesh`` is a ``(V, F)`` pair to use as the wall
    (default: ``hull.surface()``); pass one already computed to keep the mesh and the domain on one triangulation."""
    HV, HF = hull_mesh if hull_mesh is not None else hull.surface()
    x0, x1 = -0.5 * hull.L - upstream * hull.L, 0.5 * hull.L + downstream * hull.L
    y1 = half_width * hull.L
    z0 = -hull.T - below * hull.L
    z1 = above * hull.L

    def quad(p, q, r, s, flip=False) -> tuple[np.ndarray, np.ndarray]:
        V = np.array([p, q, r, s], float)
        F = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
        F = F[:, ::-1] if flip else F
        return V, F

    # outward normals away from the fluid: inlet faces -x, outlet +x, bottom -z, atmosphere +z, sides +-y
    regions = {
        "inlet": quad((x0, -y1, z0), (x0, y1, z0), (x0, y1, z1), (x0, -y1, z1)),
        "outlet": quad((x1, -y1, z0), (x1, y1, z0), (x1, y1, z1), (x1, -y1, z1), flip=True),
        "atmosphere": quad((x0, -y1, z1), (x1, -y1, z1), (x1, y1, z1), (x0, y1, z1)),
        "bottom": quad((x0, -y1, z0), (x1, -y1, z0), (x1, y1, z0), (x0, y1, z0), flip=True),
        "side_left": quad((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)),
        "side_right": quad((x0, -y1, z0), (x1, -y1, z0), (x1, -y1, z1), (x0, -y1, z1), flip=True),
        "hull": (HV, HF),
    }
    return regions
