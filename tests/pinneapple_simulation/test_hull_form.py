"""The parametric hull family: the Wigley corner, the closed forms against the mesh, and the fluid domain.

No OpenFOAM here: these are the geometry and hydrostatics the resistance case is built from, which is where a wrong
sign or a leaking surface would never be noticed again."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_simulation.naval.hull_form import (
    NU_WATER,
    HullForm,
    beta_rel,
    section_mean,
    sections,
    waterline,
    waterline_mean,
)


def _manifold(V, F) -> list[tuple[int, int]]:
    """Directed edges that are not each matched by exactly one opposite. Empty means watertight and outward."""
    E: dict[tuple[int, int], int] = {}
    for t in F:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            E[(int(a), int(b))] = E.get((int(a), int(b)), 0) + 1
    return [e for e, n in E.items() if n != 1 or E.get((e[1], e[0]), 0) != 1]


def _volume(V, F) -> float:
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)


def test_beta_means_match_their_integrals():
    # int_0^1 (1 - s**k)**a ds = (1/k) B(1/k, a + 1), checked against a quadrature
    for a, k in ((1.0, 2.0), (0.5, 3.0), (2.5, 4.0)):
        s = np.linspace(0.0, 1.0, 200_001)
        numeric = float(np.trapezoid((1.0 - s ** k) ** a, s))
        assert waterline_mean(a, k) == pytest.approx(numeric, rel=2e-6)
    for n, e in ((1.0, 2.0), (2.0, 2.0), (1.5, 3.0)):
        eta = np.linspace(0.0, 1.0, 200_001)
        numeric = float(np.trapezoid((1.0 - eta ** e) ** (1.0 / n), eta))
        assert section_mean(n, e) == pytest.approx(numeric, rel=2e-6)
    assert beta_rel(0.5, 0.5) == pytest.approx(math.pi, rel=1e-12)


def test_the_wigley_hull_is_the_corner_of_the_family():
    """L = 3 m, B = 0.3 m, T = 0.1875 m, Cb = 4/9: the model hull towing tanks have measured for decades."""
    w = HullForm()
    assert (w.B, w.T) == pytest.approx((0.3, 0.1875))
    assert w.cm == pytest.approx(2.0 / 3.0, rel=1e-9)
    assert w.cp == pytest.approx(2.0 / 3.0, rel=1e-9)
    assert w.a == pytest.approx(1.0, rel=1e-6)          # (1 - s^2)^a with a = 1 is the Wigley waterline
    assert w.volume == pytest.approx(0.075, rel=1e-12)
    s, eta = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    textbook = 0.5 * 0.3 * (1.0 - s ** 2) * (1.0 - eta ** 2)      # Wigley's closed form
    assert np.allclose(w.half_breadth(s, eta), textbook, atol=1e-15)


def test_the_same_form_is_the_ittc_breakdown():
    w = HullForm()
    re = w.reynolds(1.63, NU_WATER)
    assert re == pytest.approx(1.63 * 3.0 / NU_WATER)
    assert w.ittc57_cf(1e7) == pytest.approx(0.075 / 25.0, rel=1e-12)    # log10(Re) - 2 = 5 at Re = 1e7
    assert w.ittc57_cf(re) == pytest.approx(0.0034, abs=2e-4)
    assert w.froude(w.speed_for_froude(0.3)) == pytest.approx(0.3, rel=1e-12)


@pytest.mark.parametrize("kw", [{}, {"L": 3.0, "L_B": 6.0, "B_T": 3.0, "cb": 0.55, "fullness": 2.0},
                                {"L": 3.0, "L_B": 7.0, "B_T": 3.5, "cb": 0.70, "fullness": 2.5,
                                 "section_exponent": 3.0}])
def test_the_surface_is_closed_and_encloses_the_displacement(kw):
    h = HullForm(**kw)
    V, F = h.surface()
    assert _manifold(V, F) == []
    assert _volume(V, F) == pytest.approx(h.volume, rel=0.01)
    # out of the waterline: nothing below the keel, nothing above the deck
    assert V[:, 2].min() == pytest.approx(-h.T, rel=1e-12)
    assert V[:, 2].max() == pytest.approx(0.0, abs=1e-12)
    assert np.abs(V[:, 1]).max() == pytest.approx(0.5 * h.B, rel=2e-2)   # the widest station is on a coarse mesh
    assert h.check() == []


def test_a_truncated_tip_is_still_watertight():
    h = HullForm()
    V, F = h.surface(tip=0.02)
    assert _manifold(V, F) == []
    assert _volume(V, F) == pytest.approx(h.volume, rel=0.02)


def test_fuller_hulls_are_full_and_still_closed():
    cbs = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    cm, cp = [], []
    for cb in cbs:
        h = HullForm(L=3.0, L_B=6.5, B_T=3.0, cb=cb, fullness=2.0)
        assert h.cm == pytest.approx(section_mean(2.0, 2.0))
        assert h.cp == pytest.approx(cb / h.cm)
        cm.append(h.cm)
        cp.append(h.cp)
        assert h.check() == []
    assert cp == sorted(cp)                       # a fuller block coefficient fills the waterline
    assert len(set(cm)) == 1                      # the sections are the same family for every one of them


def test_a_block_coefficient_beyond_the_sections_is_refused():
    with pytest.raises(ValueError, match="must be inside"):
        HullForm(cb=0.95, fullness=1.0)            # cm = 2/3: no waterline can give 0.95
    with pytest.raises(ValueError, match="positive"):
        HullForm(L=0.0)


def test_the_waterline_and_the_sections_are_the_offsets_table():
    h = HullForm(L_B=6.0, B_T=3.0, cb=0.55, fullness=2.0)
    w = waterline(h, n=401)
    assert np.abs(w[:, 1]).max() == pytest.approx(0.5 * h.B, rel=1e-3)
    assert w[:, 2].max() == 0.0 and w[:, 2].min() == 0.0
    eta = np.linspace(0.0, 1.0, 20_001)
    half = np.interp(eta, eta, h.half_breadth(np.zeros_like(eta), eta))
    assert 2.0 * np.trapezoid(half, eta * h.T) == pytest.approx(h.sectional_area(0.0), rel=1e-6)
    sec = sections(h, n_stations=5, n_points=9)
    assert len(sec) == 5 and all(v.shape == (9, 3) for v in sec.values())


def test_the_fluid_domain_holds_the_hull_and_has_a_role_for_every_face():
    h = HullForm()
    regions, roles, info = h.fluid_domain(1.63)
    assert set(regions) == {"inlet", "outlet", "atmosphere", "bottom", "side_left", "side_right", "hull"}
    assert set(roles) == set(regions)
    assert roles["inlet"] == "inlet" and roles["hull"] == "wall" and roles["bottom"] == "slip"
    box = {k: v for k, v in regions.items() if k != "hull"}
    every = np.concatenate([v for v, _ in box.values()])
    hull = regions["hull"][0]
    assert every[:, 0].min() < hull[:, 0].min() and every[:, 0].max() > hull[:, 0].max()
    assert every[:, 2].min() < -h.T and every[:, 2].max() > 0.0
    assert info["inlet_velocity"] == (1.63, 0.0, 0.0)
    assert info["ref_area"] == pytest.approx(h.midship_area)
    assert info["Froude"] == pytest.approx(0.3, abs=1e-3)
    for name, (V, F) in box.items():              # each box face is a closed-enough patch: every edge two triangles
        assert len(F) == 2, name


def test_the_domain_is_bigger_ahead_and_behind_than_to_the_side():
    h = HullForm()
    regions, _, _ = h.fluid_domain(1.0, upstream=1.5, downstream=4.0, half_width=1.5)
    hull = regions["hull"][0]
    every = np.concatenate([v for k, (v, _) in regions.items() if k != "hull"]).min(0)
    assert every[0] < hull[:, 0].min()
    assert regions["outlet"][0][:, 0].min() > hull[:, 0].max() + 3.0 * h.L   # downstream is the longest way out


def test_the_double_body_is_the_hull_and_its_mirror_and_still_watertight():
    """The rigid-lid route meshes the hull and its image welded along the waterline: same displacement twice, no
    deck between them, and a closed surface or snappyHexMesh will happily mesh through the gap."""
    h = HullForm()
    V, F = h.surface_double_body(n_stations=61, n_sections=20)
    assert _manifold(V, F) == []
    # the mirror doubles the volume and puts the mirrored keel as far above the waterline as the keel is below it
    assert _volume(V, F) == pytest.approx(2 * h.volume, rel=0.01)
    assert V[:, 2].max() == pytest.approx(-V[:, 2].min(), rel=1e-9)
    assert V[:, 2].max() == pytest.approx(h.T, rel=0.05)
    # no triangle lies flat in the waterline plane: the deck is what the mirror replaces
    flat = np.all(np.abs(V[F][:, :, 2]) < 1e-12, axis=1)
    assert not flat.any()
