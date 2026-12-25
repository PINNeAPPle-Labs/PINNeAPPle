import numpy as np
import pytest

from examples.industrial_lpm.advanced_mechanics import _lumped_mass
from examples.industrial_lpm.full_ship import (
    DENSITY,
    GEOMETRY,
    OPERATING,
    cargo_ship_geometry,
    design,
)
from examples.industrial_lpm.full_ship_refinement import (
    independent_hex,
    independent_vm,
    refine_hull,
)
from examples.industrial_lpm.industrial_geometry import validate_hex


def mid(d):
    return {k: (a + b) / 2 for k, (a, b) in d.items()}


def test_shape_mass_and_face_semantics():
    m, t, w, d, s = cargo_ship_geometry(mid(GEOMETRY))
    mass = _lumped_mass(m, DENSITY).sum()
    for factor in (2, 3):
        a, b, wet, deck, fixed = refine_hull(m, t, w, d, s, factor)
        assert len(a.cells) == factor * len(m.cells)
        assert np.array_equal(a.nodes[: len(m.nodes)], m.nodes)
        assert np.array_equal(b, np.repeat(t, factor))
        assert wet.any() and deck.any() and not np.any(wet & deck)
        assert np.array_equal(fixed[: len(m.nodes)], s) and not fixed[len(m.nodes) :].any()
        assert _lumped_mass(a, DENSITY).sum() == pytest.approx(mass, rel=1e-12)
        assert np.array_equal(a.nodes.min(0), m.nodes.min(0)) and np.array_equal(
            a.nodes.max(0), m.nodes.max(0)
        )
        assert len(design(mid(GEOMETRY), mid(OPERATING), axial_refinement=factor)[1].cells) == len(
            a.cells
        )


def test_independent_affine_hex_exact_energy():
    p = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
            [2.0, 0.0, 4.0],
            [2.0, 3.0, 4.0],
            [0.0, 3.0, 4.0],
        ]
    )
    mesh = validate_hex(p, np.arange(8)[None, :])
    young = 70e9
    nu = 0.3
    # Uniform uniaxial stress plane on a volume, exact affine displacement.
    stress = 1e6
    eps = stress / young
    u = p * np.array([eps, -nu * eps, -nu * eps])
    f, energy, volume = independent_hex(mesh, u, young, nu)
    assert volume == pytest.approx(24.0, rel=1e-12)
    assert energy == pytest.approx(0.5 * stress * eps * 24, rel=1e-12)
    assert np.linalg.norm(f.sum(axis=0)) < 1e-8
    assert f[p[:, 0] == 2, 0].sum() == pytest.approx(stress * 12, rel=1e-12)
    assert independent_vm(np.array([[stress, 0, 0, 0, 0, 0]]))[0] == pytest.approx(stress)
