"""The pieces of ``benchmarks/geotokens_study.py`` that failed silently and were found by reading the output.

The study drives real training, so these tests exercise only the parts where a mistake produces a plausible-looking
number instead of an error: the residual the gate is given, the assembly of the structured gates, and the model label
a gate report carries.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def _study():
    """The driver as a module, without importing every other benchmark in the folder."""
    name = "geotokens_study_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / "geotokens_study.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def study():
    return _study()


def test_the_residual_given_to_the_gate_is_undivided(study):
    """The gate normalises by the field's undivided first differences, so the Laplacian must be undivided too.

    A divided Laplacian makes the reported residual carry a ``1/h`` that has nothing to do with how well the model
    resolves the equation, which is how the first version of this study reported a residual that doubled when the
    lattice was refined.
    """
    u = np.array([[0.0, 0.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 4.0, 9.0, 0.0],
                  [0.0, 4.0, 16.0, 36.0, 0.0],
                  [0.0, 9.0, 36.0, 81.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0, 0.0]])
    out = study._laplacian_2d(u, t=np.zeros(5), x=np.zeros(5))
    # u = x**2 * y**2 on a unit lattice: d2/dx2 + d2/dy2 = 2y**2 + 2x**2, times h**2 = 1
    assert out[2, 2] == pytest.approx(2 * 4.0 + 2 * 4.0)
    assert out[1, 2] == pytest.approx(2 * 1.0 + 2 * 4.0)


def test_the_residual_scales_as_h_squared(study):
    """An undivided second difference is ``h**2 * d2u``, so doubling the spacing must quadruple it.

    That is the scaling the gate's own normalisation expects. A *divided* Laplacian would be the same number on both
    lattices, which reads as a residual that does not improve with resolution.
    """
    fine = np.add.outer(np.arange(9.0) ** 0, np.arange(9.0) ** 2)   # depends on the second axis only
    coarse = fine[::2, ::2]
    a = study._laplacian_2d(fine, t=np.zeros(9), x=np.zeros(9))
    b = study._laplacian_2d(coarse, t=np.zeros(5), x=np.zeros(5))
    assert np.abs(b[1:4, 1:4]).max() == pytest.approx(4 * np.abs(a[1:8, 1:8]).max())


def test_the_edges_are_left_to_the_boundary_gate(study):
    """A stencil that reached the edge would compare against nothing; the boundary gate owns those points."""
    u = np.arange(25.0).reshape(5, 5)
    out = study._laplacian_2d(u, t=np.zeros(5), x=np.zeros(5))
    assert not out[0, :].any() and not out[-1, :].any()
    assert not out[:, 0].any() and not out[:, -1].any()


def _row(dataset):
    """The documented configuration, as the study builds it for the ablations."""
    from pinneapple_arena.fieldbench.point_operators import GeometryTokenRow

    sample = dataset[dataset.splits["train"][0]]
    return GeometryTokenRow(out_dim=int(np.asarray(sample.values).shape[-1]),
                            extra_dim=int(np.asarray(sample.extra).shape[-1]))


def test_the_structured_gates_ask_three_questions(study, monkeypatch):
    """Boundary and residual must be asked of the model under study, whatever the leaderboard says.

    The first version keyed this block on the leaderboard winner behind a ``hasattr(winner, "model")`` guard; on the
    one family where the gates can be asked the winner had no such attribute, so both gates were silently not run and
    the report showed a section that did not exist.
    """
    import pinneapple_arena.fieldbench.trainer as trainer

    dataset = study._dataset("slab", n_geometries=4, n_conditions=2, seed=0)
    call = {"n": 0}
    reference = trainer.predict_field_model

    def predict_field_model(model, data, ids):
        call["n"] += 1
        return reference(model, data, ids)

    monkeypatch.setattr(trainer, "predict_field_model", predict_field_model)
    subject = _row(dataset)
    ids = list(dataset.splits["test"])[:1]
    report = study._structured_gates("slab", subject, dataset, ids, tolerance=0.05)

    assert report["cases"], "the lattice assembly produced no case, so no gate could be read"
    gates = {g["check_id"]: g for g in report["cases"][0]["gates"]}
    assert set(gates) == {"accuracy", "boundary", "residual"}
    assert gates["boundary"]["detail"].startswith("3 Dirichlet")
    assert all(g["status"] in {"passed", "failed"} for g in gates.values()), "a gate must decide, not abstain"


def test_the_profile_of_the_lattice_is_a_rectangle(study):
    """The structured gates reshape the prediction onto a grid; a mismatched reshape would scramble the field."""
    dataset = study._dataset("slab", n_geometries=4, n_conditions=2, seed=0)
    ids = list(dataset.splits["test"])[:1]
    lattice = study._lattice_cases("slab", dataset, ids)
    points = lattice[ids[0]].points
    xs = np.unique(np.round(points[:, 0], 6))
    ys = np.unique(np.round(points[:, 1], 6))
    assert len(xs) * len(ys) == len(points)
    assert len(xs) >= 8 and len(ys) >= 8


def test_the_accuracy_gate_names_the_model_it_measured(study):
    """A verdict attributed to the wrong row is worse than no verdict."""
    dataset = study._dataset("slab", n_geometries=4, n_conditions=2, seed=0)
    ids = list(dataset.splits["test"])[:1]
    row = _row(dataset)
    report = study._veriphysics("slab", dataset, row, ids, tolerance=0.05, label="not-geotokens")
    assert report["model"] == "not-geotokens"


def test_a_one_block_row_has_no_depth_profile(study):
    """The depth profile asks what each block contributes; a one-block model has one answer, and it is its own score.

    Left to run, the profile of the tuned row printed "block 1 only" and "all blocks" as the same number twice — a
    table that looks like a measurement and says nothing. The row's own score is already in the comparison table, so
    the profile is what must be absent, not the number.
    """
    from pinneapple_arena.fieldbench.point_operators import GeometryTokenRow

    dataset = study._dataset("slab", n_geometries=4, n_conditions=2, seed=0)
    ids = list(dataset.splits["test"])[:2]
    sample = dataset[dataset.splits["train"][0]]
    shape = {"out_dim": int(np.asarray(sample.values).shape[-1]),
             "extra_dim": int(np.asarray(sample.extra).shape[-1])}

    one_block = GeometryTokenRow(blocks=1, **shape)
    four_blocks = GeometryTokenRow(**shape)
    assert study._depth_profile(one_block, dataset, ids) == []
    # the guard must not swallow the documented row: four blocks plus the "all blocks" row
    assert len(study._depth_profile(four_blocks, dataset, ids)) == 5
