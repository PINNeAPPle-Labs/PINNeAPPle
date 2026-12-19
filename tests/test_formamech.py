"""Contract checks plus a real two-engine, finite-strain reference comparison."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pinneapple_simulation.external_solvers import formamech as fm
from pinneapple_simulation.external_solvers.contract import (
    CaseUnsupported, RunUnusable, SolverCase, get_solver,
)
from pinneapple_veriphysics.ledger import EvidenceLedger


def test_reject_linear_case(tmp_path):
    with pytest.raises(CaseUnsupported):
        get_solver("formamech", workdir=tmp_path).prepare(SolverCase.cantilever())


@pytest.mark.parametrize("bad", [{}, {"min_det_f": 0}, {"converged": False, "reason": "failed"},
                                 {"mesh_id": "other"}, {"nodal_von_mises_mpa": [np.nan]},
                                 {"nodal_displacement": [[0, 1]]}])
def test_fields(bad):
    req = SimpleNamespace(request_id="a", request_hash="h", mesh=SimpleNamespace(mesh_id="m", nodes=[[1, 0, 0]]))
    data = dict(request_id="a", mesh_id="m", backend_name="unit", converged=True,
                nodal_displacement=[[0, 2, 0]], nodal_von_mises_mpa=[3], min_det_f=1, final_residual_norm=0)
    raw = SimpleNamespace(**{**data, **bad})
    if bad:
        with pytest.raises(ValueError):
            fm._convert(req, raw, "test")
    else:
        out = fm._convert(req, raw, "test")
        assert out.coords["x"][0] == .001
        assert out.fields["U"][0, 1] == .002
        assert out.fields["von_mises"][0] == 3e6


def brick_request():
    from formamech.contracts import CanonicalQuantity, MaterialSpec, Unit
    from formamech.fem.backend_3d import DirichletBC3D, FemRequest3D, TractionBC3D
    from formamech.geometry.mesh3d import make_brick_tet4_mesh

    mat = MaterialSpec("brick", "compressible_neo_hookean", {
        "elastic_modulus": CanonicalQuantity(50., Unit.MPA),
        "poisson_ratio": CanonicalQuantity(.3, Unit.ONE),
    })
    return FemRequest3D("extension", make_brick_tet4_mesh(10., 5., 5., 2, 1, 1), mat,
                        (DirichletBC3D("fixed", ("x_min",), ("x", "y", "z"), (0., 0., 0.)),),
                        (TractionBC3D("pull", ("x_max",), (.1, 0., 0.)),))


def test_brick(tmp_path):
    pytest.importorskip("formamech")
    pytest.importorskip("skfem")
    req = brick_request()
    ledger = EvidenceLedger()
    solver = get_solver("formamech", workdir=tmp_path)
    fields = []
    for engine in ("torch-fem-3d", "scikit-fem-3d"):
        solver.prepare(fm.fem_case(req, engine=engine, ledger=ledger))
        solver.run()
        out = solver.results()
        assert ledger.entries[-1].passed
        assert out.scalars["min_det_f"] > 0
        assert out.coords["x"].max() == pytest.approx(.01)
        u = out.fields["U"]
        np.testing.assert_allclose(u[out.coords["x"] == 0], 0, atol=1e-12)
        assert u[out.coords["x"] == .01, 0].mean() > 0
        data = fm.displacement_case(out, points=[[0., 0., 0.]], normals=[[-1., 0., 0.]], geometry_id=0)
        np.testing.assert_array_equal(data.target, u)
        np.testing.assert_allclose(data.query, np.asarray(req.mesh.nodes) / 1000)
        fields.append(u)
    np.testing.assert_allclose(*fields, rtol=1e-5, atol=1e-10)
    import formamech
    failed = replace(formamech.solve_3d(req), converged=False)
    with patch.object(formamech, "solve_3d", return_value=failed):
        solver.run()
    assert ledger.entries[-1].passed is False
    with pytest.raises(RunUnusable):
        solver.results()


def test_bundle_verdict():
    pytest.importorskip("formamech")
    from formamech import bundle
    verdict = {"verdict": "REFUSED", "reason_codes": ["MISSING_PARAMETER"]}
    with patch.object(bundle, "load_bundle", return_value=object()), patch.object(bundle, "predict") as predict:
        predict.return_value.document.return_value = verdict
        assert fm.predict_bundle("unused", {}) == verdict
        assert predict.call_args.kwargs["confidence"] is False


def test_missing_package(tmp_path):
    from importlib.metadata import PackageNotFoundError

    with patch.object(fm, "version", side_effect=PackageNotFoundError("formamech")):
        solver = get_solver("formamech", workdir=tmp_path)
        assert not solver.check_environment().ok
        with pytest.raises(PackageNotFoundError):
            solver.prepare(fm.fem_case(object()))
