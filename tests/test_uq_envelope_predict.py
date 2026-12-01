"""The applicability envelope and the one ``predict()`` contract: the flag fires outside the training envelope, the
fallback is audited, the envelope travels with the model as a file, and virtual_ccx uses the same gate."""
import json
import os

import numpy as np
import pytest

from pinneapple_analysis.uncertainty.applicability import ApplicabilityDomain
from pinneapple_analysis.uncertainty.heads import EnsembleHead
from pinneapple_analysis.uncertainty.prediction import GuardedPredictor, OutsideEnvelope, Prediction


def _designs(n: int = 300, seed: int = 0):
    """Designs inside a known box; the model is a smooth function of the two parameters."""
    rng = np.random.default_rng(seed)
    return rng.uniform([0.1, 0.0], [0.3, 90.0], (n, 2))


def _head(names=("H", "angle_deg")):
    """A three-member ensemble of the same smooth law, named like the inputs."""
    return EnsembleHead([lambda X, k=k: 3e-3 * np.asarray(X)[:, 0] ** 3 + 1e-5 * (np.asarray(X)[:, 1] + 10 * k)
                         for k in (-1.0, 0.0, 1.0)], level=0.9, name="beam ROM ensemble")


# ---------------------------------------------------------------------------------------------- envelope
def test_check_flags_outside_the_box_and_grows_with_the_extrapolation():
    X = _designs()
    domain = ApplicabilityDomain.fit(X, names=["H", "angle_deg"], level=0.99)
    probe = np.array([[0.2, 45.0], [0.5, 45.0], [3.0, 45.0]])
    ok, dist = domain.check(probe)
    assert ok[0] and not ok[1] and not ok[2]
    assert dist[0] < dist[1] < dist[2]                     # the distance grows with the extrapolation
    a = domain.assess(probe)
    assert a["status"][1] == "outside" and a["out_of_range"][1] == ["H"]
    assert domain.dim == 2 and domain.n_ref == len(X)


def test_hull_rejects_a_combination_the_box_accepts():
    """Both parameters in their training range, but never together: only the hull sees it."""
    u = np.linspace(0, 1, 300)
    X = np.c_[0.1 + 0.2 * u, 90 * u] + np.random.default_rng(1).normal(0, 0.002, (300, 2))
    domain = ApplicabilityDomain.fit(X, names=["H", "angle_deg"], level=0.99)
    on_band = X[150:151]                                   # a design the model was fitted on
    off_band = np.array([[0.12, 85.0]])                    # in range for both, 70 degrees off the band
    assert domain.in_hull(on_band)[0] and not domain.in_hull(off_band)[0]
    assert domain.assess(off_band)["status"][0] != "outside"   # the range gate alone lets it through
    ok, _ = domain.check(np.vstack([on_band, off_band]))
    assert ok[0] and not ok[1]


def test_envelope_is_saved_next_to_the_model_and_read_back_identically(tmp_path):
    X = _designs()
    domain = ApplicabilityDomain.fit(X, names=["H", "angle_deg"], bounds={"H": (0.0, 0.4)}, level=0.99)
    path = domain.save(str(tmp_path / "model_envelope.json"))
    stored = json.load(open(path))
    assert stored["n_ref"] == len(X) and stored["bounds_source"].startswith("declared validity range")
    assert len(stored["reference"]) == len(X)
    back = ApplicabilityDomain.load(path)
    probe = np.array([[0.2, 45.0], [0.45, 45.0], [0.1, 90.0]])
    np.testing.assert_array_equal(back.check(probe)[0], domain.check(probe)[0])
    np.testing.assert_allclose(back.check(probe)[1], domain.check(probe)[1])
    assert back.to_dict() == domain.to_dict()
    with pytest.raises(RuntimeError, match="no reference inputs"):
        ApplicabilityDomain(names=["a"], lo=np.zeros(1), hi=np.ones(1), center=np.zeros(1), scale=np.ones(1),
                            k=5, level=0.99, threshold=0.5, n_ref=10, bounds_source="").save(str(tmp_path / "x.json"))


# ---------------------------------------------------------------------------------------------- predict()
def test_predict_refuses_without_a_solver_and_records_the_refusal(tmp_path):
    domain = ApplicabilityDomain.fit(_designs(), names=["H", "angle_deg"], level=0.99)
    audit = str(tmp_path / "audit" / "fallbacks.jsonl")
    predictor = GuardedPredictor(_head(), domain, audit_path=audit)
    good = np.array([[0.2, 45.0], [0.21, 50.0]])
    out = predictor.predict(good)
    assert isinstance(out, Prediction) and out.count("model") == 2 and out.count("refused") == 0
    assert np.all(np.isfinite(out.value)) and np.all(out.upper > out.lower)
    assert predictor.audit == []                          # nothing to audit: every case was in domain
    assert not os.path.exists(audit)
    bad = np.vstack([good, [0.9, 45.0]])
    with pytest.raises(OutsideEnvelope, match="1 of 3 cases outside"):
        predictor.predict(bad)
    assert predictor.audit[-1]["event"] == "refused" and predictor.audit[-1]["rows"] == [2]
    assert json.loads(open(audit).read().strip())["action"] == "refuse"


def test_predict_calls_the_solver_and_logs_one_record_per_fallback(tmp_path):
    domain = ApplicabilityDomain.fit(_designs(), names=["H", "angle_deg"], level=0.99)
    audit = str(tmp_path / "fallbacks.jsonl")
    calls = []

    def fem(X):                                            # the "high-fidelity" answer for the routed cases
        calls.append(np.array(X))
        return 3e-3 * np.asarray(X)[:, 0] ** 3, np.full(len(X), 1e-7)

    predictor = GuardedPredictor(_head(), domain, solver=fem, audit_path=audit)
    X = np.array([[0.2, 45.0], [0.22, 30.0], [0.9, 45.0], [-1.0, 45.0]])
    out = predictor.predict(X)
    assert out.count("model") == 2 and out.count("solver") == 2
    assert [len(c) for c in calls] == [2]                  # the solver saw only the cases the model refused
    np.testing.assert_allclose(out.value[2], 3e-3 * 0.9 ** 3)
    assert np.all(np.isfinite(out.std[~out.in_domain]))
    np.testing.assert_array_equal(out.in_domain, [True, True, False, False])
    assert out.to_dict()["from_solver"] == 2 and len(out.to_dict()["out_of_domain"]) == 2
    records = [json.loads(line) for line in open(audit)]
    assert len(records) == 1 and records[0]["event"] == "fallback"
    assert records[0]["action"] == "solver" and records[0]["solver"] == "fem"
    assert records[0]["rows"] == [2, 3] and records[0]["status"] == ["outside", "outside"]
    assert records[0]["out_of_range_variables"] == [["H"], ["H"]]
    assert len(predictor.audit) == 1


def test_predict_nan_mode_keeps_the_flagged_cases_in_the_batch():
    domain = ApplicabilityDomain.fit(_designs(), names=["H", "angle_deg"], level=0.99)
    predictor = GuardedPredictor(_head(), domain, on_out_of_domain="nan")
    out = predictor.predict(np.array([[0.2, 45.0], [2.0, 45.0]]))
    assert out.source.tolist() == ["model", "refused"]
    assert np.isnan(out.value[1]) and np.isnan(out.upper[1]) and np.isfinite(out.value[0])
    with pytest.raises(ValueError, match="needs a solver"):
        GuardedPredictor(_head(), domain, on_out_of_domain="solver")


def test_prediction_coverage_is_measured_on_the_cases_the_model_answered():
    domain = ApplicabilityDomain.fit(_designs(), names=["H", "angle_deg"], level=0.99)
    predictor = GuardedPredictor(_head(), domain)
    X = np.array([[0.2, 45.0], [0.25, 20.0]])
    out = predictor.predict(X)
    truth = 3e-3 * X[:, 0] ** 3 + 1e-5 * X[:, 1]           # the middle member: inside the ensemble width
    assert out.covered(truth) == 1.0


# ---------------------------------------------------------------------------------------------- virtual ccx
def test_virtual_ccx_uses_a_fitted_envelope_and_writes_the_audit_trail(tmp_path):
    from pinneapple_simulation.external_solvers.calculix import (
        OutOfEnvelope,
        cantilever_hex_mesh,
        predict_to_frd,
        write_inp,
    )
    from pinneapple_simulation.external_solvers.calculix.virtual_ccx import design_vector
    from pinneapple_simulation.external_solvers.calculix.virtual_ccx import main as virtual_main

    L, B, H, P, E = 1.0, 0.1, 0.1, 1000.0, 210e9
    m = cantilever_hex_mesh(L, B, H, nx=4, ny=2, nz=2, element_type="C3D20R")
    tip = m.nsets["TIP"]
    m.boundary = [("FIXED", 1, 3, 0.0)]
    m.cloads = [(str(n), 3, -P / len(tip)) for n in tip]
    path = write_inp(m, str(tmp_path / "beam.inp"))
    base = design_vector(m, m.node_array()[1])
    rng = np.random.default_rng(0)
    rows = np.array([[base[k] for k in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax", "E", "load")]])
    scale = np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 5e10, 200.0])
    reference = rows + rng.uniform(-1, 1, (400, 8)) * scale
    domain = ApplicabilityDomain.fit(reference, names=list(design_vector(m, m.node_array()[1])),
                                     level=0.99, hull=False)
    assert domain.check(rows)[0][0]                        # the case the model was declared for is in domain

    class Fitted:
        __name__ = "fitted_beam"
        applicability = domain

        def __call__(self, model, coords):
            x = coords[:, 0]
            w = P * x ** 2 * (3 * L - x) / (6 * E * B * H ** 3 / 12)
            return {"DISP": np.stack([0 * x, 0 * x, -w], 1)}

    assert os.path.exists(predict_to_frd(path, Fitted()))
    m.E = 70e9                                             # aluminium: far outside the fitted box of moduli
    write_inp(m, path)
    with pytest.raises(OutOfEnvelope, match="outside the fitted envelope"):
        predict_to_frd(path, Fitted())
    # the CLI refuses the same case and leaves a line in the audit trail
    import sys
    sys.modules["fitted_beam_mod"] = type("M", (), {"predictor": Fitted()})
    assert virtual_main(["-i", str(tmp_path / "beam"), "--predictor", "fitted_beam_mod:predictor"]) == 2
    rec = json.loads(open(tmp_path / "beam.audit.jsonl").read().strip())
    assert rec["event"] == "refused" and rec["action"] == "refuse" and "envelope" in rec["reason"]
