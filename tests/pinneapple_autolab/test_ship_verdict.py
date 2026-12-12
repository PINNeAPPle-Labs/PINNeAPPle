"""The parecer: what the evidence of a hull-resistance run supports, and what it does not.

The point of these tests is the one this module exists for -- a good-looking number with no grid convergence and no
approval is *not* validated, and the document says why."""
from __future__ import annotations

import pytest

from pinneapple_autolab.domains.ship import BASELINE
from pinneapple_autolab.domains.ship_verdict import (
    checks_of_run,
    checks_of_surrogate,
    parecer_of_run,
    parecer_of_surrogate,
    profile,
    references_of_run,
)


def _meta(**kw):
    """A run that went well: mesh OK, y+ in range, settled, Cf on the ITTC-57 line."""
    m = {"mesh": "campaign", "end_time": 10.0, "speed": 1.465, "Froude": 0.27, "Re": 4.4e6, "cells": 80921,
         "procs": 8, "seconds": 600.0, "checkmesh": {"ok": True}, "yplus": {"mean": 120.0}, "Rt_settled": 0.01,
         "history": [{"t": 0.5, "Rt": 8.0}, {"t": 5.0, "Rt": 9.5}, {"t": 9.5, "Rt": 9.4}],
         "Cf": 0.00341, "Cf_ittc57": 0.00341, "Ct": 0.0045, "hull": {"L": 3.0}, "case": "runs/x"}
    m.update(kw)
    return m


def test_a_run_without_grid_convergence_is_not_validated():
    p = parecer_of_run(BASELINE, _meta())
    assert p["status"] == "unvalidated"
    assert "grid_convergence" in p["reason"]
    assert p["failures"] == []                       # nothing failed: something was never asked
    assert any("critical quantity" in t.lower() for t in p["not_run"])   # Ct has no reference yet


def test_a_finer_mesh_reference_lets_the_case_reach_review():
    gci = {"gci_pct": 1.2, "limit_pct": 5.0, "ok": True, "finer": "L2"}
    p = parecer_of_run(BASELINE, _meta(gci=gci), finer={"mesh": "L2", "Ct": 0.00455})
    assert p["status"] == "review required"          # the evidence holds; the signature is the engineer's
    assert any("Expert review pending" in t for t in p["not_run"])
    assert p["failures"] == []


def test_a_reference_beyond_its_tolerance_fails_the_case():
    gci = {"gci_pct": 1.2, "limit_pct": 5.0, "ok": True, "finer": "L2"}
    p = parecer_of_run(BASELINE, _meta(gci=gci), finer={"mesh": "L2", "Ct": 0.0060})   # 33 % off the finer mesh
    assert p["status"] == "failed"
    assert any("tolerance" in t.lower() for t in p["failures"])


def test_the_friction_reference_has_its_own_band():
    refs = references_of_run(_meta(Cf=0.00373))      # ~9.4 % above the line: inside the 10 % band, outside a 3 % one
    cf = [r for r in refs if r.evidence_id == "ittc57"][0]
    assert cf.value_pct == pytest.approx(9.4, abs=0.4)
    assert cf.tolerance_pct == 10.0 and cf.within(10.0)   # the friction band is the comparison own, 3 % is not


def test_a_mesh_flagged_by_checkmesh_fails():
    p = parecer_of_run(BASELINE, _meta(checkmesh={"ok": False}))
    assert "mesh_quality" in " ".join(p["failures"]).lower() or p["status"] in ("failed", "unvalidated")


def test_checks_that_could_not_run_are_never_a_pass():
    checks = {c.check_id: c for c in checks_of_run(_meta())}
    assert checks["grid_convergence"].passed is None
    assert checks["mesh_quality"].passed is True
    assert checks["yplus"].passed is True
    assert checks_of_run(_meta(yplus={"mean": 900.0}))[1].passed is False


def test_the_surrogate_parecer_needs_accuracy_domain_and_coverage():
    ok = checks_of_surrogate(fields_error=0.05, scalar_error_pct=1.0, coverage=0.9, in_domain=True)
    assert all(c.passed for c in ok)
    bad = checks_of_surrogate(fields_error=0.4, scalar_error_pct=12.0, coverage=0.5, in_domain=False)
    assert all(c.passed is False for c in bad)
    unknown = checks_of_surrogate(fields_error=None, scalar_error_pct=None, coverage=None, in_domain=None)
    assert all(c.passed is None for c in unknown)


def test_the_surrogate_parecer_states_that_its_reference_is_not_independent():
    p = parecer_of_surrogate(scalar_error_pct=1.5, fields_error=0.06, coverage=0.9, in_domain=True,
                             family="pod_rbf", n_train=24, points=1394)
    assert p["status"] in ("review required", "unvalidated")
    assert p["references"][0]["independent"] is False      # it learned the solver; it does not replace it
    assert p["checks"][0]["passed"] is True               # Ct within 3 %


def test_the_profile_refuses_a_use_without_a_tolerance():
    from pinneapple_veriphysics.usecase import ValidationProfile
    with pytest.raises(ValueError):
        ValidationProfile(name="x", objective="exploratory", primary_metric="Ct", target_error_pct=0.0)
    prof = profile()
    assert prof.target_error_pct == 3.0 and "numerical reference" in prof.reference_evidence
