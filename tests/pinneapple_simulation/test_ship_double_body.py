"""The double-body resistance route: the case it writes and the resistance it reads off it.

The solver itself is not run here. What is tested is what a wrong sign or a misplaced reference area would break
silently: the case's reference area and domain, and the arithmetic that turns the coefficients of a solved case into
Rt / Cf / (1 + k) and into the checks that decide whether the number may be quoted.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.naval.hull_form import RHO_WATER, HullForm
from pinneapple_simulation.naval.ship_double_body import (
    MESHES,
    SETTLED_TOL,
    YPLUS_RANGE,
    ShipDoubleBody,
)


def _wigley() -> HullForm:
    return HullForm()


def _wigley_case(**kw) -> ShipDoubleBody:
    h = _wigley()
    return ShipDoubleBody(h, speed=h.speed_for_froude(0.30), **kw)


class _Fields:
    """The pieces of a FlowResult this module reads: coefficients and per-face wall data."""

    def __init__(self, CD: float, CDp: float, cf: float, yplus: float, n: int = 2000, cells: int = 12345):
        self.coefficients = {"CD": CD, "CD_pressure": CDp, "CD_friction": CD - CDp, "cells": cells}
        z = np.where(np.arange(n) % 2 == 0, -0.1, 0.1)          # half the faces under the waterline
        self.surface = {"xyz": np.c_[np.zeros(n), np.zeros(n), z], "cf": np.full(n, cf),
                        "yplus": np.full(n, yplus), "area": np.full(n, 1e-4)}


def test_the_reference_area_is_the_wetted_area_so_the_coefficient_is_Ct():
    case = _wigley_case()
    flow = case.flow()
    # both sides of the mirror are wetted: the force is twice the hull's, the area is twice the hull's, Ct is Ct
    assert flow.ref_area == pytest.approx(2 * case.hull.wetted_area)
    assert flow.rho == RHO_WATER and flow.speed == pytest.approx(case.speed)
    assert flow.ref_length == pytest.approx(case.hull.L)
    assert flow.turbulence == "kOmegaSST"


def tmp_path_factory_box(tmp: str = "/tmp"):
    import os
    import tempfile
    d = tempfile.mkdtemp(prefix="db-case-", dir=tmp)
    return os.path.join(d, "case")


def test_the_domain_is_a_tank_around_the_double_body():
    case = _wigley_case()
    flow = case.flow()
    up, down, half_w, half_h = case.domain
    L = case.hull.L
    info = flow.write(str(tmp_path_factory_box()), 1)          # writing the case is enough: no solver is started
    x0, x1, y0, y1, z0, z1 = info["box"]
    h = info["background_cell"]                                   # the box is snapped to whole background cells
    assert x0 == pytest.approx(flow.lo[0] - up * L, abs=h)        # upstream of the stem, downstream of the stern
    assert x1 == pytest.approx(flow.hi[0] + down * L, abs=h)
    assert y0 == pytest.approx(-half_w * L, abs=h)
    assert y1 == pytest.approx(half_w * L, abs=h)
    assert z0 == pytest.approx(-half_h * L, abs=h) and z1 == pytest.approx(half_h * L, abs=h)
    # the mirrored hull must be inside the box, top and bottom, with room over the waterline
    assert z1 > case.hull.T and z0 < -case.hull.T


def test_the_resistance_matches_its_own_coefficient():
    case = _wigley_case()
    f = _Fields(CD=0.0050, CDp=0.0015, cf=0.0033, yplus=120.0)
    r = case.resistance_of(f)
    q = 0.5 * RHO_WATER * case.speed ** 2
    A = case.hull.wetted_area
    assert r["Ct"] == pytest.approx(0.0050)
    assert r["Rt_N"] == pytest.approx(0.0050 * q * A)          # the same number by two routes
    assert r["Rt_N"] == pytest.approx(r["Rt_check_N"])
    assert r["Rp_N"] + r["Rv_N"] == pytest.approx(r["Rt_N"])
    assert r["Rp_N"] == pytest.approx(0.0015 * q * A)
    # Cf is read off the submerged half only: the mirror's faces must not halve the mean
    assert r["Cf_field"] == pytest.approx(0.0033)
    assert r["form_factor"] == pytest.approx(0.0050 / 0.0033)
    assert r["Cf_ittc57"] == pytest.approx(case.hull.ittc57_cf(case.hull.reynolds(case.speed)))
    assert r["yplus_median"] == pytest.approx(120.0)


def test_a_good_run_raises_no_warning_and_a_bad_one_says_why():
    case = _wigley_case()
    ittc = case.hull.ittc57_cf(case.hull.reynolds(case.speed))
    settled = [{"CD": 0.0050} for _ in range(5)]
    good = case.resistance_of(_Fields(CD=0.0050, CDp=0.0015, cf=ittc, yplus=120.0))
    assert case.qa_checks(good, settled) == []
    # wall function outside its band, friction off the line, forces still moving: three separate reasons
    bad = case.resistance_of(_Fields(CD=0.0050, CDp=0.0015, cf=ittc * 0.8, yplus=900.0))
    moving = [{"CD": v} for v in (0.0040, 0.0044, 0.0048, 0.0052)]
    said = " | ".join(case.qa_checks(bad, moving))
    assert "y+" in said and "ITTC-57" in said and "not stopped moving" in said


def test_the_force_history_is_settled_only_when_the_tail_agrees():
    case = _wigley_case()
    flat = [{"CD": 0.0050 + 0.0050 * SETTLED_TOL * 0.2 * (-1) ** i} for i in range(6)]
    assert case.qa_checks(case.resistance_of(_Fields(0.0050, 0.0015, 0.0033, 120.0)), flat) == []
    climbing = [{"CD": v} for v in (0.0040, 0.0045, 0.0050, 0.0055)]
    assert any("not stopped moving" in w for w in
               case.qa_checks(case.resistance_of(_Fields(0.0050, 0.0015, 0.0033, 120.0)), climbing))
    assert case.qa_checks(case.resistance_of(_Fields(0.0050, 0.0015, 0.0033, 120.0)), []) == []


def test_the_meshes_are_a_ladder_and_an_unknown_one_is_refused():
    case = _wigley_case()
    per_len = [ShipDoubleBody(case.hull, case.speed, mesh=m).resolved_mesh()[0] for m in MESHES]
    assert per_len == sorted(per_len) and len(set(per_len)) == len(per_len)
    with pytest.raises(ValueError):
        ShipDoubleBody(case.hull, case.speed, mesh="ultra").resolved_mesh()


def test_a_run_too_fast_for_the_rigid_lid_says_so_before_it_costs_hours():
    h = _wigley()
    hi = ShipDoubleBody(h, speed=h.speed_for_froude(0.55), mesh="L1")
    assert any("Fr" in w for w in hi.check())
    lo = ShipDoubleBody(h, speed=h.speed_for_froude(0.25), mesh="L1")
    assert lo.check() == []
    coarse = ShipDoubleBody(h, speed=h.speed_for_froude(0.25), mesh="L0", layers=0)
    assert coarse.check() == [] or any("y+" in w for w in coarse.check())
    assert YPLUS_RANGE == (30.0, 300.0)
