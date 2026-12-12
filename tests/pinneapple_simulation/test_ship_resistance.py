"""The hull-resistance case as it is written: the domain, the patches, the layers, the inlet, and the checks that
read a finished run. No OpenFOAM is executed here -- what is asserted is the case a solver would be given."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from pinneapple_simulation.naval.hull_form import HullForm
from pinneapple_simulation.naval.ship_resistance import (
    MESHES,
    ShipResistance,
    hull_template,
    qa_checks,
)


def test_the_domain_contains_the_hull_and_names_every_face():
    sim = ShipResistance()
    lo, hi = sim.bounds()
    V, _ = sim.hull.fluid_domain()[0]["hull"]
    assert lo[0] < V[:, 0].min() and hi[0] > V[:, 0].max()
    assert lo[1] <= V[:, 1].min() and hi[1] >= V[:, 1].max()
    assert lo[2] < V[:, 2].min() and hi[2] > 0.0
    assert hi[0] - lo[0] > (hi[1] - lo[1])          # longer than it is wide: a towing tank, not a box
    assert sim._box() == {"inlet": "x_min", "outlet": "x_max", "atmosphere": "z_max", "bottom": "z_min",
                          "side_left": "y_max", "side_right": "y_min"}


def test_the_case_file_says_what_the_solver_needs(tmp_path):
    sim = ShipResistance(mesh="L0")
    case = str(tmp_path / "case")
    sim.flow().write(case, procs=1)
    block = open(os.path.join(case, "system", "blockMeshDict")).read()
    for name in ("inlet", "outlet", "atmosphere", "bottom", "side_left", "side_right"):
        assert f"    {name} {{ type patch;" in block, name
    assert "background" not in block                  # the hull is the obstacle, the box is the boundary
    snappy = open(os.path.join(case, "system", "snappyHexMeshDict")).read()
    assert "hull.stl" in snappy and "hull" in snappy
    assert 'nSurfaceLayers 2' in snappy               # L0: two prism layers on the hull
    assert "addLayers true" in snappy
    alpha = open(os.path.join(case, "0", "alpha.water")).read()
    inlet = alpha.split("    inlet\n    {")[1].split("}")[0]
    assert "fixedValue" in inlet and "uniform 1" in inlet      # the submerged inlet keeps the level: it is liquid
    air = alpha.split("    inlet_air\n    {")[1].split("}")[0]
    assert "uniform 0" in air                                  # ... and dry air above it, with the same velocity
    outlet = alpha.split("    outlet\n    {")[1].split("}")[0]
    assert "variableHeightFlowRate" in outlet                  # the outlet BC that holds the phase height
    prgh = open(os.path.join(case, "0", "p_rgh")).read()
    assert "zeroGradient" in prgh.split("    outlet\n    {")[1].split("}")[0]
    assert "totalPressure" in prgh.split("    atmosphere\n    {")[1].split("}")[0]
    u = open(os.path.join(case, "0", "U")).read()
    assert "outletPhaseMeanVelocity" in u.split("    outlet\n    {")[1].split("}")[0]
    assert "uniformFixedValue" in u.split("    inlet\n    {")[1].split("}")[0]   # the 2 s ramp, not a step
    fields = json.load(open(os.path.join(case, "pinneapple_free_surface.json")))
    assert fields["level"] == 0.0 and fields["inlet_velocity"]["inlet"] == [sim.speed, 0.0, 0.0]


def test_the_campaign_mesh_is_a_member_of_the_family():
    assert MESHES["campaign"] == MESHES["L1"]
    cells = [MESHES[k]["cell"] for k in ("L0", "L1", "L2")]
    assert cells[0] > cells[1] > cells[2]             # the family refines monotonically
    assert [MESHES[k]["surface_level"] for k in ("L0", "L1", "L2")] == [3, 4, 5]


def test_the_check_before_a_run_names_the_froude_range():
    sim = ShipResistance()
    assert sim.check() == []
    slow = ShipResistance(speed=0.2)
    assert any("Froude" in m for m in slow.check())


def test_the_template_is_the_same_material_points_for_every_hull():
    a = HullForm()
    V, labels, s = hull_template(a)
    assert len(V) == 2 * 41 * 17 and len(labels) == len(V) == len(s)
    assert np.abs(V[:, 1]).max() == pytest.approx(0.5 * a.B, rel=1e-9)
    assert set(labels) <= {"bottom", "bow", "stern", "side"}
    assert (labels == "bow").sum() == (labels == "stern").sum()      # the family is symmetric fore and aft


def test_the_checks_a_resistance_number_needs():
    good = {"checkmesh": {"ok": True}, "cells": 90_000, "yplus": {"mean": 120.0}, "Rt_settled": 0.01,
            "history": [{"t": i * 0.5} for i in range(20)]}
    out = qa_checks(good)
    assert out["passed"] and out["failed"] == []
    bad = dict(good, checkmesh={"ok": False}, yplus={"mean": 900.0}, Rt_settled=0.4)
    out = qa_checks(bad)
    assert not out["passed"]
    assert set(out["failed"]) == {"mesh_ok", "yplus_mean", "Rt_settled"}
    empty = qa_checks({})                              # nothing recorded is never a pass
    assert not empty["passed"] and "mesh_ok" in empty["failed"]


def test_the_absorption_zone_is_off_by_default_and_a_box_at_the_outlet_when_asked():
    """The seiche of a closed tank is why Rt never settles; the zone is what removes it, so its box has to end at the
    outlet, cover the waterline and stay clear of the hull."""
    off = ShipResistance()
    assert off.damping_zone() is None and off.fv_options() is None
    on = ShipResistance(damping=2.0, damping_length=0.15)
    (x0, y0, z0), (x1, y1, z1) = on.damping_zone()
    lo, hi = on.bounds()
    L = on.hull.L
    assert x1 == pytest.approx(hi[0])                                  # flush with the outlet face
    assert x0 == pytest.approx(hi[0] - 0.15 * L)
    assert x0 > 0.5 * L + on.upstream * L * 0.5                        # well downstream of the hull
    assert (y0, y1) == (pytest.approx(lo[1]), pytest.approx(hi[1]))    # full width
    assert z0 == pytest.approx(lo[2])                                  # the whole depth
    assert z1 > 0.0                                                    # and above the waterline, over the crests
    assert z1 < hi[2]
    text = on.fv_options()
    for phrase in ("explicitPorositySource", "geometric", "source  box", "DarcyForchheimer", "d               (2 2 2)"):
        assert phrase in text
    # the case carries the dictionary: the writer must not drop it
    assert on.flow().fv_options == text


def test_a_zone_of_an_unusable_length_is_refused_before_the_run():
    for bad in (0.01, 0.9):
        assert any("damping_length" in w for w in ShipResistance(damping=2.0, damping_length=bad).check())
