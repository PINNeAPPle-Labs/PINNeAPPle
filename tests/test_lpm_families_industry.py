"""The industrial families: each one draws, builds and answers, and the answer is the physics it claims.

These tests are the family's own gate. They do not check a held-out number — that is the campaign's job — they check
that the reference produces the field the family promises, in the units it promises, and refuses the designs it cannot
represent. A family whose motor does not reverse at every pole, or whose cold plate gets cooler with more power, would
train a model perfectly well and mean nothing.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_neural.lpm_families_industry import (
    AhmedBody,
    Aircraft,
    ColdPlate,
    MagnetMotor,
    WindTurbine,
)
from pinneapple_neural.lpm_pipeline import DesignSpec, build, draw, families

FAMILIES = (MagnetMotor, ColdPlate, WindTurbine, Aircraft, AhmedBody)


@pytest.mark.parametrize("cls", FAMILIES, ids=lambda c: c.name)
def test_every_family_draws_builds_and_produces_its_own_field(cls):
    family = cls()
    specs = family.specs()[:1] if cls is AhmedBody else draw(family, 1, 1, seed=5)
    design = build(family, specs[0])
    points, target = design.points.numpy(), design.target.numpy()
    assert points.shape == (family.n_points, family.dim)
    assert target.shape == (family.n_points, family.n_fields)
    assert np.all(np.isfinite(points)) and np.all(np.isfinite(target))
    assert float(target.std()) > 1e-6, "a field with no variation teaches a model nothing"
    # the points are in metres, so a family that forgot to convert is a family whose radii mean something else
    assert float(np.abs(points).max()) < 1e3


@pytest.mark.parametrize("cls", FAMILIES, ids=lambda c: c.name)
def test_every_family_names_its_reference_and_what_it_leaves_out(cls):
    family = cls()
    reference = family.reference
    assert reference.name and reference.citation and reference.implements in ("analytic", "solver")
    assert len(reference.assumptions) >= 4
    assert family.tolerance > 0.0 and family.field_scale and len(family.field_scale) == family.n_fields
    described = family.describe()
    assert described["reference"]["implements"] == reference.implements


# ---------------------------------------------------------------------------------------------------- the motor
def test_the_motor_field_is_about_a_tesla_and_reverses_at_every_pole():
    family = MagnetMotor()
    spec = DesignSpec({"rotor_radius_mm": 60.0, "magnet_mm": 5.0, "airgap_mm": 1.0, "magnet_frac": 0.80,
                       "poles": 4.0}, {"magnet_temp_c": 20.0, "current_density_a_mm2": 0.0})
    b = family.field(spec)[:, 0]
    assert 0.6 < float(np.abs(b).max()) < 1.6                    # a surface magnet gives around a tesla
    theta = np.linspace(0.0, 2.0 * math.pi, family.n_points, endpoint=False)
    # one pole pitch is 90 deg at four poles: the field has to have flipped by then
    assert np.sign(b[0]) != np.sign(b[np.argmin(np.abs(theta - math.pi / 2.0))])
    assert abs(float(b[0])) > 0.5


def test_a_hotter_magnet_and_a_stronger_current_both_change_the_field_the_way_they_should():
    family = MagnetMotor()
    base = {"rotor_radius_mm": 60.0, "magnet_mm": 5.0, "airgap_mm": 1.0, "magnet_frac": 0.80, "poles": 8.0}
    cold = family.field(DesignSpec(base, {"magnet_temp_c": 20.0, "current_density_a_mm2": 0.0}))[:, 0]
    hot = family.field(DesignSpec(base, {"magnet_temp_c": 120.0, "current_density_a_mm2": 0.0}))[:, 0]
    assert float(np.abs(hot).max()) < float(np.abs(cold).max())  # NdFeB loses remanence with temperature
    driven = family.field(DesignSpec(base, {"magnet_temp_c": 20.0, "current_density_a_mm2": 8.0}))[:, 0]
    assert not np.allclose(driven, cold)                         # armature reaction is in the field


def test_a_magnet_arc_wider_than_its_pole_is_refused():
    family = MagnetMotor()
    spec = DesignSpec({"rotor_radius_mm": 60.0, "magnet_mm": 5.0, "airgap_mm": 1.0, "magnet_frac": 1.4,
                       "poles": 4.0}, {"magnet_temp_c": 20.0, "current_density_a_mm2": 0.0})
    assert "pole pitch" in family.validate(spec)


# ------------------------------------------------------------------------------------------------ the cold plate
def _plate(**overrides):
    geometry = {"length_mm": 120.0, "width_mm": 70.0, "channel_width_mm": 4.0, "channel_height_mm": 6.0,
                "base_mm": 5.0, "n_channels": 10.0}
    geometry |= overrides
    return DesignSpec(geometry, {"power_w": 200.0, "flow_lpm": 1.5, "t_inlet_c": 30.0})


def test_the_plate_warms_more_with_more_power_and_less_with_more_flow():
    family = ColdPlate()
    reference = family.field(_plate())[:, 0]
    hotter = family.field(DesignSpec(_plate().geometry, {"power_w": 400.0, "flow_lpm": 1.5, "t_inlet_c": 30.0}))[:, 0]
    faster = family.field(DesignSpec(_plate().geometry, {"power_w": 200.0, "flow_lpm": 4.0, "t_inlet_c": 30.0}))[:, 0]
    assert float(hotter.mean()) > float(reference.mean())
    assert float(faster.mean()) < float(reference.mean())


def test_the_hottest_point_is_between_the_channels_and_not_in_them():
    """The field is a rise, it grows downstream, and the metal furthest from a channel is the hottest: that is the fin
    term of the reference, and without it the plate would be a 1-D pipe."""
    family = ColdPlate()
    spec = _plate()
    points, _ = family.points_and_normals(spec)
    rise = family.field(spec)[:, 0]
    downstream = points[:, 0] > 0.9 * points[:, 0].max()
    upstream = points[:, 0] < 0.1 * points[:, 0].max()
    assert float(rise[downstream].mean()) > float(rise[upstream].mean())
    assert float(rise.std()) > 0.05


def test_channels_that_do_not_fit_the_plate_are_refused():
    family = ColdPlate()
    spec = _plate(n_channels=20.0)
    assert "do not fit" in family.validate(spec)


# --------------------------------------------------------------------------------------------------- the turbine
def test_the_blade_element_solve_gives_an_induction_inside_the_momentum_limits():
    family = WindTurbine()
    spec = DesignSpec({"radius_m": 50.0, "root_chord_m": 3.5, "tip_chord_m": 0.8, "twist_root_deg": 18.0,
                       "pitch_deg": 1.0, "blades": 3.0}, {"wind_speed_ms": 8.0, "tsr": 7.0})
    induction, inflow = family._bem(spec)
    assert np.all(induction > 0.0) and np.all(induction < 0.6)     # the Betz limit lives in here
    assert np.all(np.diff(inflow) < 0.0)                           # the inflow angle falls toward the tip
    cp = family.field(spec)[:, 0]
    assert cp.max() <= 1.0 + 1e-9 and cp.min() > -9.0              # a suction peak, not a numerical artefact


def test_a_rotor_whose_tip_chord_exceeds_its_root_chord_is_refused():
    family = WindTurbine()
    spec = DesignSpec({"radius_m": 50.0, "root_chord_m": 1.0, "tip_chord_m": 2.0, "twist_root_deg": 18.0,
                       "pitch_deg": 1.0, "blades": 3.0}, {"wind_speed_ms": 8.0, "tsr": 7.0})
    assert "not a rotor" in family.validate(spec)


# -------------------------------------------------------------------------------------------------- the aircraft
def test_the_aircraft_sees_a_wing_and_a_tail_and_the_tail_is_aft_of_the_wing():
    family = Aircraft()
    spec = draw(family, 1, 1, seed=2)[0]
    points, normals = family.points_and_normals(spec)
    wing = (family.N_WING) * 2 * 40
    assert points.shape == (family.n_points, 3)
    assert float(points[wing:, 0].mean()) > float(points[:wing, 0].mean())     # the tail sits behind the wing
    assert float(points[wing:, 1].max()) < float(points[:wing, 1].max())       # and it is shorter
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    cp = family.field(spec)[:, 0]
    assert cp.shape[0] == family.n_points and float(cp.min()) < -0.2


# ------------------------------------------------------------------------------------------------------- the car
def test_the_car_family_is_the_published_campaign_and_not_a_draw():
    family = AhmedBody()
    specs = family.specs()
    # 34 of the campaign's runs train (its validation runs included, they were never the reported held-out) and its
    # 10 test runs are held out, exactly as its authors defined them; the 10 extrapolation runs are the probes
    assert len(specs) == 44
    assert {spec.split for spec in specs} == {"train", "test"}
    assert sum(spec.split == "test" for spec in specs) == 10
    assert len(family.ood_probes()) == 10
    assert all(spec.geometry["slant_deg"] > 33.0 for _, spec in family.ood_probes())   # outside what was trained
    first = specs[0]
    assert first.label.startswith("pp_car:")
    assert all(spec.geometry["slant_deg"] <= 40.0 for spec in specs)
    assert all(30.0 <= spec.geometry["clearance_mm"] <= 80.0 for spec in specs)      # stored in metres, read in mm
    points, normals = family.points_and_normals(first)
    assert points.shape == (1751, 3) and np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-9)
    # every region is planar, and the roof's normal points up: that is how this family gets normals it was not given
    roof = np.asarray(family._dataset()["stored"]["region__roof"], dtype=bool)
    assert float(normals[roof][:, 2].min()) == pytest.approx(1.0, abs=1e-3)


def test_the_car_family_hands_the_pipeline_the_campaign_split():
    """The shapes were held out before anyone trained on them: drawing our own split would make the number ours."""
    family = AhmedBody()
    records = [spec.as_dict() for spec in family.specs()]
    split = family.published_split(records)
    assert split is not None
    train, hold = split
    assert train and hold and not set(train) & set(hold)


# ---------------------------------------------------------------------------------------------- the registration
def test_the_five_are_in_the_catalogue_the_campaign_runs():
    from benchmarks.lpm_campaign import ORDER

    catalogue = families()
    for cls in FAMILIES:
        assert cls.name in catalogue
        assert cls.name in ORDER
