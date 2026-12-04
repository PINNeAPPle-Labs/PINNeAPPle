"""The AirfRANS case name is the case: the tests hold the decoding to the release's own convention."""
from __future__ import annotations

import json

import pytest

from pinneapple_simulation.pipelines.airfrans_benchmark.identity import (
    AIR_TEMPERATURE_K,
    CaseIdentity,
    air_properties,
    truncated_five_digit,
    truth_forces,
    truth_profiles,
)

FOUR = "airFoil2D_SST_31.534_-3.342_0.303_3.977_17.149"
FIVE = "airFoil2D_SST_89.151_4.462_0.974_4.094_1.0_19.856"


def test_a_four_digit_case_decodes_to_its_section_incidence_and_freestream():
    identity = CaseIdentity.from_name(FOUR)
    assert identity.speed_ms == pytest.approx(31.534)
    assert identity.aoa_deg == pytest.approx(-3.342)
    # the digits are the NACA units: camber in percent, its position in tenths of chord, thickness in percent
    assert identity.camber == pytest.approx(0.00303)
    assert identity.camber_position == pytest.approx(0.3977)
    assert identity.thickness == pytest.approx(0.17149)
    assert identity.reflex is None
    assert not truncated_five_digit(FOUR)


def test_a_five_digit_case_carries_the_reflex_flag():
    identity = CaseIdentity.from_name(FIVE)
    assert identity.reflex == pytest.approx(1.0)
    assert identity.family == "NACA 5-digit"
    assert truncated_five_digit(FIVE)


def test_the_air_is_the_one_the_release_solves_in():
    rho, nu = air_properties()
    assert rho == pytest.approx(1.1839, abs=1e-3)
    assert nu == pytest.approx(1.5498e-5, rel=1e-3)
    identity = CaseIdentity.from_name(FOUR)
    assert identity.temperature_k == AIR_TEMPERATURE_K
    assert identity.reynolds == pytest.approx(31.534 / 1.5498e-5, rel=1e-3)


def test_the_section_is_closed_and_the_designation_is_the_naca_one():
    identity = CaseIdentity.from_name(FOUR)
    loop = identity.loop(n=40)
    assert loop.shape == (2 * 40 + 1, 2)
    assert identity.designation == "0417"      # 0 % camber, at 40 % of the chord, 17 % thick
    assert float(loop[:, 1].max()) > 0.0 > float(loop[:, 1].min())


def test_a_name_that_is_not_a_case_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        CaseIdentity.from_name("cylinder_re3900")
    with pytest.raises(ValueError):
        CaseIdentity.from_name("airFoil2D_SST_30.0_2.0_1.0_12.0")      # one camber digit is not a family


def test_the_truth_is_read_as_published_and_a_missing_case_is_an_error(tmp_path):
    tables = tmp_path / "installed" / "native" / "tables"
    tables.mkdir(parents=True)
    (tables / f"{FOUR}-forces.json").write_text(json.dumps({"columns": {
        "support_id": ["0000000"], "case_ordinal": [0], "cd": [0.011], "cl": [-0.31], "cdv": [0.008]}}))
    forces = truth_forces(str(tmp_path), FOUR)
    assert forces == {"cd": 0.011, "cl": -0.31, "cdv": 0.008}
    with pytest.raises(FileNotFoundError):
        truth_forces(str(tmp_path), FIVE)


def test_the_profiles_come_back_station_by_station(tmp_path):
    cases = tmp_path / "installed" / "profiles" / "cases"
    cases.mkdir(parents=True)
    (cases / f"{FOUR}.json").write_text(json.dumps({"cases": [{"case_id": FOUR, "series": [
        {"panel_id": "velocity_profiles", "station_id": "upper_x_0_25c", "quantity_id": "velocity_x_ratio",
         "coordinate": [0.0, 0.001], "prediction": [0.0, 0.6]}]}]}))
    profiles = truth_profiles(str(tmp_path), FOUR)
    coordinate, values = profiles["upper_x_0_25c:velocity_x_ratio"]
    assert list(coordinate) == [0.0, 0.001]
    assert list(values) == [0.0, 0.6]
