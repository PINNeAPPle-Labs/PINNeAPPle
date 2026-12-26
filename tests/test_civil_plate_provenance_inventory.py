"""Offline evidence-label consistency; no simulation or external dataset reads."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "industrial" / "civil_3d_elastic_plate"
INVENTORY = BENCHMARK / "experimental_provenance.json"


def inventory():
    return json.loads(INVENTORY.read_text(encoding="utf-8"))


def test_existing_reject_and_synthetic_source_are_preserved():
    existing = inventory()["existing_evidence"]
    assert existing["veriphysics_decision"] == "REJECT"
    assert existing["source_kind"] == "PROJECT_NATIVE_SYNTHETIC_SIMULATION"
    assert existing["measured_experiment"] == "NOT_RUN"
    text = (BENCHMARK / "README.md").read_text(encoding="utf-8")
    assert "VeriPhysics **REJECT**" in text
    assert "Project-native synthetic simulation data only." in text


def test_candidate_source_is_a_listing_not_an_assessed_experiment():
    candidate = inventory()["candidate"]
    assert candidate["doi"] == "10.5281/zenodo.11257192"
    assert candidate["record_url"] == "https://zenodo.org/records/11257192"
    assert candidate["listing_license"] == "CC-BY-4.0"
    assert candidate["rights"] == "NOT_ASSESSED"
    assert candidate["specimen_boundary_contract"] == "NOT_ASSESSED"
    assert candidate["independent_validation"] == "NOT_ASSESSED"
    assert candidate["comparison"] == "NOT_RUN"
    assert candidate["data_files_downloaded"] is False


def test_raw_dic_is_not_the_interpolated_or_numerical_data():
    classes = inventory()["candidate"]["listed_files"]
    raw = classes["raw_measured_dic_displacement"]
    derived = classes["interpolated_displacement"]
    numerical = classes["numerical_artifacts"]
    assert raw == ["20231116_displacements_raw.csv"]
    assert derived == ["20231116_displacements_interpolated.csv"]
    assert set(numerical) == {
        "20231116_fem_element_incidences.csv",
        "20231116_fem_node_coordinate.csv",
        "20231116_mcmc_samples_fem.csv",
    }
    assert len(set(raw + derived + numerical)) == len(raw + derived + numerical)
    assert inventory()["candidate"]["measured_stress"] == "NOT_ASSESSED"


def test_required_evidence_boundaries_are_pending():
    candidate = inventory()["candidate"]
    assert candidate["qualification"] == "NOT_ASSESSED"
    pending = candidate["pending_verifications"]
    assert set(pending) == {
        "file_rights_and_attribution",
        "specimen_and_boundary_contract",
        "measurement_units_coordinate_frame_and_uncertainty",
        "independent_source_specimen_and_split_identity",
    }
    assert set(pending.values()) == {"NOT_ASSESSED"}


def test_readme_links_inventory_without_upgrading_verdict():
    text = (BENCHMARK / "README.md").read_text(encoding="utf-8")
    assert "[experimental provenance inventory](experimental_provenance.json)" in text
    assert "NOT_ASSESSED" in text and "NOT_RUN" in text
    assert "VeriPhysics **REJECT**" in text
