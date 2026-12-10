"""FluidsBench presets: the table of datasets, and scoring a case with the benchmark's own reductions."""
import numpy as np
import pytest

from pinneapple_arena.fieldbench.presets import (
    PRESETS,
    describe,
    open_datasets,
    preset,
    score_predictions,
)

pytest.importorskip("pinneapple_arena.fluidsbench")

SUPPORT = {
    "id": "volume-points-v1",
    "domain": "volume",
    "location_definition": {
        "mode": "materialized_table", "format": "json", "artifact_role": "ground_truth_table",
        "support_id_rule": {"kind": "artifact_field", "field": "support_id"},
        "coordinate_fields": ["x", "y", "z"],
        "weight_rule": {"kind": "artifact_field", "artifact_role": "ground_truth_table", "field": "weight"},
        "ordering": "support_id_ascending",
    },
    "quantities": [{"id": "pressure", "unit": "Pa", "components": [
        {"id": "pressure", "target_field": "pressure_true", "target_association": "table_field",
         "prediction_field": "pressure_pred"}]}],
    "metric_bindings": [
        {"metric_id": "pressure_equal_rel_l2", "quantity_id": "pressure", "reduction": "relative_l2_percent",
         "weighting": "uniform", "dataset_weighting": "entities_equal",
         "aggregation": "per_geometry_then_macro_average", "case_evidence": "metric_value"},
    ],
}

CASES = {
    "case-001": {"volume-points-v1": {"columns": {
        "support_id": ["s000", "s001", "s002"], "x": [0.0, 1.0, 2.0], "y": [0.0, 0.0, 0.0], "z": [0.0, 0.0, 0.0],
        "weight": [1.0, 1.0, 1.0], "pressure_true": [1.0, 1.0, 1.0]}}},
}


@pytest.fixture()
def release(tmp_path):
    from pinneapple_arena.fluidsbench import load_support_release, write_support_release

    manifest = write_support_release(tmp_path / "support", release_id="preset-rehearsal-v1", dataset_id="airfrans",
                                     supports=[SUPPORT], cases=CASES)
    return load_support_release(manifest, "standard")


def test_the_table_lists_the_open_datasets_and_their_splits():
    abertos = {p.dataset_id for p in open_datasets()}
    assert {"airfrans", "ahmedml", "drivaerml", "drivaernetplusplus", "windsorml"} <= abertos
    assert preset("airfrans").is_open
    assert "aoa_extrapolation" in preset("airfrans").splits
    assert not preset("vki-ls59").is_open
    assert len(PRESETS) == 10


def test_an_alias_and_an_unknown_name():
    assert preset("DrivAerNet++").dataset_id == "drivaernetplusplus"
    assert preset("ls59").dataset_id == "vki-ls59"
    with pytest.raises(KeyError, match="unknown FluidsBench dataset"):
        preset("navier-stokes-2d")


def test_the_description_renders_both_views():
    texto = describe(only_open=True)
    assert "airfrans" in texto and "vki-ls59" not in texto
    assert "vki-ls59" in describe()


def test_scoring_a_case_uses_the_benchmark_reductions(release):
    resultado = score_predictions(release, {"pressure_pred": (["s000", "s001", "s002"], [1.0, 1.0, 2.0])},
                                  case_id="case-001", support_id="volume-points-v1")
    assert resultado["case_id"] == "case-001"
    assert set(resultado["metric_values"]) == {"pressure_equal_rel_l2"}
    # um dos três pontos erra por 100 %: o rel L2 é sqrt((0 + 0 + 1)/3) em percentagem
    assert resultado["metric_values"]["pressure_equal_rel_l2"] == pytest.approx(100.0 * np.sqrt(1.0 / 3.0))
    assert resultado["coverage"]


def test_predictions_that_do_not_cover_the_support_are_refused(release):
    from pinneapple_arena.fluidsbench import CoverageError
    with pytest.raises((CoverageError, ValueError)):
        score_predictions(release, {"pressure_pred": (["s000"], [1.0])},
                          case_id="case-001", support_id="volume-points-v1")


def test_every_field_has_to_carry_the_same_support(release):
    with pytest.raises(ValueError, match="same support ids"):
        score_predictions(release, {"pressure_pred": (["s000", "s001", "s002"], [1.0, 1.0, 1.0]),
                                    "velocity_pred": (["s002", "s001", "s000"], [0.0, 0.0, 0.0])},
                          case_id="case-001", support_id="volume-points-v1")
