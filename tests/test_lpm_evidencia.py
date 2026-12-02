"""O índice da evidência: o que ele lê de um cartão, e o que ele recusa publicar.

O índice existe para que os números medidos fiquem no repositório mesmo quando os pesos ficam fora. Isso cria duas
obrigações que estes testes fixam: ler um cartão antigo sem inventar campo que ele não tem, e nunca copiar o que a
licença proíbe — peso, dataset e campo `.npy`.
"""
from __future__ import annotations

import json

from benchmarks.lpm_evidencia import linhas, markdown


def _card(path, *, family="pp_fake", held=None, reference=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    card = {"schema": "pinneapple.lpm.family_card/1", "created_at": "2026-11-30T00:00:00+00:00",
            "family": {"name": family, "tolerance": 0.05, "reference": reference or {"name": "uma fórmula",
                                                                                    "non_commercial": False}},
            "dataset": {"n_geometries": 40, "n_designs": 120, "seed": 0},
            "split": {"holdout_fraction": 0.25, "locked_fraction": 0.0},
            "training": {"epochs": 350, "seconds": 10.0, "device": "cpu"},
            "held_out": held or {"relative_l2": 0.04, "constant_field_baseline_relative_l2": 0.9,
                                 "tolerance": 0.05, "within_tolerance": True},
            "trust": {"decision": "not_verified_until_independent_review"}}
    path.write_text(json.dumps(card), encoding="utf-8")
    return path


def test_a_card_is_read_into_a_row_with_the_numbers_that_matter(tmp_path):
    run = tmp_path / "pp_fake"
    _card(run / "model" / "card.json")
    rows = linhas([tmp_path])
    assert len(rows) == 1
    row = rows[0]
    assert row["family"] == "pp_fake"
    assert row["held_out_relative_l2"] == 0.04 and row["baseline_relative_l2"] == 0.9
    assert row["n_geometries"] == 40 and row["epochs"] == 350
    assert row["trust"] == "not_verified_until_independent_review"


def test_a_card_from_before_the_basis_record_says_so_instead_of_assuming_the_verdict(tmp_path):
    """Um cartão antigo não tem `tolerance_basis`: o índice mostra "não declarada" em vez de supor que o veredicto
    é sobre o agregado ao lado dele — que é exatamente a leitura que fazia o cartão do carro parecer contraditório."""
    _card(tmp_path / "pp_fake" / "model" / "card.json")
    row = linhas([tmp_path])[0]
    assert row["tolerance_basis"] is None
    texto = markdown([row], [tmp_path])
    assert "não declarada" in texto
    assert "anterior ao registro da base" in texto


def test_the_recorded_basis_travels_into_the_index(tmp_path):
    _card(tmp_path / "pp_car" / "model" / "card.json", family="pp_car",
          held={"relative_l2": 0.2004, "relative_l2_within_basis": 0.1658, "constant_field_baseline_relative_l2": 0.88,
                "tolerance": 0.17, "within_tolerance": True, "within_tolerance_aggregate": False,
                "tolerance_basis": "inside_envelope"})
    row = linhas([tmp_path])[0]
    assert row["tolerance_basis"] == "inside_envelope" and row["within_tolerance_aggregate"] is False
    texto = markdown([row], [tmp_path])
    assert "envelope (0.1658)" in texto and "agregado não" in texto


def test_only_numbers_cards_and_figures_travel_never_weights_or_datasets(tmp_path):
    run = tmp_path / "pp_wing"
    _card(run / "model" / "card.json", family="pp_wing",
          reference={"name": "SHIFT-Wing", "licence": "CC-BY-NC-4.0", "non_commercial": True})
    (run / "model" / "model.pt").write_bytes(b"peso")
    (run / "dataset").mkdir()
    (run / "dataset" / "field.npy").write_bytes(b"campo")

    rows = linhas([tmp_path])
    index = json.dumps(rows)
    assert "model.pt" not in index and "field.npy" not in index
    assert rows[0]["non_commercial"] is True and rows[0]["licence"] == "CC-BY-NC-4.0"


def test_a_directory_without_cards_is_a_row_with_the_reason_not_an_empty_index(tmp_path):
    rows = linhas([tmp_path / "nao-existe"])
    assert len(rows) == 1 and "não existe" in rows[0]["error"]
    assert "nenhum" in linhas([tmp_path])[0]["error"]
