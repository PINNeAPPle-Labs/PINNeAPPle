"""O estudo de profundidade: o expoente entre duas escalas é aritmética, e o resto é o que ele decide."""
from __future__ import annotations

import json

import pytest

from benchmarks import lpm_depth


def _card(root, family: str, *, held: float, bodies: int, tolerance: float = 0.05,
          locked: float | None = None) -> None:
    directory = root / family / "model"
    directory.mkdir(parents=True, exist_ok=True)
    card = {"dataset": {"n_geometries": bodies, "n_designs": 2 * bodies},
            "held_out": {"relative_l2": held, "tolerance": tolerance,
                         "constant_field_baseline_relative_l2": 0.9}}
    if locked is not None:
        card["locked_test"] = {"relative_l2": locked}
    (directory / "card.json").write_text(json.dumps(card), encoding="utf-8")


def test_quadrupling_the_bodies_and_halving_the_error_is_an_exponent_of_one_half(tmp_path):
    """A conta que o estudo existe para fazer: ``erro ∝ n^(-p)``. 0,20 → 0,10 em 4× de corpos é p = 0,5."""
    _card(tmp_path / "shallow", "pp_algo", held=0.20, bodies=120)
    _card(tmp_path / "deep", "pp_algo", held=0.10, bodies=480)
    document = lpm_depth.compare(tmp_path / "shallow", tmp_path / "deep")
    row = document["rows"][0]
    assert row["exponent"] == pytest.approx(0.5, rel=1e-6)
    assert row["within_tolerance"] is False          # 0,10 contra a tolerância de 0,05
    assert document["median_exponent"] == pytest.approx(0.5)


def test_a_flat_error_is_a_plateau_and_says_so(tmp_path):
    """Dezesseis vezes mais corpos e o mesmo erro: o gargalo não é orçamento de simulação, e a mediana diz isso."""
    _card(tmp_path / "shallow", "pp_plato", held=0.30, bodies=120)
    _card(tmp_path / "deep", "pp_plato", held=0.30, bodies=1920)
    document = lpm_depth.compare(tmp_path / "shallow", tmp_path / "deep")
    assert document["rows"][0]["exponent"] == pytest.approx(0.0, abs=1e-9)
    assert document["median_exponent"] == pytest.approx(0.0, abs=1e-9)
    assert "mais dados não compram" in document["note"]


def test_the_comparison_survives_a_family_that_only_the_deep_run_has(tmp_path):
    """Uma família nova, medida só na escala grande, entra na tabela com a coluna rasa vazia — não some."""
    _card(tmp_path / "deep", "pp_nova", held=0.04, bodies=480)
    document = lpm_depth.compare(tmp_path / "shallow", tmp_path / "deep")
    assert [row["family"] for row in document["rows"]] == ["pp_nova"]
    assert document["rows"][0]["shallow"] is None
    assert document["rows"][0]["exponent"] is None
    assert document["rows"][0]["within_tolerance"] is True
    assert "pp_nova" in lpm_depth.table(document)


def test_the_locked_test_travels_with_the_scale_so_the_comparison_is_not_of_two_different_protocols(tmp_path):
    """O número travado é o que não foi consultado por decisão nenhuma: ele entra na linha, não é recalculado aqui."""
    _card(tmp_path / "shallow", "pp_algo", held=0.20, bodies=120, locked=0.19)
    _card(tmp_path / "deep", "pp_algo", held=0.10, bodies=480, locked=0.11)
    document = lpm_depth.compare(tmp_path / "shallow", tmp_path / "deep")
    assert document["rows"][0]["deep"]["locked"] == pytest.approx(0.11)
    assert document["rows"][0]["shallow"]["locked"] == pytest.approx(0.19)


def test_a_campaign_without_cards_says_it_has_nothing_rather_than_printing_an_empty_table(tmp_path):
    (tmp_path / "deep").mkdir(exist_ok=True)
    document = lpm_depth.compare(tmp_path / "shallow", tmp_path / "deep")
    assert document["rows"] == [] and document["median_exponent"] is None
    assert lpm_depth.table(document) == "nenhuma família medida nas duas escalas"


def test_three_scales_say_whether_the_error_stops_falling(tmp_path):
    """Duas escalas dão a inclinação média; três dizem se ela já achatou — e é isso que decide o próximo orçamento."""
    _card(tmp_path / "a", "pp_algo", held=0.16, bodies=60)
    _card(tmp_path / "b", "pp_algo", held=0.08, bodies=240)     # p = 0,5: cobertura
    _card(tmp_path / "c", "pp_algo", held=0.075, bodies=960)    # e aqui o erro para de cair
    curves = lpm_depth.curve([tmp_path / "a", tmp_path / "b", tmp_path / "c"])
    steps = curves["pp_algo"]["steps"]
    assert len(steps) == 2
    assert steps[0]["exponent"] == pytest.approx(0.5, abs=0.02)
    assert steps[1]["exponent"] < 0.1, steps
    assert [p["n_geometries"] for p in curves["pp_algo"]["points"]] == [60, 240, 960]


def test_two_scales_are_not_a_curve(tmp_path):
    """Com dois pontos não há curva a declarar: quem quiser a curva dá a terceira escala."""
    _card(tmp_path / "a", "pp_algo", held=0.16, bodies=60)
    _card(tmp_path / "b", "pp_algo", held=0.08, bodies=240)
    assert lpm_depth.curve([tmp_path / "a", tmp_path / "b"]) == {}
