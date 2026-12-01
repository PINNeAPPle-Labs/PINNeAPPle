"""A diferença entre o erro de treino e o de teste, as sondas formais e o que decide lendo só a validação.

Três afirmações que o cartão faz e que precisam de código por trás: (1) o erro no **treino** é medido com a mesma
conta do held-out, e não deduzido da perda — a perda carrega a escala do alvo e o peso do bootstrap; (2) toda família
que declara uma caixa tem **sondas formais** de extrapolação, geradas do próprio contrato, e uma sonda que passe é
falso negativo contado; (3) o limiar do alarme é calibrado na validação e o teste travado não participa de decisão
nenhuma.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pinneapple_neural.lpm_pipeline as pipeline                     # noqa: E402
from pinneapple_neural.lpm_pipeline import FieldFamily                # noqa: E402


class _Bar(FieldFamily):
    """Uma família mínima com caixa declarada: dois parâmetros, um campo que depende dos dois."""

    name = "pp_generalization_bar"
    dim = 2
    field_names = ("cp",)
    field_units = ("-",)
    geometry_params = {"length_m": (0.5, 1.5)}
    operating_params = {"alpha_deg": (-4.0, 12.0)}
    n_points = 12

    def points_and_normals(self, spec):
        n = 12
        x = np.linspace(0.0, spec.geometry["length_m"], n)
        return np.stack([x, np.zeros(n)], axis=1), np.tile(np.array([[0.0, 1.0]]), (n, 1))

    def field(self, spec):
        x = np.linspace(0.0, 1.0, 12)
        return (spec.operating["alpha_deg"] * x ** 2)[:, None]


class _Corpus(_Bar):
    """A forma de uma família de acervo: a geometria é o índice de um caso, não um número que se empurra."""

    name = "pp_generalization_corpus"
    geometry_params = {"case": (0.0, 10.0)}


def test_every_declared_parameter_gets_a_formal_probe_and_each_one_is_outside_the_box():
    probes = _Bar().extrapolation_probes(margin=0.25)
    nomes = [name for name, _ in probes]
    assert len(probes) == 2 and any("length_m" in n for n in nomes) and any("alpha_deg" in n for n in nomes)
    for _, spec in probes:
        valores = {**spec.geometry, **spec.operating}
        fora = [v for v in valores.values() if v is not None]
        assert fora, "a sonda tem de preencher o projeto"
    alpha = next(spec for name, spec in probes if "alpha_deg" in name)
    assert alpha.operating["alpha_deg"] > 12.0                 # 12 + 0.25 * 16 = 16
    comprimento = next(spec for name, spec in probes if "length_m" in name)
    assert comprimento.geometry["length_m"] > 1.5


def test_a_corpus_family_has_no_formal_probe_because_its_geometry_is_a_case_index():
    assert _Corpus().extrapolation_probes() == []


def test_a_probe_is_built_through_the_same_conversion_as_a_drawn_design(tmp_path, monkeypatch):
    """Uma família que deriva chaves (o dissipador deriva a largura da base do número de aletas) recusaria o projeto
    sonda se ele não passasse pelo ``geometry_from_unit``."""
    from pinneapple_neural.lpm_families import FIN

    probes = FIN.extrapolation_probes()
    assert probes, "o dissipador declara caixa e portanto tem sondas"
    _, spec = probes[0]
    assert "base_width_m" in spec.geometry, set(spec.geometry)


def test_the_card_measures_the_training_error_with_the_same_account_as_the_held_out(tmp_path, monkeypatch):
    family = _Bar()
    monkeypatch.setattr(pipeline, "_family_by_name", lambda name: family)
    dataset, root = tmp_path / "d", tmp_path / "run"
    pipeline.generate_dataset(family, dataset, n_geometries=6, conditions_per_geometry=1, seed=0)
    pipeline.train(dataset, root, epochs=2, batch_designs=2, width=24, code=8, n_heads=2, attn_layers=1,
                   attn_heads=2, radii=(0.2, 0.8), seed=0, device="cpu")

    card = json.loads((root / "model" / "card.json").read_text())
    generalizacao = card["generalization"]
    assert generalizacao["train_relative_l2"] is not None
    assert generalizacao["held_out_relative_l2"] is not None
    assert generalizacao["gap"] == pytest.approx(generalizacao["held_out_relative_l2"]
                                                 - generalizacao["train_relative_l2"])
    assert generalizacao["n_train_evaluated"] <= generalizacao["n_train_designs"]
    assert "perda de treino não serve" in generalizacao["note"]


def test_the_card_counts_the_formal_probes_and_lists_the_false_negatives(tmp_path, monkeypatch):
    family = _Bar()
    monkeypatch.setattr(pipeline, "_family_by_name", lambda name: family)
    dataset, root = tmp_path / "d", tmp_path / "run"
    pipeline.generate_dataset(family, dataset, n_geometries=6, conditions_per_geometry=1, seed=0)
    pipeline.train(dataset, root, epochs=2, batch_designs=2, width=24, code=8, n_heads=2, attn_layers=1,
                   attn_heads=2, radii=(0.2, 0.8), seed=0, device="cpu")

    ood = json.loads((root / "model" / "card.json").read_text())["ood"]
    assert ood["extrapolation_probes_total"] == 2
    assert ood["extrapolation_probes_flagged"] + len(ood["extrapolation_false_negatives"]) == \
        ood["extrapolation_probes_buildable"]
    for sonda in ood["extrapolation_probes"]:
        assert "buildable" in sonda


def test_weight_decay_is_recorded_and_actually_shrinks_the_weights(tmp_path, monkeypatch):
    """Regularização que não fica no cartão não se reproduz, e a que não muda nada não é regularização."""
    family = _Bar()
    monkeypatch.setattr(pipeline, "_family_by_name", lambda name: family)
    dataset = tmp_path / "d"
    pipeline.generate_dataset(family, dataset, n_geometries=6, conditions_per_geometry=1, seed=0)

    normas = {}
    for decay in (0.0, 0.5):
        root = tmp_path / f"run-{decay}"
        pipeline.train(dataset, root, epochs=6, batch_designs=2, width=24, code=8, n_heads=2, attn_layers=1,
                       attn_heads=2, radii=(0.2, 0.8), seed=0, device="cpu", weight_decay=decay)
        card = json.loads((root / "model" / "card.json").read_text())
        assert card["training"]["weight_decay"] == pytest.approx(decay)
        estado = torch.load(root / "model" / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
        normas[decay] = sum(float(v.float().pow(2).sum()) for k, v in estado.items() if v.is_floating_point())
    assert normas[0.5] < normas[0.0]


def test_the_alarm_is_calibrated_on_validation_and_never_on_the_locked_test(tmp_path, monkeypatch):
    """O teste travado é medido uma vez e por nenhuma decisão lida — inclusive a do limiar do alarme.

    O que se confere aqui é o conjunto que chega ao alarme: o held-out do cartão já é o held-out **sem** o travado,
    porque ``_split_locked`` separa os dois antes de qualquer medição. Se um dia a calibração passar a receber o
    held-out inteiro, este número cresce e o teste cai.
    """
    family = _Bar()
    monkeypatch.setattr(pipeline, "_family_by_name", lambda name: family)
    dataset, root = tmp_path / "d", tmp_path / "run"
    pipeline.generate_dataset(family, dataset, n_geometries=8, conditions_per_geometry=1, seed=0)
    summary = pipeline.train(dataset, root, epochs=2, batch_designs=2, width=24, code=8, n_heads=2, attn_layers=1,
                             attn_heads=2, radii=(0.2, 0.8), seed=0, device="cpu", locked_fraction=0.5)

    card = json.loads((root / "model" / "card.json").read_text())
    assert card["split"]["n_locked_designs"] > 0
    assert len(card["ood"]["held_out"]) == card["split"]["n_holdout_designs"], \
        "o alarme vê a validação, e a validação é o held-out sem o teste travado"
    assert summary["locked_test_relative_l2"] is not None, "o travado é medido — medir não é decidir"
