"""A auditoria de extrapolação: os dois erros separados, a matriz de confusão do alarme e a cobertura da caixa.

O que estes testes fixam é a aritmética que o relatório publica — inclusive a que dá vontade de esconder: um falso
negativo do alarme é uma linha, não um detalhe, e a cobertura de uma caixa é o vão que o treino cobriu, não o vão que
a família declara.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pinneapple_neural.lpm_pipeline as pipeline  # noqa: E402
from benchmarks.lpm_extrapolation_audit import audit_family, coverage  # noqa: E402
from pinneapple_neural.lpm_pipeline import FieldFamily  # noqa: E402


class _Bar(FieldFamily):
    name = "pp_audit_bar"
    dim = 2
    field_names = ("cp",)
    field_units = ("-",)
    geometry_params = {"length_m": (0.5, 1.5), "thickness": (0.01, 0.05)}
    operating_params = {"alpha_deg": (-4.0, 12.0)}
    #: a espessura é geometria *e* descritor: é como a campanha faz com a inclinação da traseira do carro — o corpo
    #: é sorteado e o número que o descreve viaja no condicionamento
    geometry_features = {"thickness": (0.01, 0.05)}
    n_points = 12

    def geometry_feature_values(self, spec):
        return {"thickness": float(spec.geometry["thickness"])}

    def points_and_normals(self, spec):
        n = 12
        x = np.linspace(0.0, spec.geometry["length_m"], n)
        return np.stack([x, np.zeros(n)], axis=1), np.tile(np.array([[0.0, 1.0]]), (n, 1))

    def field(self, spec):
        x = np.linspace(0.0, 1.0, 12)
        return (spec.operating["alpha_deg"] * x ** 2)[:, None]


def _run(tmp_path, monkeypatch, n_geometries=8):
    family = _Bar()
    monkeypatch.setattr(pipeline, "_family_by_name", lambda name: family)
    # a rodada guarda o dataset ao lado do modelo, como a campanha faz: <out>/<família>/dataset
    root = tmp_path / "run"
    dataset = root / "dataset"
    pipeline.generate_dataset(family, dataset, n_geometries=n_geometries, conditions_per_geometry=1, seed=0)
    # a auditoria lê a divisão do manifesto, e uma família analítica não a escreve ao gerar: marcar as últimas duas
    # geometrias como held-out é o mesmo que uma família de dado real publica, e é o caminho que o ajuste honra
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpos = sorted({int(r["geometry_id"]) for r in manifest["designs"]})
    held = set(corpos[-2:])
    for record in manifest["designs"]:
        record["split"] = "test" if int(record["geometry_id"]) in held else "train"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    pipeline.train(dataset, root, epochs=2, batch_designs=2, width=24, code=8, n_heads=2, attn_layers=1,
                   attn_heads=2, radii=(0.2, 0.8), seed=0, device="cpu")
    return family, root


def test_coverage_is_the_span_the_training_covered_over_the_declared_one(tmp_path, monkeypatch):
    family, root = _run(tmp_path, monkeypatch)
    from pinneapple_neural.lpm_stages.dataset import load_dataset

    designs, manifest = load_dataset(root / "dataset")
    treino = [designs[i] for i, r in enumerate(manifest["designs"]) if r.get("split") == "train"]
    declarado = {"alpha_deg": [-4.0, 12.0], "thickness": [0.01, 0.05]}
    relatorio = coverage(family, treino, declarado)
    for nome, valores in relatorio["parameters"].items():
        assert 0.0 < valores["covered_fraction"] <= 1.0 + 1e-9, nome
        assert valores["declared"] == declarado[nome]
        lo, hi = valores["trained"]
        assert declarado[nome][0] <= lo <= hi <= declarado[nome][1] + 1e-9
    assert 0.0 < relatorio["box_fraction"] <= 1.0


def test_a_declared_parameter_without_a_conditioning_slot_is_left_out_not_borrowed(tmp_path, monkeypatch):
    """Um nome na caixa que não existe no condicionamento não pode roubar a coluna de outro.

    A tabela de cobertura casa nome com coluna pela ordem, então um nome a mais no dicionário declarado deslocaria
    tudo o que vem depois — e a cobertura publicada seria a de outro parâmetro, com o nome certo.
    """
    family, root = _run(tmp_path, monkeypatch)
    from pinneapple_neural.lpm_stages.dataset import load_dataset

    designs, manifest = load_dataset(root / "dataset")
    treino = [designs[i] for i, r in enumerate(manifest["designs"]) if r.get("split") == "train"]
    completo = {"alpha_deg": [-4.0, 12.0], "thickness": [0.01, 0.05]}
    relatorio = coverage(family, treino, {**completo, "length_m": [0.5, 1.5]})
    assert set(relatorio["parameters"]) == set(completo)
    produto = 1.0
    for valores in relatorio["parameters"].values():
        produto *= valores["covered_fraction"]
    assert relatorio["box_fraction"] == pytest.approx(produto)


def test_the_audit_splits_the_two_sets_and_the_confusion_matrix_adds_up(tmp_path, monkeypatch):
    family, root = _run(tmp_path, monkeypatch)
    linha = audit_family(root)
    assert linha["family"] == family.name
    total = linha["interpolation"]["n"] + linha["extrapolation"]["n"]
    assert total == len(linha["designs"]) > 0
    alarme = linha["alarm"]
    assert alarme["true_positive"] + alarme["false_negative"] == linha["extrapolation"]["n"]
    assert alarme["false_positive"] + alarme["true_negative"] == linha["interpolation"]["n"]
    assert len([d for d in linha["designs"] if d["extrapolates"]]) == linha["extrapolation"]["n"]


def test_a_family_whose_test_does_not_extrapolate_says_so_instead_of_inventing_a_recall(tmp_path, monkeypatch):
    family, root = _run(tmp_path, monkeypatch)
    linha = audit_family(root)
    if linha["extrapolation"]["n"] == 0:
        assert linha["alarm"]["recall"] is None
    else:
        assert 0.0 <= linha["alarm"]["recall"] <= 1.0


def test_the_two_estimators_are_both_there_and_are_not_the_same_number(tmp_path, monkeypatch):
    """A média por desenho e o L2 agrupado respondem perguntas diferentes, e o cartão usa o segundo.

    No `pp_airfoil` eles são 0,258 e 0,108 para o mesmo modelo: publicar um sem dizer qual é publicar um número que
    ninguém consegue comparar com o do cartão. O teste fixa que os dois saem, que o agrupado é `sqrt(Σe²/Σn²)` — a
    mesma conta de `evaluate` —, e que um lado sem desenhos devolve zero e nulo em vez de inventar medida.
    """
    family, root = _run(tmp_path, monkeypatch)
    linha = audit_family(root)
    for lado in ("interpolation", "extrapolation"):
        bloco = linha[lado]
        parcelas = [d for d in linha["designs"] if d["extrapolates"] == (lado == "extrapolation")]
        if not parcelas:
            assert bloco["n"] == 0 and bloco["pooled_relative_l2"] is None
            continue
        erro2 = sum(d["pooled_error"] ** 2 for d in parcelas)
        norma2 = sum(d["pooled_target"] ** 2 for d in parcelas)
        assert bloco["pooled_relative_l2"] == pytest.approx(math.sqrt(erro2 / norma2))
        assert bloco["p90_relative_l2"] is not None
        assert bloco["n"] == len(parcelas)


def test_the_exceedance_says_how_far_outside_the_envelope_a_design_is():
    """O rótulo binário esconde a diferença entre sair do envelope por 0,5 % e por 50 %.

    No `pp_shift_wing`, três dos cinco desenhos rotulados como extrapolação saem por menos de 3 % da faixa de
    `sweep_c4_deg`. Guardar a distância permite ler o silêncio do alarme nesses casos sem escolher uma margem
    arbitrária: ele não viu um regime novo, viu o caso vizinho que a divisão sistemática deixou de fora.
    """
    from benchmarks.lpm_extrapolation_audit import _excedente

    lo = torch.tensor([0.0, 0.0])
    hi = torch.tensor([1.0, 2.0])
    assert _excedente(torch.tensor([0.5, 1.0]), (lo, hi)) == 0.0
    # meio por cento do vão do primeiro parâmetro
    assert _excedente(torch.tensor([1.005, 1.0]), (lo, hi)) == pytest.approx(0.005)
    # 10 % abaixo do limite inferior do segundo, que tem vão 2 (0,2 é 10 % do vão)
    assert _excedente(torch.tensor([0.5, -0.2]), (lo, hi)) == pytest.approx(0.1)
    # o maior excesso manda, não a soma
    assert _excedente(torch.tensor([1.01, 2.02]), (lo, hi)) == pytest.approx(0.01)
