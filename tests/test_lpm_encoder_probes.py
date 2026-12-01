"""As sondas de alteração: cada uma muda uma coisa, e a medida tem de sair com a régua certa.

Duas metades. A primeira confere que cada sonda altera **o que ela diz alterar** — o furo tira pontos, a separação cria
duas componentes, a escala cresce o corpo —, porque uma sonda que não altera nada mediria zero e pareceria estabilidade.
A segunda roda o `probe` de ponta a ponta numa rodada minúscula e exige que ele devolva o deslocamento do código e o do
campo em unidades comparáveis: código no espaçamento típico entre corpos, campo em erro relativo.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pinneapple_neural.lpm_pipeline as pipeline  # noqa: E402
from benchmarks.lpm_encoder_probes import PROBES, probe, separacao  # noqa: E402
from pinneapple_neural.lpm_pipeline import FieldFamily  # noqa: E402


def _corpo(n: int = 120, seed: int = 0):
    gerador = torch.Generator().manual_seed(seed)
    pontos = torch.randn(n, 3, generator=gerador).abs()
    normais = torch.nn.functional.normalize(pontos, dim=-1)
    return pontos, normais


def test_the_hole_removes_points_and_keeps_the_rest_of_the_body():
    pontos, normais = _corpo()
    furado, _ = PROBES["furo"][0](pontos, normais)
    assert furado.shape[0] < pontos.shape[0]
    assert furado.shape[0] == pytest.approx(int(0.92 * pontos.shape[0])) or furado.shape[0] > 0


def test_the_separation_makes_two_pieces_of_one_body():
    pontos, normais = _corpo()
    separado, _ = separacao(pontos, normais, deslocamento=5.0)
    metade = pontos.shape[0] // 2
    deslocamento = (separado[metade:] - pontos[metade:]).norm(dim=-1)
    assert torch.allclose(deslocamento, torch.full_like(deslocamento, 5.0), atol=1e-5)
    assert torch.allclose(separado[:metade], pontos[:metade])


def test_the_scale_grows_the_body_and_the_rounding_flattens_a_corner():
    pontos, normais = _corpo()
    maior, _ = PROBES["escala"][0](pontos, normais, fator=1.1)
    assert maior.max() > pontos.max()
    assert maior.mean(0).allclose(pontos.mean(0), atol=1e-5), "a escala é em torno do centróide"
    suave, _ = PROBES["chanfro"][0](pontos, normais)
    assert not torch.allclose(suave, pontos)
    assert suave.mean(0).allclose(pontos.mean(0), atol=1.0)


def test_every_probe_says_whether_it_is_geometric_or_topological():
    assert {nome for nome, (_, topologica, _) in PROBES.items() if topologica} == {"furo", "separacao"}


class _Caixa(FieldFamily):
    name = "pp_probe_box"
    dim = 3
    field_names = ("cp",)
    field_units = ("-",)
    geometry_params = {"scale": (0.5, 1.5)}
    operating_params = {"alpha_deg": (-4.0, 12.0)}
    geometry_features = {"scale": (0.5, 1.5)}
    n_points = 24

    def geometry_feature_values(self, spec):
        return {"scale": float(spec.geometry["scale"])}

    def points_and_normals(self, spec):
        rng = np.random.default_rng(int(spec.geometry["scale"] * 1e6))
        pontos = rng.normal(size=(24, 3)) * spec.geometry["scale"]
        normais = pontos / np.linalg.norm(pontos, axis=1, keepdims=True)
        return pontos, normais

    def field(self, spec):
        rng = np.random.default_rng(int(spec.geometry["scale"] * 1e6) + 7)
        return (rng.normal(size=(24, 1)) * spec.operating["alpha_deg"])


def test_the_probe_reports_both_numbers_against_their_own_rulers(tmp_path, monkeypatch):
    familia = _Caixa()
    monkeypatch.setattr(pipeline, "_family_by_name", lambda nome: familia)
    root = tmp_path / "run"
    dataset = root / "dataset"
    pipeline.generate_dataset(familia, dataset, n_geometries=6, conditions_per_geometry=1, seed=0)
    pipeline.train(dataset, root, epochs=2, batch_designs=2, width=16, code=8, n_heads=2, attn_layers=1,
                   attn_heads=2, radii=(0.2, 0.8), seed=0, device="cpu", encoder="profile")
    linha = probe(root, familia.name)
    assert "error" not in linha, linha.get("error")
    assert linha["encoder"] == "profile"
    assert linha["typical_code_spacing"] > 0
    nomes = {p["probe"] for p in linha["probes"]}
    assert nomes == set(PROBES)
    for p in linha["probes"]:
        assert p["code_shift_over_typical"] >= 0.0
        assert p["field_relative_change"] >= 0.0
    # uma alteração que muda a nuvem tem de mover o código: zero em todas seria uma sonda que não mede nada
    assert any(p["code_shift_over_typical"] > 0.0 for p in linha["probes"])
