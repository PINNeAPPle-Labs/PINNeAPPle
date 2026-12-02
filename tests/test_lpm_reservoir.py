"""O caso do reservatório: o que a campanha do OPM Flow registrou, e o que a família tem de dizer sobre isso.

A família lê um dataset que vive fora do repositório (os artefatos pesados da campanha não entram nele), então os
testes que precisam do arquivo são pulados quando ele não está — e o primeiro teste, que não precisa, garante que a
procedência declarada no cartão é a que o manifesto do dataset registra. É o que impede o caso de virar "um dataset que
alguém colocou ali": o deck, o sha-256 e a versão do solver que o cartão afirma são conferidos contra o arquivo.

O que os outros medem: o split é por cenário (não por instante), os três escalares da realização entram na condição do
modelo, e o campo é o que o solver escreveu — pressão finita, saturação dentro de [0, 1] e gás que cresce com a
injeção.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_neural.lpm_real_reservoir import (
    CHANNELS,
    FIRST_STEP,
    SOURCE_SHA256,
    TARGET_POINTS,
    ReservoirOpm,
    _json_field,
    dataset_root,
)

HAS_DATASET = (dataset_root() / "dataset.npz").is_file()
needs_dataset = pytest.mark.skipif(not HAS_DATASET, reason="o dataset da campanha de reservatório não está nesta máquina")


@pytest.mark.skipif(not HAS_DATASET, reason="o dataset da campanha de reservatório não está nesta máquina")
def test_the_declared_provenance_is_the_one_the_dataset_records():
    data = np.load(dataset_root() / "dataset.npz", allow_pickle=True)
    source = _json_field(data, "source")
    family = ReservoirOpm()
    assert source["campaign_source_sha256"] == SOURCE_SHA256
    assert source["solver"]["version"] in family.reference.citation
    assert source["campaign_source_deck"].endswith("SPE10_MODEL1_CP.DATA")
    assert family.reference.implements == "solver"
    # o cenário reprovado no QA não pode aparecer como projeto, e a razão é do manifesto, não nossa
    excluded = set(source["scenarios_excluded"])
    assert excluded and not any(name.label.split(":")[1] in excluded for name in family.specs()[:1])


@needs_dataset
def test_every_report_step_of_every_scenario_is_a_design_and_the_split_is_by_scenario():
    family = ReservoirOpm()
    specs = family.specs()
    data = np.load(dataset_root() / "dataset.npz", allow_pickle=True)
    scenarios, steps = data["fields"].shape[:2]
    # o passo 0 fica fora: medido idêntico nos onze cenários, ele não é um projeto do espaço
    assert len(specs) == scenarios * (steps - FIRST_STEP)
    assert all(int(spec.geometry["step"]) >= FIRST_STEP for spec in specs)
    by_scenario: dict[str, set[str]] = {}
    for spec in specs:
        by_scenario.setdefault(spec.label.split(":")[1], set()).add(spec.split)
    # um cenário inteiro de cada lado: dividir por instante colocaria o mesmo reservatório no treino e no held-out
    assert all(len(sides) == 1 for sides in by_scenario.values()), by_scenario
    assert len({next(iter(sides)) for sides in by_scenario.values()}) == 3


@needs_dataset
def test_the_published_split_puts_the_validation_scenarios_on_the_training_side():
    """A campanha separou três grupos; a validação escolheu o modelo, então ela não é evidência de generalização."""
    family = ReservoirOpm()
    records = [spec.as_dict() for spec in family.specs()]
    train, hold = family.published_split(records)
    seen = {records[i]["split"] for i in train}
    assert seen == {"train", "validation"}
    assert {records[i]["split"] for i in hold} == {"test"}
    assert set(train) | set(hold) == set(range(len(records)))          # nenhum projeto fica de fora


@needs_dataset
def test_the_cloud_is_a_regular_sample_of_the_slice_and_the_field_has_the_three_channels():
    family = ReservoirOpm()
    spec = family.specs()[0]
    points, normals = family.points_and_normals(spec)
    field = family.field(spec)
    assert points.shape == (TARGET_POINTS, 2) and normals.shape == points.shape
    assert field.shape == (TARGET_POINTS, len(CHANNELS))
    assert np.all(np.isfinite(field))
    assert np.all(field[:, 0] > 0.0), "pressão não positiva: o extrator trocou a coluna ou a unidade"
    assert field[:, 1:].min() >= 0.0 and field[:, 1:].max() <= 1.0
    # a amostra cobre o domínio: os pontos vão da primeira à última coluna, não de um canto só
    assert points[:, 0].min() < 0.01 * points[:, 0].max()
    assert points[:, 0].max() > 0.99 * 758.0


@needs_dataset
def test_the_realisation_reaches_the_model_through_the_conditioning_vector():
    """Sem os três escalares da permeabilidade, dois cenários seriam o mesmo desenho — e são dois campos diferentes."""
    family = ReservoirOpm()
    specs = family.specs()
    first, other = specs[0], next(s for s in specs if s.geometry["scenario"] != specs[0].geometry["scenario"])
    conditioned = family.normalize_conditioning(first)
    assert conditioned.shape == (len(family.operating_params) + len(family.geometry_features),)
    assert family.normalize_conditioning(other)[-len(family.geometry_features):].tolist() != \
        conditioned[-len(family.geometry_features):].tolist()
    values = family.geometry_feature_values(first)
    assert set(values) == set(family.geometry_features)


@needs_dataset
def test_the_injected_phase_grows_with_time_and_the_metrics_are_read_off_the_field():
    """Num cenário de injeção de gás, o gás no volume cresce do primeiro instante ao último.

    A conferência é feita **dentro de um cenário**: num cenário de injeção de água o gás é zero do começo ao fim, e
    comparar o fim de um cenário com o começo de outro mediria a diferença entre os dois, não a injeção.
    """
    family = ReservoirOpm()
    gas = [spec for spec in family.specs() if ":gas-" in spec.label and spec.split == "train"]
    name = gas[0].label.split(":")[1]
    series = [spec for spec in gas if spec.label.split(":")[1] == name]      # um cenário inteiro, do t=0 ao fim
    early, late = series[0], series[-1]
    points, _ = family.points_and_normals(early)
    start = family.field_integral(early, points, family.field(early))
    end = family.field_integral(late, points, family.field(late))
    # o primeiro projeto já é 0,11 ano depois do início, então há gás nele — e há mais no último
    assert 0.0 < start < end, (start, end)
    metrics = family.engineering_metrics(late, points, family.field(late))
    assert set(metrics) == {"mean_pressure_mpa", "peak_pressure_mpa", "gas_swept_fraction"}
    assert metrics["gas_swept_fraction"] > 0.0, metrics
    assert metrics["peak_pressure_mpa"] >= metrics["mean_pressure_mpa"] > 0.0


def test_without_the_dataset_the_family_says_so_instead_of_inventing_a_field(tmp_path, monkeypatch):
    from pinneapple_neural import lpm_real_reservoir as module
    from pinneapple_neural.lpm_pipeline import DesignSpec

    monkeypatch.setenv(module.DATA_ENV, str(tmp_path))
    module._CACHE.clear()
    family = ReservoirOpm()
    spec = DesignSpec({"scenario": 0.0, "step": 0.0}, {"injection_rate_mscf_d": 30.0, "producer_bhp_psia": 70.0,
                                                       "years": 1.0}, label="pp_reservoir_opm:x:step00")
    assert "não está" in family.validate(spec)
    with pytest.raises(FileNotFoundError):
        family.specs()


# ------------------------------------------------------------------ o que o detector não vê, medido e publicado
def test_the_reservoir_family_declares_the_blind_spot_it_measured():
    """O detector mede forma, perfil e parâmetros; nesta família a malha é a mesma nos doze cenários e o que muda é o
    campo oculto. Medido em 01/12/2026: um cenário novo deu 0,332 contra os 0,157 do held-out, e **nenhum** dos 49
    instantes foi sinalizado. O cartão tem de carregar isso, não só o docstring."""
    from pinneapple_neural.lpm_pipeline import families

    familia = families()["pp_reservoir_opm"]
    cegos = familia.ood_blind_spots()
    assert len(cegos) == 1
    cego = cegos[0]
    assert "permeabilidade" in cego["what"]
    assert cego["measured_error_outside"] > cego["measured_error_held_out"]      # o novo é pior que o held-out
    assert cego["flagged_out_of_49"] == 0
    assert cego["why_invisible"] and cego["how_measured"] and cego["advice"]
    from pathlib import Path
    assert (Path(__file__).resolve().parents[1] / cego["evidence"]).is_file()


def test_a_family_whose_inputs_are_all_visible_declares_no_blind_spot():
    from pinneapple_neural.lpm_pipeline import families

    assert families()["pp_cavity_ghia"].ood_blind_spots() == []


def test_the_ood_section_of_the_card_carries_the_blind_spot():
    """A seção do cartão é montada a partir da família: um ponto cego declarado aparece nela, com o número."""
    from pinneapple_neural.lpm_pipeline import families
    from pinneapple_neural.lpm_stages.fit import _ood_report

    class ModeloFalso:
        ood_factor = __import__("torch").tensor([1.5])

        def ood(self, design):
            return {"ood": False, "ood_score": 0.0, "reasons": [], "extrapolates": False}

    familia = families()["pp_reservoir_opm"]
    secao = _ood_report(ModeloFalso(), familia, [])
    assert secao["blind_spots"] and secao["blind_spots"][0]["measured_error_outside"] == 0.3317
    vazia = _ood_report(ModeloFalso(), families()["pp_cavity_ghia"], [])
    assert vazia["blind_spots"] == []
