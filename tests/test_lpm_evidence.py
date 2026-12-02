"""As seis frentes que a revisão externa pediu: sementes, teste travado, controle, engenharia, portões e break-even.

O que cada teste cobra é a propriedade que faz o número valer, não o valor dele: que o teste travado não volte para
nenhuma decisão, que a repetição meça o mesmo split, que o controle escolha sem olhar a confiança, que o portão só
passe quando a família declarou a pergunta, e que a conta do ponto de equilíbrio diga que não há ponto de equilíbrio
quando a inferência é mais lenta que o solver.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pinneapple_neural.lpm_pipeline import (
    DesignSpec,
    FieldFamily,
    Reference,
    generate_dataset,
    train,
)
from pinneapple_neural.lpm_stages.gates import engineering_report, surface_gates


class _Bump(FieldFamily):
    """Uma família de brinquedo com os quatro ganchos: o campo é uma função explícita do projeto."""

    name = "pp_bump"
    title = "a bump"
    domain = "test"
    dim = 3
    field_names = ("cp",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 1.0
    n_points = 24
    tolerance = 0.05
    equations = ()
    geometry_params = {"amp": (0.0, 1.0)}
    operating_params = {"alpha": (0.0, 1.0)}
    reference = Reference(name="analytic", citation="none", assumptions=("none",), implements="closed_form")

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0.0, 2.0 * math.pi, self.n_points, endpoint=False)
        points = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1) * (1.0 + spec.geometry["amp"])
        normals = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * math.pi, self.n_points, endpoint=False)
        return (spec.geometry["amp"] * np.cos(t) + spec.operating["alpha"])[:, None]

    def field_integral(self, spec, points, field):
        return float(np.sum(np.asarray(field)))

    def field_boundaries(self, spec, points):
        mask = np.zeros((self.n_points, 1), dtype=bool)
        mask[0, 0] = True
        return [("o primeiro ponto", mask, float(spec.geometry["amp"] + spec.operating["alpha"]))]

    def engineering_metrics(self, spec, points, field):
        return {"peak": float(np.max(np.asarray(field)))}


def _trained(tmp_path, monkeypatch, **kwargs):
    from pinneapple_neural import lpm_pipeline

    family = _Bump()
    # the fit resolves the family by name from the registry; the toy family is registered here and nowhere else
    monkeypatch.setattr(lpm_pipeline, "_family_by_name", lambda name: family)
    generate_dataset(family, tmp_path / "d", n_geometries=8, conditions_per_geometry=1, seed=0)
    summary = train(tmp_path / "d", tmp_path / "run", epochs=3, width=24, code=8, n_heads=2, attn_layers=1,
                    attn_heads=2, batch_designs=4, seed=0, device="cpu", **kwargs)
    card = json.loads((tmp_path / "run" / "model" / "card.json").read_text())
    return summary, card


# ---------------------------------------------------------------------------------------- o teste travado
def test_the_locked_split_is_a_subset_of_the_held_out_that_no_decision_reads(tmp_path, monkeypatch):
    """O corpo travado não treina e não é validação: ele é medido uma vez e fica de fora do número que decide."""
    summary, card = _trained(tmp_path, monkeypatch, locked_fraction=0.5)
    assert card["locked_test"] is not None
    assert card["locked_test"]["n_designs"] > 0
    assert card["locked_test"]["used_for_selection"] is False
    assert card["split"]["n_locked_designs"] == card["locked_test"]["n_designs"]
    # o held-out (validação) e o travado são disjuntos e juntos dão o held-out de antes
    assert summary["locked_test_relative_l2"] is not None
    view = json.loads((tmp_path / "run" / "model" / "view.json").read_text())
    splits = [row.get("split") for row in view["designs"]]
    assert "locked" in splits and "validation" in splits
    assert sum(1 for s in splits if s in ("locked", "validation")) == card["split"]["n_locked_designs"] + \
        card["split"]["n_holdout_designs"]


def test_without_a_locked_fraction_the_whole_held_out_is_validation_and_the_card_says_so(tmp_path, monkeypatch):
    _, card = _trained(tmp_path, monkeypatch)
    assert card["locked_test"] is None
    assert card["split"]["n_locked_designs"] == 0
    assert "no locked split" in card["split"]["locked_policy"]


# ---------------------------------------------------------------------------------------- as sementes
def test_replicates_fit_the_same_split_with_other_seeds_and_record_the_spread(tmp_path, monkeypatch):
    """A barra de erro só mede o treino se o split for o mesmo: o que muda entre as repetições é a inicialização."""
    summary, card = _trained(tmp_path, monkeypatch, replicates=3)
    repetitions = card["repetitions"]
    assert repetitions["seeds"] == [0, 1, 2]
    assert len(repetitions["held_out"]) == 3 and all(v is not None for v in repetitions["held_out"])
    assert repetitions["sd"] is not None and repetitions["sd"] >= 0.0
    assert summary["replicates_sd"] == repetitions["sd"]
    values = repetitions["held_out"]
    mean = sum(values) / len(values)
    expected = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    assert repetitions["sd"] == pytest.approx(expected)


def test_one_seed_is_no_error_bar_at_all(tmp_path, monkeypatch):
    _, card = _trained(tmp_path, monkeypatch)
    assert card["repetitions"] is None


# ---------------------------------------------------------------------------------------- o grupo de controle
def test_the_random_control_picks_without_looking_at_the_confidence():
    """Mesma quantidade, mesma perturbação, escolha cega: é a diferença entre as duas rodadas que mede a aquisição."""
    from pinneapple_neural.lpm_stages import space

    specs = [DesignSpec({"amp": i / 10.0}, {"alpha": 0.5}, label=f"g{i}") for i in range(10)]
    scores = [i / 10.0 for i in range(10)]                       # a confiança cresce com o índice: a aquisição quer o 5
    chosen = space.refine(scores, specs, 3, geometry_params={"amp": (0.0, 1.0)}, seed=4)
    control = space.refine(scores, specs, 3, geometry_params={"amp": (0.0, 1.0)}, seed=4, policy="random")
    assert [p.source for p in chosen] == ["g5", "g4", "g6"]       # ordenado pela distância ao limiar 0,5
    assert [p.source for p in control] != [p.source for p in chosen]
    assert all("random control" in p.reason for p in control)
    assert len(control) == len(chosen)                            # o orçamento é o mesmo, senão não compara
    with pytest.raises(ValueError):
        space.refine(scores, specs, 2, policy="magic")


# ---------------------------------------------------------------------------------------- os portões
def test_a_gate_that_the_family_did_not_declare_is_not_run_and_not_passed():
    family = _Bump()
    spec = DesignSpec({"amp": 0.4}, {"alpha": 0.2})
    field = family.field(spec)
    report = surface_gates(family, spec, field, field, tolerance=family.tolerance)
    assert report.get("accuracy").status == "passed"
    assert report.get("conservation").status == "passed"          # declarado e igual ao alvo
    assert report.get("residual").status == "not run"             # a família não declara a equação
    assert "field_residual" in report.get("residual").detail
    assert report.get("boundary").status == "passed"


def test_a_gate_fails_when_the_field_moves_where_the_family_declared_the_value():
    """Um campo deslocado rompe a conservação e o contorno, e o portão tem de dizer qual dos dois."""
    family = _Bump()
    spec = DesignSpec({"amp": 0.4}, {"alpha": 0.2})
    field = family.field(spec)
    shifted = field + 0.05
    report = surface_gates(family, spec, shifted, field, tolerance=0.01)
    assert report.get("conservation").passed is False
    assert report.get("boundary").passed is False
    assert report.get("accuracy").passed is False
    assert set(report.failed) >= {"conservation", "boundary"}


def test_the_engineering_metric_is_the_number_the_field_integrates_to():
    family = _Bump()
    spec = DesignSpec({"amp": 0.4}, {"alpha": 0.2})
    field = family.field(spec)
    report = engineering_report(family, spec, field, field)
    assert report["peak"]["error"] == 0.0
    worse = engineering_report(family, spec, field * 1.1, field)
    assert worse["peak"]["error"] > 0.0
    assert worse["peak"]["reference"] == pytest.approx(float(field.max()))


# ---------------------------------------------------------------------------------------- o refit e o teste travado
def test_the_refit_of_a_refinement_round_keeps_the_locked_test_closed(tmp_path, monkeypatch):
    """O warm fit herda o split do cartão: sem isto a rodada de refinamento seria a primeira leitura do teste travado."""
    from benchmarks import lpm_campaign

    _, card = _trained(tmp_path, monkeypatch, locked_fraction=0.5)
    locked = card["split"]["n_locked_designs"]
    assert locked > 0
    family = _Bump()
    round_out = lpm_campaign.refine_family(family.name, family, tmp_path / "d", tmp_path / "run", 2,
                                           seed=0, epochs=1)
    assert round_out.get("added", 0) >= 0
    after = json.loads((tmp_path / "run" / "model" / "card.json").read_text())
    assert after["split"]["n_locked_designs"] == locked
    assert after["locked_test"] is not None
    assert after["locked_test"]["used_for_selection"] is False


# ---------------------------------------------------------------------------------------- o ponto de equilíbrio
def test_the_breakeven_says_when_there_is_no_breakeven_at_all():
    """Uma inferência mais lenta que o solver não paga nunca, e a conta tem de dizer isso em vez de dividir por zero."""
    from benchmarks.lpm_breakeven import breakeven

    slow = breakeven(solve_s=0.001, inference_s=0.01, dataset_s=3600.0, train_s=3600.0)
    assert slow["breakeven_queries"] is None and "nunca paga" in slow["note"]
    fast = breakeven(solve_s=0.5, inference_s=0.005, dataset_s=3600.0, train_s=3600.0)
    assert fast["breakeven_queries"] == pytest.approx(7200.0 / 0.495, rel=1e-6)
    assert fast["speedup"] == pytest.approx(100.0)
    estimated = breakeven(solve_s=0.5, inference_s=0.005, dataset_s=None, train_s=0.0, n_designs=100)
    assert estimated["dataset_estimated"] is True
    assert estimated["dataset_s"] == pytest.approx(50.0)


def test_a_family_that_reads_a_stored_campaign_declares_the_cost_of_the_case_and_not_of_the_read():
    """O carro aparecia com 1,5 ms de "solver" — que era a leitura do campo em disco — e "nunca paga o próprio custo".

    A conta certa usa o custo do caso do solver que produziu o acervo, declarado pela família (523 s, medido na
    campanha: 12,21 h de parede para 84 casos). O módulo registra os dois números e diz qual entrou na conta.
    """
    from pinneapple_neural.lpm_families_industry import AhmedBody

    carro = AhmedBody
    assert carro.reference_case_seconds == pytest.approx(523.1)
    assert carro.reference.provenance.endswith("ahmed_body.npz in this repository"), \
        "o campo é lido de um arquivo: por isso a leitura não pode fazer o papel de solve"

    from benchmarks.lpm_breakeven import breakeven

    conta = breakeven(solve_s=carro.reference_case_seconds, inference_s=0.4,
                      dataset_s=44 * carro.reference_case_seconds, train_s=436.0)
    assert conta["speedup"] > 1000
    assert conta["breakeven_queries"] is not None and conta["breakeven_queries"] < 60


def test_the_solver_time_is_measured_on_different_bodies_so_a_cache_does_not_win(tmp_path):
    """Repetir o mesmo projeto mediria o cache da família: o aerofólio analítico pareceria instantâneo para sempre."""
    from benchmarks.lpm_breakeven import solve_seconds

    class _Cached(_Bump):
        name = "pp_cached"

        def __init__(self):
            self.seen: set[int] = set()

        def field(self, spec):
            key = int(round(spec.geometry["amp"] * 100))
            cached = key in self.seen
            self.seen.add(key)
            return super().field(spec) + (0.0 if cached else 0.0)

    family = _Cached()
    specs = [DesignSpec({"amp": i / 10.0}, {"alpha": 0.0}) for i in range(3)]
    measured = solve_seconds(family, specs, repeat=3)
    assert measured is not None and measured >= 0.0
    assert len(family.seen) == 3                                  # três corpos diferentes foram resolvidos


def test_the_catalogue_declares_all_four_gates_somewhere_and_the_residual_is_one_of_them():
    """Um portão que ninguém declara é um portão que sempre diz "não rodou" — e foi o que aconteceu com o resíduo.

    Este teste é o contrato do catálogo, não de uma família: pelo menos seis famílias medem o resíduo da equação que
    declaram, cinco medem um valor de contorno exato, e sete medem uma quantidade conservada. Um catálogo em que
    nenhuma declara é um catálogo que só sabe de L2.
    """
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_pipeline import draw, families

    counts = {"conservation": 0, "boundary": 0, "residual": 0, "engineering": 0}
    for family in {**families(), **families_3d()}.values():
        spec = draw(family, 1, 1, seed=17)[0]
        points, _ = family.points_and_normals(spec)
        field = family.field(spec)
        if family.field_integral(spec, points, field) is not None:
            counts["conservation"] += 1
        if family.field_boundaries(spec, points):
            counts["boundary"] += 1
        if family.field_residual(spec, points, field) is not None:
            counts["residual"] += 1
        if family.engineering_metrics(spec, points, field):
            counts["engineering"] += 1
    # os três números de hoje: sete medem conservação, seis um contorno exato, seis o resíduo da equação e doze uma
    # quantidade de engenharia. O piso do teste é o que o catálogo não pode perder sem que alguém perceba.
    assert counts["conservation"] >= 7, counts
    assert counts["boundary"] >= 6, counts
    assert counts["residual"] >= 6, counts
    assert counts["engineering"] >= 12, counts


def test_the_four_gates_reject_a_field_that_is_the_reference_shifted_by_a_tenth():
    """Os portões não são decorativos: um campo 10 % deslocado passa no L2 e é reprovado pelo contorno e pelo resíduo.

    O teste roda sobre as famílias novas, que são as que declaram os quatro: se um dia um gancho virar identidade
    (``return field``), este teste falha antes de o relatório chamar de aprovado um modelo que não mede nada.
    """
    from pinneapple_neural.lpm_families_multiphysics import ConjugateHeat, ThermalStress
    from pinneapple_neural.lpm_families_space import CryoTank, ThermalShield
    from pinneapple_neural.lpm_pipeline import draw
    from pinneapple_neural.lpm_stages.gates import surface_gates

    for family in (ThermalShield(), CryoTank(), ThermalStress(), ConjugateHeat()):
        spec = draw(family, 1, 1, seed=19)[0]
        points, _ = family.points_and_normals(spec)
        reference = family.field(spec)
        shifted = reference * 1.10
        report = surface_gates(family, spec, shifted, reference, tolerance=0.05,
                               points=points / family.characteristic_length_m)
        status = {result.check_id: result.status for result in report.results}
        assert status["accuracy"] == "failed", (family.name, status)
        measured = [status[key] for key in ("conservation", "boundary", "residual")]
        assert "failed" in measured, (family.name, status)


def test_a_python_shifted_field_is_not_an_excuse_for_a_gate_that_never_ran():
    """E o inverso: um campo exato passa nos quatro, o que garante que o teste acima mede o deslocamento e não o ruído."""
    from pinneapple_neural.lpm_families_space import ThermalShield
    from pinneapple_neural.lpm_pipeline import draw
    from pinneapple_neural.lpm_stages.gates import surface_gates

    family = ThermalShield()
    spec = draw(family, 1, 1, seed=23)[0]
    points, _ = family.points_and_normals(spec)
    reference = family.field(spec)
    report = surface_gates(family, spec, reference.copy(), reference, tolerance=0.05,
                           points=points / family.characteristic_length_m)
    assert all(result.status == "passed" for result in report.results), report.summary()


class _Flaky(_Bump):
    """A família que reprova em um projeto — o solver que não converge, ou a malha que não fecha."""

    name = "pp_flaky"

    def field(self, spec: DesignSpec) -> np.ndarray:
        if spec.geometry["amp"] > 0.55:
            raise RuntimeError("o caso não convergiu")
        return super().field(spec)


def test_a_design_the_reference_cannot_solve_is_recorded_and_the_rest_is_written(tmp_path):
    """O manifesto diz o que ficou de fora e por quê; o dataset é o que sobrou, que é a verdade.

    Sem isso, uma família cujo solver reprova 2% dos casos perde a campanha inteira no primeiro projeto ruim — ou,
    pior, grava o campo reprovado como se fosse referência (foi o que aconteceu com 16 de 743 casos do canal).
    """
    family = _Flaky()
    manifest = generate_dataset(family, tmp_path / "d", n_geometries=12, conditions_per_geometry=1, seed=0)
    assert manifest["n_failed"] > 0, manifest
    assert manifest["n_designs"] == len(manifest["designs"]) > 0
    assert manifest["n_designs"] + manifest["n_failed"] == 12
    assert all("convergiu" in item["reason"] for item in manifest["failed"])
    already = {record["label"] for record in manifest["designs"]}
    assert not already & {item["label"] for item in manifest["failed"]}


# ---------------------------------------------------------------------------------------- o que gerou o número
def test_the_card_says_with_what_the_number_was_measured(tmp_path, monkeypatch):
    """Um cartão sem ambiente é um número sem procedência: em 2027 ninguém sabe com que torch ele saiu.

    O bloco é o mínimo que a pergunta "com o que isto foi medido?" exige — versão do Python, do torch, da plataforma e
    em que acelerador a rodada aconteceu — e o custo de gravá-lo é uma linha no cartão.
    """
    import platform

    import torch

    _, card = _trained(tmp_path, monkeypatch)
    ambiente = card["environment"]
    assert ambiente["python"] == platform.python_version()
    assert ambiente["torch"] == torch.__version__
    assert ambiente["platform"]
    assert ambiente["device"] == "cpu" and ambiente["accelerator"] in ("cpu", "mps", "cuda")
    assert isinstance(ambiente["argv"], list) and all(isinstance(x, str) for x in ambiente["argv"])


def test_the_tail_is_reported_on_two_scales_and_the_card_can_be_rechecked(tmp_path, monkeypatch):
    """O p90 por desenho infla quando os alvos têm tamanhos diferentes; o da escala do conjunto não.

    No `pp_airfoil` o primeiro dá 0,599 e a média agrupada 0,108 para o mesmo modelo, com o erro **absoluto** plano em
    ângulo de ataque: ali o p90 por desenho mede o quanto o alvo é pequeno. O cartão passa a trazer as duas contas e a
    norma de cada alvo, para que qualquer um reconfaça a segunda em vez de acreditar nela.
    """
    import math

    _, card = _trained(tmp_path, monkeypatch)
    held = card["held_out"]
    assert "relative_l2_p90_shared_scale" in held and "absolute_error_p90" in held
    normas = [linha["target_norm"] for linha in held["per_design"]]
    assert all(n >= 0 for n in normas) and max(normas) > 0
    rms = math.sqrt(sum(n ** 2 for n in normas) / len(normas))
    esperado = sorted(linha["relative_l2"] * linha["target_norm"] / rms for linha in held["per_design"])
    p90 = esperado[min(int(0.9 * (len(esperado) - 1)), len(esperado) - 1)]
    assert held["relative_l2_p90_shared_scale"] == pytest.approx(p90)


def test_a_declared_tolerance_travels_with_the_measurement_that_justifies_it():
    """A tolerância do `pp_airfoil` é 0,13 decidido, e a nota carrega os números que decidiram.

    O 0,05 que estava lá era o **padrão do `FieldFamily`**, herdado sem `tolerance_note`: uma tolerância que ninguém
    escreveu não afirma nada, e ficou apontando para a régua errada — numa família em que a norma do alvo varia 96×
    (1,48 a 141,64), o relativo por desenho mede o tamanho do alvo (correlação −0,80 com o ângulo de ataque) e não o
    erro do modelo (+0,00 no absoluto). O teste prende as duas coisas juntas, o número e a razão dele, para que a
    próxima mudança tenha de mexer nas duas — que é o que faltava para o padrão antigo durar dois meses.
    """
    from pinneapple_neural.lpm_pipeline import FieldFamily, _family_by_name

    familia = _family_by_name("pp_airfoil")
    assert familia.tolerance == pytest.approx(0.13)
    assert familia.tolerance != FieldFamily.tolerance, "0,13 é decisão; o padrão do FieldFamily não é uma"
    nota = familia.tolerance_note
    for numero in ("0,1076", "0,1235", "0,1513", "1,464"):
        assert numero in nota, f"a nota da tolerância não cita {numero}, que é a medição que a sustenta"


def test_a_dataset_from_before_a_card_field_can_still_be_refitted(tmp_path, monkeypatch):
    """Um manifesto antigo não pode impedir um reajuste.

    O `pp_fin` da campanha foi gerado antes de `reference.non_commercial` existir, e `train` quebrava com KeyError ao
    montar o cartão — depois de salvar o modelo, o que faz a falha aparecer como um treino que nunca termina. A
    ausência do campo significa "não declarado", que é o mesmo que a licença livre.
    """
    import json

    from pinneapple_neural import lpm_pipeline

    family = _Bump()
    monkeypatch.setattr(lpm_pipeline, "_family_by_name", lambda name: family)
    generate_dataset(family, tmp_path / "d", n_geometries=6, conditions_per_geometry=1, seed=0)
    manifesto = tmp_path / "d" / "manifest.json"
    dados = json.loads(manifesto.read_text())
    dados["family"]["reference"].pop("non_commercial", None)
    manifesto.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")

    resumo = train(tmp_path / "d", tmp_path / "run", epochs=2, width=16, code=8, n_heads=2, attn_layers=1,
                   attn_heads=2, batch_designs=4, seed=0, device="cpu")
    assert resumo["held_out_relative_l2"] is not None
    cartao = json.loads((tmp_path / "run" / "model" / "card.json").read_text())
    assert "publication" in cartao


def test_the_card_and_the_manifest_say_which_solver_wrote_the_field(tmp_path, monkeypatch):
    """A versão do solver entra na assinatura do cache e no registro — é a metade da reprodutibilidade que faltava.

    O `CASE_VERSION` guarda a versão do **escritor de casos** e nada diz sobre o solver instalado: duas instalações de
    OpenFOAM diferentes assinavam o mesmo cache e o mesmo cartão. Aqui o teste fixa que a versão é lida (ou declarada
    `desconhecida`, que é diferente de inventada), que ela entra na assinatura e que o cartão registra se o acervo foi
    escrito pelos solvers que estão instalados agora.
    """
    from pinneapple_neural.lpm_families_solver import _signature, solver_versions

    versoes = solver_versions()
    assert isinstance(versoes, dict)
    for nome, valor in versoes.items():
        assert nome in ("openfoam", "calculix") and isinstance(valor, str) and valor
    # a assinatura do caso muda com o solver: é o que impede um campo de outra instalação de ser servido do cache
    assert _signature({"family": "x", "case": 1}) != _signature({"family": "x", "case": 2})

    _, card = _trained(tmp_path, monkeypatch)
    assert "solvers" in card["environment"]
    assert card["solvers_match_dataset"] in (True, False, None)
