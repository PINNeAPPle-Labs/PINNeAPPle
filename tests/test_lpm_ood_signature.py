"""O alarme de fora da faixa: a assinatura é o desenho inteiro — geometria **e** parâmetros.

O que este arquivo protege é o defeito que fez o carro responder com confiança a casos que não conhecia: quando a
família varre o parâmetro sobre uma nuvem de pontos fixa, todos os desenhos têm o mesmo código de geometria; a
referência do OOD colapsava para uma linha só, o detector se recusava a opinar e o alarme nunca tocava. O teste monta
exatamente esse caso — pontos iguais, parâmetros diferentes — e cobra as três coisas: as assinaturas são distintas, o
desenho fora da faixa acusa, e o desenho dentro dela não.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pinneapple_neural.lpm import Design, LargePhysicsModel  # noqa: E402


def _modelo(n_params: int = 2) -> LargePhysicsModel:
    return LargePhysicsModel(dim=3, n_fields=1, n_params=n_params, radii=(0.1, 0.4), n_freq=2, width=16, code=8,
                             n_heads=2, backbone="mlp")


def _design(params: list[float], pontos: torch.Tensor | None = None) -> Design:
    p = torch.tensor(pontos if pontos is not None else [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                                        [0.0, 0.0, 1.0], [0.5, 0.5, 0.5]], dtype=torch.float32)
    n = torch.tensor([[1.0, 0.0, 0.0]] * len(p), dtype=torch.float32)
    return Design(points=p, normals=n, query=p.clone(), params=torch.tensor(params, dtype=torch.float32),
                  target=torch.zeros(len(p), 1))


def test_shared_points_with_different_parameters_are_different_signatures():
    modelo = _modelo()
    treino = [_design([i / 10.0, 0.5]) for i in range(6)]
    modelo.remember_training_set(treino)
    assert len(modelo.train_codes) == 6, "parâmetros diferentes sobre a mesma nuvem de pontos são desenhos diferentes"
    from pinneapple_neural.lpm import shape_profile

    n_forma = shape_profile(_design([0.0, 0.0]).points, _design([0.0, 0.0]).normals).numel()
    assert modelo.train_codes.shape[-1] == 8 + 2 + n_forma, \
        "a assinatura é o código de geometria, os parâmetros e o perfil de forma"


def test_a_design_outside_the_trained_range_is_flagged_and_one_inside_is_not():
    modelo = _modelo()
    modelo.remember_training_set([_design([i / 10.0, 0.5]) for i in range(6)])
    modelo.calibrate_ood([_design([0.25, 0.5]), _design([0.75, 0.5])])

    dentro = modelo.ood(_design([0.35, 0.5]))
    fora = modelo.ood(_design([3.0, 0.5]))
    assert dentro["ood"] is False, dentro
    assert fora["ood"] is True, fora
    assert any("outside the trained range" in r for r in fora["reasons"])


def test_without_a_training_reference_the_detector_says_so_instead_of_pretending():
    """Um modelo sem referência não pode responder "está tudo bem": ele diz que não sabe."""
    relatorio = _modelo().ood(_design([0.5, 0.5]))
    assert relatorio["ood"] is False
    assert relatorio["reasons"] == ["no training reference stored"]
    assert relatorio["extrapolates"] is False


def test_the_record_says_which_of_the_two_causes_fired():
    """Duas causas cabem no mesmo alarme, e o cartão tem de poder separá-las.

    O carro registrava quatro desenhos "sinalizados" com escore 0,02 contra limiar 1,5 — e nenhuma linha dizendo por
    quê. A causa era a faixa de operação (60 m/s acima de tudo o que o treino cobriu), não a distância: `extrapolates`
    é esse caso, e o escore fica onde está, pequeno, porque a régua da assinatura não tem o que acusar.
    """
    modelo = _modelo()
    modelo.remember_training_set([_design([i / 10.0, 0.5]) for i in range(6)])
    modelo.calibrate_ood([_design([0.25, 0.5]), _design([0.75, 0.5])])

    fora_da_faixa = modelo.ood(_design([3.0, 0.5]))
    assert fora_da_faixa["ood"] is True and fora_da_faixa["extrapolates"] is True
    assert any("outside the trained range" in r for r in fora_da_faixa["reasons"]), \
        "quem lê o cartão tem de saber que a causa foi a faixa, e não a distância"

    dentro = modelo.ood(_design([0.35, 0.5]))
    assert dentro["ood"] is False and dentro["extrapolates"] is False


def test_the_threshold_is_calibrated_on_validation_and_never_below_the_floor():
    modelo = _modelo()
    modelo.remember_training_set([_design([i / 10.0, 0.5]) for i in range(6)])
    limiar = modelo.calibrate_ood([_design([0.15, 0.5]), _design([0.85, 0.5])])
    assert limiar >= 1.5
    assert float(modelo.ood_factor) == pytest.approx(limiar)


def test_a_checkpoint_without_the_new_buffers_still_loads():
    """Um ``model.pt`` de antes do limiar não pode impedir a leitura do modelo — os buffers novos ganham o padrão."""
    from pinneapple_neural.lpm_stages.fit import _complete_state

    modelo = _modelo()
    estado = {k: v for k, v in modelo.state_dict().items() if k != "ood_factor"}
    completo = _complete_state(modelo, estado)
    assert "ood_factor" in completo and torch.equal(completo["ood_factor"], modelo.ood_factor)


def test_the_reference_is_the_spread_of_the_design_space_not_the_step_between_near_duplicates():
    """O reservatório: um projeto só, variando o passo de tempo. Toda entrada de treino tem um quase-duplicado ao
    lado; medir a escala pelo vizinho mais próximo faz o passo do tempo virar a régua e todo desenho parecer longe."""
    modelo = _modelo()
    treino = [_design([i / 40.0, 0.5]) for i in range(40)]
    modelo.remember_training_set(treino)
    validacao = [_design([i / 40.0 + 0.0125, 0.5]) for i in range(0, 40, 4)]
    limiar = modelo.calibrate_ood(validacao)
    dentro = modelo.ood(_design([0.5, 0.5]))
    assert dentro["ood"] is False, (dentro, limiar)
    assert dentro["ood_score"] < 1.0, "um desenho no meio do espaço de projeto não pode estar a 39 escalas de casa"


def test_the_score_does_not_depend_on_the_units_the_parameter_is_measured_in():
    """Um parâmetro medido em milhões e o mesmo medido em unidades têm de dar a mesma nota: "fora da faixa" é uma
    fração da faixa treinada, não um número de unidades — em unidade crua, 0,1 num parâmetro que vai de 1 a 3 e 0,1
    num que vai de 26 a 7.589 valeriam o mesmo, e a geometria desapareceria da soma."""
    def nota(escala: float) -> float:
        modelo = _modelo()
        treino = [_design([escala * i / 10.0, 0.5]) for i in range(10)]
        modelo.remember_training_set(treino)
        return modelo.ood(_design([escala * 1.05, 0.5]))["ood_score"]

    em_unidades, em_milhoes = nota(1.0), nota(1_000_000.0)
    assert em_milhoes == pytest.approx(em_unidades, rel=0.05), (em_unidades, em_milhoes)


def _nuvem(semente: int, n: int = 40) -> list[list[float]]:
    import random

    r = random.Random(semente)
    return [[r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-0.2, 0.2)] for _ in range(n)]


def test_a_novel_body_with_a_familiar_condition_is_flagged_on_the_shape_scale():
    """A falha que o teste do carro não pegava: forma nova, condição conhecida.

    Numa família que roda várias condições por corpo, a distância típica entre desenhos de treino é a distância entre
    condições — um corpo de forma inédita com uma condição conhecida caberia dentro dessa escala e passaria como
    conhecido. Medindo cada bloco contra a sua própria escala, a forma nova acusa mesmo com a condição familiar.
    """
    modelo = _modelo()
    treino = [_design([i / 10.0, 0.5], pontos=_nuvem(i)) for i in range(6)]
    modelo.remember_training_set(treino)
    modelo.calibrate_ood([_design([0.25, 0.5], pontos=_nuvem(i)) for i in range(6, 9)])
    familiar = modelo.ood(_design([0.3, 0.5], pontos=_nuvem(0)))
    nova = modelo.ood(_design([0.3, 0.5], pontos=[[x * 6.0, y, z] for x, y, z in _nuvem(99)]))
    assert familiar["ood"] is False, familiar
    assert nova["ood"] is True, nova


def test_a_block_that_does_not_vary_in_training_does_not_divide_by_zero():
    """O reservatório: todas as entradas com o mesmo código de geometria. A régua da forma não opina — a da condição sim."""
    modelo = _modelo()
    pontos = _nuvem(7)
    modelo.remember_training_set([_design([i / 10.0, 0.5], pontos=pontos) for i in range(8)])
    relatorio = modelo.ood(_design([0.35, 0.5], pontos=pontos))
    assert relatorio["ood"] is False and relatorio["ood_score"] < 1.5, relatorio
    fora = modelo.ood(_design([0.35, 9.0], pontos=pontos))
    assert "operating parameters" in " ".join(fora["reasons"]), fora


def test_the_shape_profile_sees_a_change_that_the_network_code_does_not():
    """A medição que motivou o perfil: média sobre pontos não vê arranjo.

    Um corpo com o triplo de aletas muda a distribuição das distâncias entre pares de pontos mesmo quando muda pouco
    a média das posições. O perfil é determinístico e não tem peso treinável — o mesmo corpo tem de dar o mesmo vetor
    em qualquer chamada.
    """
    from pinneapple_neural.lpm import shape_profile

    def chapa(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        ys = torch.linspace(0.0, 1.0, n)
        pontos = torch.stack([torch.zeros(n), ys, torch.zeros(n)], dim=1)
        return pontos, torch.tensor([[0.0, 1.0, 0.0]] * n)

    poucas, normais = chapa(12)
    muitas = [torch.stack([torch.full((12,), float(i) * 0.05), torch.linspace(0.0, 1.0, 12), torch.zeros(12)], dim=1)
              for i in range(6)]
    muitas = torch.cat(muitas)
    perfil_poucas = shape_profile(poucas, normais)
    perfil_muitas = shape_profile(muitas, torch.tensor([[0.0, 1.0, 0.0]] * len(muitas)))
    assert torch.equal(perfil_poucas, shape_profile(poucas, normais)), "o perfil não pode depender de semente"
    assert float((perfil_muitas - perfil_poucas).norm()) > 0.1, "seis chapas não podem parecer uma"


def test_a_shape_the_model_never_saw_is_flagged_through_the_profile_block():
    """O alarme atende ao bloco de forma mesmo com a condição de operação familiar.

    O treino tem de variar a forma (de duas a sete chapas): um acervo com **uma** geometria não dá régua de forma a
    ninguém, e o bloco se cala — que é o comportamento certo, e por isso o teste não pode montar esse caso.
    """
    def chapas(n: int) -> list[list[float]]:
        return torch.cat([torch.stack([torch.full((12,), float(i) * 0.05), torch.linspace(0.0, 1.0, 12),
                                       torch.zeros(12)], dim=1) for i in range(n)]).tolist()

    modelo = _modelo()
    treino = [_design([i / 10.0, 0.5], pontos=chapas(2 + i)) for i in range(6)]
    modelo.remember_training_set(treino)
    modelo.calibrate_ood([_design([0.25, 0.5], pontos=chapas(3)), _design([0.75, 0.5], pontos=chapas(6))])
    assert modelo.ood(_design([0.5, 0.5], pontos=chapas(4)))["ood"] is False, "quatro chapas estão entre duas e sete"
    assert modelo.ood(_design([0.5, 0.5], pontos=chapas(40)))["ood"] is True
