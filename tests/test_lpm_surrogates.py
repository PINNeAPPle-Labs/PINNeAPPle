"""O filtro da lista: só treina o que é o mesmo caso de uso de um modelo da a commercial physics-AI platform.

A decisão de produto deste módulo é a mesma que a a commercial physics-AI platform tomou do outro lado: um modelo paga quando o campo custa
horas e não cabe numa fórmula. O teste protege as três consequências dela:

* toda família da lista de treino **aparece** no mapa, ligada a um modelo deles — uma família órfã é uma família que
  entrou por gosto, não por critério;
* a régua fica fora da fila: cavidade, degrau, contato e aerofólio custam segundos, e treinar sobre eles não devolve o
  tempo que o treino custou;
* a fila que o ``lpm_queue --plan`` escreve é exatamente essa lista — se um dia divergirem, o documento e a execução
  contariam histórias diferentes.
"""
from __future__ import annotations

from pinneapple_neural.lpm_surrogates import (
    LUMINARY_MODELS,
    SURROGATE_FAMILIES,
    coverage,
    is_surrogate,
)


def test_the_nine_reference_models_are_all_mapped():
    assert len(LUMINARY_MODELS) == 9
    mapped = {name for entry in LUMINARY_MODELS.values() for name in entry["our"]}
    assert mapped == set(SURROGATE_FAMILIES), "o mapa e a lista de treino têm de ser o mesmo conjunto"


def test_every_family_in_the_training_list_points_at_a_model():
    for name in SURROGATE_FAMILIES:
        owners = [model for model, entry in LUMINARY_MODELS.items() if name in entry["our"]]
        assert owners, f"{name} entrou na lista sem um modelo equivalente do outro lado"


def test_the_regua_is_not_in_the_training_list():
    """Os casos que verificam o pipeline custam segundos: um modelo sobre eles não devolve o tempo que custou."""
    for name in ("pp_cavity_ghia", "pp_channelbump", "pp_contact2d", "pp_airfoil_cfd", "pp_airfoil_rans"):
        assert not is_surrogate(name), f"{name} é régua, não é caso de surrogate"


def test_the_coverage_says_which_are_ready_and_what_the_others_need():
    data = coverage()
    assert data["n_models"] == 9 and data["n_families"] == 8
    assert set(data["ready"]) | set(data["needs_conversion"]) == set(SURROGATE_FAMILIES)
    assert not set(data["ready"]) & set(data["needs_conversion"])
    # as que treinam hoje são as que já têm campo de solver ou campanha em disco
    assert set(data["ready"]) == {"pp_shift_wing", "pp_car"}
    for name in data["needs_conversion"]:
        assert data["families"][name]["needs"], f"{name}: o que falta tem de estar escrito"


def test_the_queue_plans_only_the_matching_families(tmp_path):
    from benchmarks import lpm_queue

    planned = lpm_queue.plan(tmp_path, scale="smoke", validation=True)
    planejadas = {name for name in SURROGATE_FAMILIES if f"{name}-smoke" in {j["id"] for j in planned["jobs"]}}
    assert planejadas, "a fila não pode sair vazia"
    assert planejadas <= set(SURROGATE_FAMILIES)
    for fora in ("pp_cavity_ghia", "pp_channelbump", "pp_contact2d", "pp_airfoil_cfd", "pp_airfoil_rans"):
        assert not any(job["id"].startswith(fora) for job in planned["jobs"]), f"{fora} não devia estar na fila"


def test_asking_for_one_family_by_name_still_works(tmp_path):
    from benchmarks import lpm_queue

    planned = lpm_queue.plan(tmp_path, families=["pp_car"], scale="smoke", validation=False)
    assert [job["id"] for job in planned["jobs"]] == ["pp_car-smoke"]
