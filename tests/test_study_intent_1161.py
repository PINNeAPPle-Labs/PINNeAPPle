import pytest

from pinneapple_flow.studies import classify_study


@pytest.mark.parametrize("goal, expected", [
    ("Reduzir o arrasto aerodinâmico deste carro a 100 km/h variando a inclinação do vidro traseiro e a altura do spoiler.", "design_optimization"),
    ("Quero um simulador de um carro dirigindo na lama rápido o bastante para testar muitos cenários.", "surrogate"),
    ("Reduce drag by varying spoiler height", "design_optimization"),
    ("Decrease pressure loss as a function of pipe diameter", "design_optimization"),
    ("Aumentar a eficiência em função de parâmetros geométricos", "design_optimization"),
    ("Diminuir a massa escolhendo a espessura", "design_optimization"),
    ("Improve efficiency by choosing the diameter", "design_optimization"),
    ("Simulate thousands of cases", "surrogate"),
    ("Simular milhares de casos", "surrogate"),
    ("Compute a reduced-order model", "surrogate"),
    ("Criar um modelo reduzido", "surrogate"),
    ("Simular em tempo real", "surrogate"),
    ("Calculate the drag of a car", "simulation"),
    ("Calculate the drag fast", "simulation"),
    ("Simular rapidamente o escoamento", "simulation"),
    ("Calcular o arrasto de um carro", "simulation"),
    ("Identify unknown parameters from measurements using a fast simulator", "inverse"),
    ("Digital twin with live data and fast simulation", "twin"),
    ("Gêmeo digital com sensores em tempo real", "twin"),
    ("Design a PID controller with fast simulation", "control"),
])
def test_study_intent(goal, expected):
    assert classify_study(goal)[0].kind == expected
