"""Os portões do VeriPhysics e as métricas de engenharia, aplicados a um campo de superfície em nuvem de pontos.

Os portões de :mod:`pinneapple_veriphysics.surrogate_gates` esperam um *bundle* estruturado — malha regular, eixo,
quadratura —, e é isso que permite calcular conservação, contorno e resíduo neles. Uma superfície de corpo amostrada em
pontos não é um bundle: não tem eixo, e uma diferença finita em "x" não quer dizer nada quando x não é uma direção da
malha. Por isso este módulo existe, e não uma adaptação do outro:

* a **conservação** é medida sobre a quantidade que a família declara exata (:meth:`FieldFamily.field_integral` — o
  calor que entra no dissipador, o empuxo de um bocal), comparando a previsão com o alvo na mesma conta;
* o **contorno** é medido onde a família sabe o valor por construção (:meth:`FieldFamily.field_boundaries` — a
  garganta sônica, a temperatura da base), porque um contorno inventado não é um portão;
* o **resíduo** é medido pela relação que a família declara (:meth:`FieldFamily.field_residual`), e o número que conta
  não é o resíduo da previsão: é o da previsão **contra o do alvo**. Uma família cuja própria referência não satisfaz
  a sua relação não tem resíduo a cobrar de ninguém, e o portão diz isso em vez de passar.

A regra do pacote vale aqui: um portão que não pode ser perguntado é "não aplicável", com a razão escrita, e nunca
"passou". O que a família não declara não vira zero.

    >>> from pinneapple_neural.lpm_stages.gates import surface_gates
    >>> report = surface_gates(family, spec, predicted, reference, tolerance=family.tolerance)
    >>> print(report.summary())
"""
from __future__ import annotations

import numpy as np

from pinneapple_veriphysics.surrogate_gates import (
    SurrogateGateReport,
    SurrogateGateResult,
    relative_l2,
)

__all__ = ["GATES", "engineering_report", "surface_gates"]


GATES = ("accuracy", "conservation", "boundary", "residual")


def _finite(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).ravel()[np.isfinite(np.asarray(values, dtype=np.float64).ravel())]


def _accuracy(predicted: np.ndarray, reference: np.ndarray, tolerance: float) -> SurrogateGateResult:
    value = relative_l2(predicted, reference)
    return SurrogateGateResult("accuracy", bool(value <= tolerance), value, tolerance,
                               "relative L2 against the reference on the held-out points")


def _conservation(family, spec, points, predicted, reference, tolerance: float) -> SurrogateGateResult:
    got = family.field_integral(spec, points, predicted)
    want = family.field_integral(spec, points, reference)
    if got is None or want is None:
        return SurrogateGateResult("conservation", None, None, tolerance,
                                   "a família não declara uma quantidade conservada (field_integral)")
    scale = abs(float(want)) if abs(float(want)) > 0 else 1.0
    value = abs(float(got) - float(want)) / scale
    return SurrogateGateResult("conservation", bool(value <= tolerance), value, tolerance,
                               f"previsão {float(got):.6g} contra alvo {float(want):.6g}")


def _boundary(family, spec, points, predicted, reference, tolerance: float) -> SurrogateGateResult:
    declared = family.field_boundaries(spec, points)
    if not declared:
        return SurrogateGateResult("boundary", None, None, tolerance,
                                   "a família não declara um valor de contorno exato (field_boundaries)")
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    # a escala é por canal: num campo de Mach e pressão, dividir os dois pela mesma raiz quadrada faria o desvio de
    # Mach parecer dez vezes menor do que é
    if reference.shape == predicted.shape and reference.ndim == 2:
        scale = np.sqrt(np.mean(reference ** 2, axis=0))
    else:
        scale = np.full(1 if predicted.ndim == 1 else predicted.shape[1], float(np.sqrt(np.mean(reference ** 2))))
    scale = np.where(scale > 0.0, scale, 1.0)
    worst, named = 0.0, ""
    for name, mask, value in declared:
        mask = np.broadcast_to(np.asarray(mask, dtype=bool), predicted.shape)   # por ponto, ou por ponto e canal
        if not mask.any():
            continue
        deviation = float(np.mean(np.abs(predicted[mask] - float(value)) / np.broadcast_to(scale, predicted.shape)[mask]))
        if deviation >= worst:
            worst, named = deviation, name
    return SurrogateGateResult("boundary", bool(worst <= tolerance), worst, tolerance,
                               f"pior desvio médio no contorno declarado ({named}), relativo à escala do canal")


def _residual(family, spec, points, predicted, reference, tolerance: float) -> SurrogateGateResult:
    got = family.field_residual(spec, points, predicted)
    want = family.field_residual(spec, points, reference)
    if got is None:
        return SurrogateGateResult("residual", None, None, tolerance,
                                   "a família não declara a equação do campo (field_residual)")
    # o resíduo do alvo é o piso: se a própria referência deixa a relação desbalanceada, o portão cobra do modelo o
    # que a referência faz, e não zero
    floor = float(np.median(np.abs(_finite(want)))) if want is not None and _finite(want).size else 0.0
    value = float(np.median(np.abs(_finite(got))))
    limit = max(floor, tolerance)
    return SurrogateGateResult("residual", bool(value <= limit), value, limit,
                               f"mediana do resíduo da previsão; o alvo deixa {floor:.3e} na mesma relação")


def surface_gates(family, spec, predicted: np.ndarray, reference: np.ndarray, *, tolerance: float,
                  points: np.ndarray | None = None, model: str = "", field: str = "") -> SurrogateGateReport:
    """Os quatro portões sobre um corpo: o previsto, o exato, e o que a família declara saber.

    ``predicted`` e ``reference`` são o mesmo campo em unidades físicas, nos mesmos pontos. Um portão que a família
    não declara sai "não aplicável" com a razão — e o relatório imprime a razão, não um traço.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    report = SurrogateGateReport(model=model, bundle_id=getattr(family, "name", ""), field=field)
    report.results = [
        _accuracy(predicted, reference, tolerance),
        _conservation(family, spec, points, predicted, reference, tolerance),
        _boundary(family, spec, points, predicted, reference, tolerance),
        _residual(family, spec, points, predicted, reference, tolerance),
    ]
    return report


def engineering_report(family, spec, predicted: np.ndarray, reference: np.ndarray, *,
                       points: np.ndarray | None = None) -> dict[str, dict[str, float]]:
    """As quantidades que o engenheiro lê, do alvo e da previsão, com o erro de cada uma.

    O L2 de um campo de 960 pontos pode cair enquanto a sustentação erra 20%: o modelo acerta a forma e erra a
    integral, ou o contrário. Este relatório é o que fecha essa distância — ``{métrica: {reference, predicted,
    error}}``, com o erro relativo ao valor de referência. Vazio quando a família não declara métricas.
    """
    want = family.engineering_metrics(spec, points, reference)
    got = family.engineering_metrics(spec, points, predicted)
    out: dict[str, dict[str, float]] = {}
    for name, value in (want or {}).items():
        if name not in got:
            continue
        denominator = abs(float(value)) if abs(float(value)) > 0 else 1.0
        out[name] = {"reference": float(value), "predicted": float(got[name]),
                     "error": abs(float(got[name]) - float(value)) / denominator}
    return out
