"""Desenho de experimentos: os quatro métodos, as restrições que o espaço impõe, e onde pedir mais simulações.

Um espaço de projeto é um conjunto de faixas, e amostrá-lo mal custa caro de duas maneiras: um sorteio uniforme deixa
buracos e aglomerados (e o buraco é a região em que o modelo fica confiante e errado), e uma amostra que viola uma
restrição física gasta uma simulação para produzir um corpo que não existe — a asa cujo comprimento é menor que a
corda, o trocador com aleta mais espessa que o passo.

Quatro métodos, e por que cada um existe:

``lhs`` / ``sobol``
    baixa discrepância: cada estrato é visitado uma vez (LHS) ou a sequência preenche o espaço de forma mais uniforme
    que qualquer sorteio (Sobol). É o padrão, e o que as famílias da campanha usam;
``random``
    é o **controle**. Sem ele, não há como dizer que a baixa discrepância comprou alguma coisa neste espaço;
``grid`` / ``full_factorial``
    a grade regular, para varredura de sensibilidade e para o caso em que o engenheiro quer *todos* os cantos — e não
    "uma amostra". É o único método que promete cobertura, e o único que explode com a dimensão: 6 parâmetros com 5
    níveis dão 15.625 casos, e isso é um fato a declarar, não um número a descobrir depois.

As restrições são **físicas**, não sintáticas: ``span >= 3·chord``, ``passo >= 2·espessura``, ``temperature`` dentro
da faixa do material. Elas rejeitam o ponto e a rejeição é medida — a taxa de aceitação é uma propriedade do espaço
(um espaço que aceita um em cada vinte custa vinte vezes o orçamento declarado), e vai no relatório.

Onde pedir mais simulações é a interface de aquisição: :class:`Proposer` é o contrato (poucos pontos, uma justificativa
cada), :func:`adaptive_design` é o laço que o consome, e o laço é testável sem modelo nenhum — que é o que permite
usá-lo com a incerteza do LPM, com um GP de :mod:`pinneapple_data.adaptive_sampling` ou com um resíduo de PINN.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

__all__ = [
    "DOE_SCHEMA",
    "METHODS",
    "CallableConstraint",
    "Constraint",
    "Design",
    "ForbiddenCombination",
    "LinearConstraint",
    "RangeConstraint",
    "Space",
    "TrustProposer",
    "UncertaintyProposer",
    "adaptive_design",
    "design",
    "feasible_fraction",
]

DOE_SCHEMA = "pinneapple.lpm.doe/1"

#: os métodos, e o que cada um promete. ``grid`` e ``full_factorial`` são o mesmo gerador com níveis declarados; a
#: diferença é que a grade calcula os níveis e o fatorial os recebe
METHODS = ("lhs", "sobol", "random", "grid", "full_factorial")


@dataclass(frozen=True)
class Space:
    """As faixas do projeto, com a unidade implícita: cada parâmetro é um número em SI, e a faixa é a que vale."""

    bounds: dict[str, tuple[float, float]]
    integers: tuple[str, ...] = ()
    note: str = ""

    @property
    def names(self) -> list[str]:
        return list(self.bounds)

    @property
    def dim(self) -> int:
        return len(self.bounds)

    def unit(self, point: dict[str, float]) -> np.ndarray:
        """O ponto em [0, 1]^d — a coordenada em que a distância entre dois projetos é comparável."""
        row = []
        for name, (low, high) in self.bounds.items():
            span = high - low
            row.append(0.0 if span <= 0 else (float(point[name]) - low) / span)
        return np.asarray(row, dtype=float)

    def from_unit(self, row: Sequence[float]) -> dict[str, float]:
        out = {}
        for name, value in zip(self.bounds, row, strict=True):
            low, high = self.bounds[name]
            value = low + (high - low) * float(value)
            if name in self.integers:
                value = float(int(round(value)))
            out[name] = float(min(max(value, low), high))
        return out

    def clip(self, point: dict[str, float]) -> dict[str, float]:
        return self.from_unit(self.unit(point))

    def contains(self, point: dict[str, float]) -> bool:
        return all(low <= float(point[name]) <= high for name, (low, high) in self.bounds.items())


class Constraint(Protocol):
    """Uma restrição física: o ponto é um corpo que pode existir?"""

    def feasible(self, point: dict[str, float]) -> bool: ...

    def describe(self) -> str: ...


@dataclass(frozen=True)
class LinearConstraint:
    """``Σ cᵢ·xᵢ <= limite`` (ou ``>=``, com ``sense``): o que a maior parte das restrições de projeto é."""

    coefficients: dict[str, float]
    limit: float
    sense: str = "<="
    note: str = ""

    def feasible(self, point: dict[str, float]) -> bool:
        total = sum(float(c) * float(point.get(k, 0.0)) for k, c in self.coefficients.items())
        return total <= self.limit if self.sense == "<=" else total >= self.limit

    def describe(self) -> str:
        terms = " + ".join(f"{c:g}·{k}" for k, c in self.coefficients.items())
        return f"{terms} {self.sense} {self.limit:g}" + (f" ({self.note})" if self.note else "")


@dataclass(frozen=True)
class RangeConstraint:
    """Um parâmetro que depende de outro: a razão de aspecto entre 2 e 8 — ``low·other <= x <= high·other``."""

    name: str
    other: str
    low: float = -math.inf
    high: float = math.inf
    note: str = ""

    def feasible(self, point: dict[str, float]) -> bool:
        value = float(point.get(self.name, 0.0))
        reference = float(point.get(self.other, 0.0))
        return self.low * reference <= value <= self.high * reference

    def describe(self) -> str:
        return f"{self.low:g}·{self.other} <= {self.name} <= {self.high:g}·{self.other}"


@dataclass(frozen=True)
class ForbiddenCombination:
    """Combinações que não existem: quando **todas** as faixas declaradas são satisfeitas ao mesmo tempo, o ponto cai.

    ``forbidden={"material": (3, 3), "temperature": (600, 1200)}`` recusa o material 3 acima de 600 K e aceita o resto;
    ``forbidden={"alpha": (-4, -2), "span": (0.5, 3)}`` recusa só a esquina de incidência baixa com vão curto. É a
    forma que aceita parâmetro discreto (a faixa de um valor só) sem exigir que o amostrador sorteie o discreto.
    """

    forbidden: dict[str, tuple[float, float]]
    note: str = ""

    def feasible(self, point: dict[str, float]) -> bool:
        return not all(low <= float(point.get(k, math.nan)) <= high for k, (low, high) in self.forbidden.items())

    def describe(self) -> str:
        parts = [f"{k} ∈ [{low:g}, {high:g}]" for k, (low, high) in self.forbidden.items()]
        return "não pode: " + " e ".join(parts)


@dataclass(frozen=True)
class CallableConstraint:
    """A restrição que não é linear nem de razão — a que só uma função sabe, com um rótulo para o relatório."""

    function: Callable[[dict[str, float]], bool]
    label: str = "restrição do usuário"

    def feasible(self, point: dict[str, float]) -> bool:
        return bool(self.function(point))

    def describe(self) -> str:
        return self.label


@dataclass
class Design:
    """O que o desenho produziu, com o que ele recusou e por quê."""

    space: Space
    method: str
    points: list[dict[str, float]]
    unit: np.ndarray
    constraints: tuple[Constraint, ...] = ()
    accepted: int = 0
    proposed: int = 0
    rejected: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    seed: int = 0
    schema: str = DOE_SCHEMA

    @property
    def acceptance(self) -> float:
        """A fração das propostas que virou ponto: abaixo de 0,5 o orçamento declarado não paga o espaço."""
        return self.accepted / self.proposed if self.proposed else 0.0

    def spacing(self) -> dict[str, float]:
        """A distância mínima entre pontos (maximin) e a média das distâncias aos vizinhos, em unidades de [0,1].

        É a medida de que a baixa discrepância comprou alguma coisa: uma amostra que cobre tem vizinho mais próximo
        longe; um aglomerado tem vizinho colado e um buraco do outro lado.
        """
        if len(self.unit) < 2:
            return {"min": 0.0, "mean_nearest": 0.0}
        distance = np.linalg.norm(self.unit[:, None, :] - self.unit[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.min(axis=1)
        return {"min": float(nearest.min()), "mean_nearest": float(nearest.mean())}

    def as_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "method": self.method, "seed": self.seed, "dim": self.space.dim,
                "bounds": {k: list(v) for k, v in self.space.bounds.items()},
                "proposed": self.proposed, "accepted": self.accepted, "rejected": self.rejected,
                "acceptance": round(self.acceptance, 6), "reasons": dict(self.reasons),
                "constraints": [c.describe() for c in self.constraints], "spacing": self.spacing()}


def _unit_points(n: int, dim: int, method: str, seed: int) -> np.ndarray:
    """``n`` pontos em [0, 1]^dims pelo método pedido. A grade devolve todos os cantos dos níveis dela."""
    if dim <= 0:
        return np.zeros((n, 0))
    if method == "random":
        return np.random.default_rng(seed).random((n, dim))
    if method in ("lhs", "sobol"):
        from scipy.stats import qmc

        engine = qmc.Sobol(dim, scramble=True, seed=seed) if method == "sobol" else qmc.LatinHypercube(dim, seed=seed)
        return engine.random(n)
    if method in ("grid", "full_factorial"):
        levels = max(2, int(round(n ** (1.0 / dim))))
        axis = np.linspace(0.0, 1.0, levels)
        mesh = np.meshgrid(*([axis] * dim), indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)
    raise ValueError(f"método de amostragem {method!r} não existe; conhecidos: {', '.join(METHODS)}")


def design(space: Space, n: int, *, method: str = "lhs", seed: int = 0, constraints: Iterable[Constraint] = (),
           attempts: int = 400) -> Design:
    """``n`` pontos que satisfazem as restrições, com a taxa de aceitação medida — ou uma exceção que diz por quê.

    A tentativa é por ponto: um ponto que viola uma restrição é **substituído** por outro, não descartado (senão o
    desenho devolveria menos casos que o pedido e a campanha acharia que rodou tudo). Quando o número de tentativas se
    esgota, a exceção diz a taxa e a restrição que mais rejeitou: um espaço que aceita 2 % é um espaço cujo orçamento
    é 50× o declarado, e é isso que precisa ser corrigido — não o amostrador.
    """
    if n < 1:
        raise ValueError(f"n = {n}: um desenho tem pelo menos um ponto")
    constraints = tuple(constraints)
    complete = method in ("grid", "full_factorial")
    # a grade é **exaustiva por construção**: os níveis saem de n, e o que a grade devolve é todo o produto cartesiano
    # deles. Substituir o ponto recusado por outro não existe aqui — o ponto recusado simplesmente não pertence ao
    # desenho, e o número final é o que se pode rodar
    rows = _unit_points(n, space.dim, method, seed) if complete else \
        _unit_points(n * max(1, 4), space.dim, method, seed)
    points: list[dict[str, float]] = []
    unit: list[np.ndarray] = []
    reasons: Counter[str] = Counter()
    proposed = rejected = 0
    for row in rows:
        if not complete and len(points) >= n:
            break
        proposed += 1
        point = space.from_unit(row)
        failed = [c for c in constraints if not c.feasible(point)]
        if failed:
            rejected += 1
            for constraint in failed:
                reasons[constraint.describe()] += 1
            continue
        points.append(point)
        unit.append(np.asarray(row, dtype=float))
    if len(points) < n and not complete:
        if not constraints:
            raise RuntimeError(f"o amostrador devolveu {len(points)} pontos para {n} pedidos")
        top = reasons.most_common(3)
        raise RuntimeError(f"o desenho não fechou {n} pontos em {proposed} propostas: a aceitação foi "
                           f"{len(points) / max(proposed, 1):.1%} e as restrições que mais rejeitaram foram "
                           f"{[f'{k} ({v})' for k, v in top]}; afrouxe a restrição ou reduza n")
    return Design(space=space, method=method, points=points, unit=np.vstack(unit), constraints=constraints,
                  accepted=len(points), proposed=proposed, rejected=rejected, reasons=dict(reasons), seed=seed)


def feasible_fraction(space: Space, constraints: Iterable[Constraint] = (), *, n: int = 400,
                      seed: int = 0) -> dict[str, Any]:
    """Quanto do espaço declarado é fisicamente possível — uma propriedade do espaço, não do desenho.

    Antes de enfileirar uma campanha, este número diz se as faixas fazem sentido: 0,02 quer dizer que 98 % do que a
    campanha vai sortear não é corpo, e que o custo real é cinquenta vezes o previsto.
    """
    constraints = tuple(constraints)
    rows = _unit_points(n, space.dim, "lhs", seed)
    reasons: Counter[str] = Counter()
    accepted = 0
    for row in rows:
        point = space.from_unit(row)
        failed = [c for c in constraints if not c.feasible(point)]
        if failed:
            for constraint in failed:
                reasons[constraint.describe()] += 1
        else:
            accepted += 1
    return {"fraction": accepted / max(len(rows), 1), "accepted": accepted, "drawn": int(len(rows)),
            "reasons": dict(reasons.most_common(5)), "constraints": [c.describe() for c in constraints]}


# ------------------------------------------------------------------------------------- amostragem adaptativa
class Proposer(Protocol):
    """O contrato da aquisição: onde simular a seguir, e por quê.

    Um ``Proposer`` não resolve nada e não conhece o solver: recebe o que já existe (os pontos, os valores que a
    referência devolveu e o escore de incerteza de cada um, quando houver) e devolve pontos novos. É o que permite
    usar a mesma interface com a confiança do LPM, com a variância de um GP e com o resíduo de uma PINN.
    """

    def propose(self, n: int, state: dict[str, Any]) -> list[dict[str, float]]: ...


@dataclass
class UncertaintyProposer:
    """A aquisição que já existe na campanha: perturba os pontos cuja incerteza está perto do limiar de decisão.

    Não é a melhor aquisição possível — é a que mediu ganho de 1,9 % sobre o controle em ``pp_thermalstress``, e a
    honestidade sobre isso é parte do contrato: o laço registra o que cada rodada custou e o que comprou.
    """

    spread: float = 0.15
    threshold: float = 0.5

    def propose(self, n: int, state: dict[str, Any]) -> list[dict[str, float]]:
        points = state["points"]
        scores = np.asarray(state.get("scores") or [0.0] * len(points), dtype=float)
        space: Space = state["space"]
        rng = np.random.default_rng(int(state.get("seed", 0)) + int(state.get("round", 0)))
        order = sorted(range(len(points)), key=lambda i: abs(scores[i] - self.threshold))
        out = []
        for k in range(n):
            base = points[order[k % max(len(order), 1)]] if order else space.from_unit(rng.random(space.dim))
            point = {}
            for name, value in base.items():
                low, high = space.bounds[name]
                step = self.spread * (high - low)
                point[name] = float(min(max(value + rng.normal(0.0, step), low), high))
            out.append(point)
        return out


@dataclass
class TrustProposer:
    """A aquisição ligada à **confiança do modelo do LPM**: propõe onde ele está menos confiante.

    O :class:`UncertaintyProposer` perturbava os pontos com escore perto de um limiar escolhido a dedo — serve para
    provar o laço, não para decidir a próxima simulação. Este usa o que a campanha já tem: ``lpm_stages.trust``
    devolve, para um desenho, a distância ao treino medida e a **calibração** que a transforma em confiança em [0, 1]
    (``trust.calibrate``/``calibrate_from_scores``). A aquisição é a mais simples que se sustenta numa calibração:
    sorteia candidatos, mede a confiança de cada um, e devolve os ``n`` menos confiáveis.

    ``score`` é o escore **cru** de um ponto do DOE (o ``ood_score`` do modelo, tipicamente ``1.0`` dentro do treino e
    crescente fora dele), e ``calibration`` o mapa ``cru → confiança``. Sem calibração, a confiança cai como
    ``1/(1 + escore)`` e o propositor diz isso de si mesmo em :attr:`calibrated` — um número de confiança inventado
    sem tabela publicada é pior que a incerteza crua.

    Um ponto que o ``score`` não consegue avaliar (a geometria do caso não fecha, o modelo não carrega) é **contado e
    descartado**, e não vira proposta: a aquisição que engole a exceção propõe o que não sabe medir.
    """

    score: Callable[[dict[str, float]], float]
    calibration: Any = None
    candidates: int = 96
    spread: float = 0.25
    #: o que a última chamada mediu: ``[{"confidence", "raw", "point"}]``, do menos confiável para o mais
    last: list[dict[str, Any]] = field(default_factory=list)
    refused: int = 0

    @property
    def calibrated(self) -> bool:
        return self.calibration is not None

    def confidence(self, point: dict[str, float]) -> float:
        """A confiança em [0, 1] deste ponto; sem calibração, uma queda monótona no escore cru."""
        raw = float(self.score(point))
        if self.calibration is not None:
            return float(self.calibration(raw))
        return float(1.0 / (1.0 + max(raw, 0.0)))

    def propose(self, n: int, state: dict[str, Any]) -> list[dict[str, float]]:
        points = state["points"]
        space: Space = state["space"]
        rng = np.random.default_rng(int(state.get("seed", 0)) * 7919 + int(state.get("round", 0)) * 101)
        existing = [dict(point) for point in points]
        measured: list[tuple[float, float, dict[str, float]]] = []
        self.refused = 0
        for index in range(max(int(self.candidates), int(n))):
            if index % 2 == 0 and existing:
                # metade em volta do ponto conhecido: a região de fronteira da confiança é onde a próxima medida
                # ensina mais, e o ponto já avaliado mais próximo dela é o começo natural da busca
                base = existing[int(rng.integers(len(existing)))]
                candidate = {}
                for name, value in base.items():
                    low, high = space.bounds[name]
                    step = self.spread * (high - low)
                    candidate[name] = float(min(max(value + rng.normal(0.0, step), low), high))
            else:
                candidate = space.from_unit(rng.random(space.dim))
            try:
                raw = float(self.score(candidate))
            except Exception:                                     # noqa: BLE001 - o motivo é a recusa
                self.refused += 1
                continue
            confidence = float(self.calibration(raw)) if self.calibration is not None else 1.0 / (1.0 + max(raw, 0.0))
            measured.append((confidence, raw, candidate))
        measured.sort(key=lambda item: (item[0], item[1]))
        out: list[dict[str, float]] = []
        self.last = []
        for confidence, raw, candidate in measured:
            if any(_same(candidate, other) for other in existing):
                continue
            existing.append(candidate)
            out.append(candidate)
            self.last.append({"confidence": round(confidence, 6), "raw": round(raw, 6), "point": candidate})
            if len(out) >= int(n):
                break
        return out

    @classmethod
    def from_model(cls, model: Any, build_design: Callable[[dict[str, float]], Any], *,
                   designs: Iterable[Any] = (), **kwargs: Any) -> TrustProposer:
        """O atalho para o modelo do LPM: o escore é ``model.ood(build_design(ponto))['ood_score']``.

        ``designs`` são desenhos que o modelo já conhece (os do treino): as confianças deles são a tabela da
        calibração, exatamente como :func:`pinneapple_neural.lpm_stages.trust.calibrate` faz — e medir uma vez e
        usar a tabela evita uma segunda passada pelo modelo para cada ponto.
        """
        from pinneapple_neural.lpm_stages import trust as trust_module

        def score(point: dict[str, float]) -> float:
            return float(model.ood(build_design(point))["ood_score"])

        known = list(designs)
        calibration = None
        if len(known) >= 2:
            calibration = trust_module.calibrate_from_scores([float(model.ood(design)["ood_score"]) for design in known])
        proposer = cls(score=score, calibration=calibration, **kwargs)
        return proposer


def adaptive_design(evaluate: Callable[[dict[str, float]], float], space: Space, budget: int, *,
                    initial: int = 8, method: str = "lhs", seed: int = 0,
                    constraints: Iterable[Constraint] = (), proposer: Proposer | None = None,
                    score: Callable[[list[dict[str, float]], list[float]], Sequence[float]] | None = None,
                    batch: int = 1) -> dict[str, Any]:
    """O laço: desenho inicial, avalia, propõe onde a incerteza é maior, avalia de novo — até o orçamento.

    ``score`` transforma (pontos, valores) no escore de incerteza que o ``proposer`` consome; sem ela, o escore é a
    distância ao ponto avaliado mais próximo — que é a aquisição "explore o vazio", suficiente para provar o laço sem
    modelo nenhum. O que sai é o registro completo: cada rodada com os pontos, os valores, o custo acumulado e quantas
    propostas a restrição recusou. Sem esse registro, uma rodada adaptativa não se distingue de uma rodada aleatória.
    """
    constraints = tuple(constraints)
    budget = int(budget)
    if budget < 1:
        raise ValueError("o orçamento tem de ser positivo")
    start = min(int(initial), budget)
    first = design(space, start, method=method, seed=seed, constraints=constraints)
    points: list[dict[str, float]] = list(first.points)
    values: list[float] = [float(evaluate(point)) for point in points]
    trace = [{"round": 0, "added": len(points), "points": points, "values": values, "rejected": first.rejected,
              "fallback": False}]
    proposer = proposer or UncertaintyProposer()
    rounds = 0
    while len(points) < budget:
        rounds += 1
        scores = list(score(points, values)) if score else _spread_scores(space, points)
        state = {"points": points, "values": values, "scores": scores, "space": space, "seed": seed,
                 "round": rounds}
        wanted = min(int(batch) if batch else 1, budget - len(points))
        proposals = list(proposer.propose(wanted, state))
        added, refused = [], 0
        for candidate in proposals:
            point = space.clip({k: float(v) for k, v in candidate.items() if k in space.bounds})
            if any(not c.feasible(point) for c in constraints):
                refused += 1
                continue
            if any(_same(point, other) for other in points):
                refused += 1
                continue
            points.append(point)
            values.append(float(evaluate(point)))
            added.append(point)
            if len(points) >= budget:
                break
        fallback = False
        if not added and len(points) < budget:
            # a aquisição empacou (todas as propostas caíram em ponto já avaliado ou fora da restrição). Cair para um
            # sorteio de baixa discrepância é melhor que devolver menos que o orçamento em silêncio — e a queda fica
            # registrada na rodada, que é o que impede o relatório de chamar isso de aquisição
            fallback = True
            extra = design(space, min(int(batch) if batch else 1, budget - len(points)), method="lhs",
                           seed=seed + 97 * rounds, constraints=constraints)
            for point in extra.points:
                if any(_same(point, other) for other in points):
                    continue
                points.append(point)
                values.append(float(evaluate(point)))
                added.append(point)
        trace.append({"round": rounds, "added": len(added), "points": added, "rejected": refused,
                      "fallback": fallback, "values": values[-len(added):] if added else [],
                      "acquisition": list(getattr(proposer, "last", []) or []),
                      "acquisition_refused": int(getattr(proposer, "refused", 0) or 0)})
        if not added:
            break
    return {"schema": DOE_SCHEMA, "space": space, "points": points, "values": values, "trace": trace,
            "rounds": rounds, "budget": budget, "constraints": [c.describe() for c in constraints],
            "spent": len(points), "acceptance": len(points) / max(sum(t["added"] + t["rejected"] for t in trace), 1)}


def _spread_scores(space: Space, points: list[dict[str, float]]) -> list[float]:
    """Sem modelo: a incerteza de um ponto é a distância dele ao avaliado mais próximo, em unidades de [0,1]."""
    if len(points) < 2:
        return [0.0] * len(points)
    unit = np.vstack([space.unit(point) for point in points])
    distance = np.linalg.norm(unit[:, None, :] - unit[None, :, :], axis=2)
    np.fill_diagonal(distance, np.inf)
    return [float(v) for v in distance.min(axis=1)]


def _same(a: dict[str, float], b: dict[str, float], tolerance: float = 1e-12) -> bool:
    return all(abs(float(a[k]) - float(b[k])) <= tolerance for k in a)
