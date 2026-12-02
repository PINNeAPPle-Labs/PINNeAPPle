"""Qualidade da malha: o que mede cada elemento, e o que decide se o número convergiu com a malha.

Duas perguntas, e a segunda é a que a campanha precisa:

**A malha é boa?** Volume de cada célula (e o **sinal** dele: elemento invertido tem volume negativo), elemento
degenerado, razão de aspecto, distorção angular, conectividade — quantos componentes, quantas faces de fronteira,
quantas faces compartilhadas por mais de duas células. Um solver aceita uma malha ruim e devolve um campo plausível; a
métrica é o que diz antes que o número não significa nada.

**O campo mudou quando a malha mudou?** É a independência de malha, e a resposta honesta não é "parece igual": é o
**Grid Convergence Index** de Roache — três malhas, a ordem observada de convergência estimada das próprias soluções,
o valor extrapolado para ``h → 0`` e a faixa de incerteza da malha fina. Um GCI de 2 % diz que a malha fina está a
2 % do contínuo; um GCI de 30 % diz que o número publicado é da malha, não da física.

O módulo não conhece o solver: recebe o que cada nível devolveu (``h`` e o valor da quantidade de interesse) e faz a
conta. É por isso que ele serve tanto ao OpenFOAM quanto ao CalculiX e ao campo de uma família analítica.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from pinneapple_data.cae.model import CELL_EDGES, CELL_FACES, Mesh

__all__ = ["QUALITY_SCHEMA", "assess", "cell_measures", "check", "gci", "mesh_independence"]

QUALITY_SCHEMA = "pinneapple.lpm.quality/1"

#: os pisos que um solver costuma exigir. Não são a verdade revelada: são o que a campanha adota e **declara** no
#: cartão — mudar um destes números muda quantas malhas passam, e por isso eles moram aqui e não espalhados
THRESHOLDS: dict[str, float] = {
    "min_volume_ratio": 1e-10,        # menor volume / volume mediano
    "max_aspect_ratio": 50.0,         # maior aresta / menor aresta por elemento
    "min_angle_deg": 5.0,             # menor ângulo de face
    "max_skewness": 0.95,             # 1 - ângulo mínimo / ângulo ideal, por elemento
    "max_nonmanifold_faces": 0.0,
    "max_negative_volumes": 0.0,
    "max_degenerate": 0.0,
}


# -------------------------------------------------------------------------------------------------- por elemento
def _tet_volume(points: np.ndarray) -> np.ndarray:
    a, b, c, d = (points[:, i] for i in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def _hexa_volume(points: np.ndarray) -> np.ndarray:
    """A decomposição do hexaedro (VTK) em seis tetraedros pela diagonal 0-6 — a de Kuhn.

    Cinco tetraedros bastam para cobrir um cubo, mas **não** com esta diagonal: a decomposição em cinco que circula por
    aí soma 5/6 do volume quando aplicada à numeração do VTK, e o erro é silencioso (todo elemento dá positivo, a soma
    é que não fecha). Os seis são a decomposição que tilela o cubo com qualquer paralelepípedo, e a soma dos volumes é
    o volume do corpo — conferida em ``test_structured_mesh_volume_is_the_box_volume``.
    """
    tets = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])
    return sum(_tet_volume(points[:, tet]) for tet in tets)


def _wedge_volume(points: np.ndarray) -> np.ndarray:
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]])
    return sum(_tet_volume(points[:, tet]) for tet in tets)


def _pyramid_volume(points: np.ndarray) -> np.ndarray:
    tets = np.array([[0, 1, 2, 4], [0, 2, 3, 4]])
    return sum(_tet_volume(points[:, tet]) for tet in tets)


def _triangle_area(points: np.ndarray) -> np.ndarray:
    a, b, c = (points[:, i] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _quad_area(points: np.ndarray) -> np.ndarray:
    return _triangle_area(points[:, [0, 1, 2]]) + _triangle_area(points[:, [0, 2, 3]])


_VOLUME = {"tetra": _tet_volume, "hexahedron": _hexa_volume, "wedge": _wedge_volume, "pyramid": _pyramid_volume,
           "triangle": _triangle_area, "quad": _quad_area}


def cell_measures(mesh: Mesh) -> dict[str, np.ndarray]:
    """Volume (ou área, em 2-D) **com sinal**, razão de aspecto e menor ângulo de cada célula, na ordem global."""
    measures, aspect, min_angle, kinds = [], [], [], []
    for block in mesh.blocks:
        kind = block.linear
        conn = np.asarray(block.corners, dtype=np.int64)
        if kind not in _VOLUME:
            raise ValueError(f"tipo de célula {kind!r} sem medida de volume")
        points = np.asarray(mesh.points, dtype=float)[conn]
        measures.append(_VOLUME[kind](points))
        edges = CELL_EDGES.get(kind)
        if edges:
            lengths = np.stack([np.linalg.norm(points[:, b] - points[:, a], axis=1) for a, b in edges], axis=1)
            shortest = np.maximum(lengths.min(axis=1), 1e-300)
            aspect.append(lengths.max(axis=1) / shortest)
            min_angle.append(_min_face_angle(points, kind))
        else:                                                       # pragma: no cover - tipo fora das tabelas
            aspect.append(np.full(len(conn), np.nan))
            min_angle.append(np.full(len(conn), np.nan))
        kinds.extend([kind] * len(conn))
    return {"volume": np.concatenate(measures) if measures else np.zeros(0),
            "aspect_ratio": np.concatenate(aspect) if aspect else np.zeros(0),
            "min_angle_deg": np.concatenate(min_angle) if min_angle else np.zeros(0),
            "kind": np.asarray(kinds, dtype=object)}


def _min_face_angle(points: np.ndarray, kind: str) -> np.ndarray:
    """O menor ângulo entre arestas que saem do mesmo vértice — o que vira elemento achatado quando cai."""
    edges = CELL_EDGES[kind]
    out = []
    for i in range(len(points)):
        best = 180.0
        for vertex in {v for edge in edges for v in edge}:
            neighbours = [b if a == vertex else a for a, b in edges if vertex in (a, b)]
            if len(neighbours) < 2:
                continue
            for m in range(len(neighbours)):
                for n in range(m + 1, len(neighbours)):
                    u = points[i, neighbours[m]] - points[i, vertex]
                    v = points[i, neighbours[n]] - points[i, vertex]
                    cosine = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-300))
                    best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))
        out.append(best)
    return np.asarray(out)


# ----------------------------------------------------------------------------------------------------- a malha
def assess(mesh: Mesh) -> dict[str, Any]:
    """Tudo o que se mede numa malha, com as contagens que o cartão publica."""
    measures = cell_measures(mesh)
    volume = measures["volume"]
    absolute = np.abs(volume)
    median = float(np.median(absolute)) if len(absolute) else 0.0
    ratio = absolute / median if median > 0 else np.zeros_like(absolute)
    negative = int((volume < -1e-300).sum())
    degenerate = int(((ratio < THRESHOLDS["min_volume_ratio"]) | ~np.isfinite(volume)).sum())
    boundary, internal, nonmanifold = _face_census(mesh)
    components = _components(mesh)
    return {
        "schema": QUALITY_SCHEMA,
        "cells": int(mesh.n_cells), "points": int(mesh.n_points), "dim": int(mesh.dim),
        "cells_by_type": dict(mesh.element_counts()),
        "volume_total": round(float(volume.sum()), 12),
        "volume_min": round(float(absolute.min()), 15) if len(absolute) else 0.0,
        "volume_median": round(median, 15),
        "volume_ratio_min": round(float(ratio.min()), 12) if len(ratio) else 0.0,
        "negative_volumes": negative, "degenerate": degenerate,
        "aspect_ratio_max": round(float(np.nanmax(measures["aspect_ratio"])), 6) if len(volume) else 0.0,
        "aspect_ratio_mean": round(float(np.nanmean(measures["aspect_ratio"])), 6) if len(volume) else 0.0,
        "min_angle_deg": round(float(np.nanmin(measures["min_angle_deg"])), 6) if len(volume) else 0.0,
        "skewness_max": round(float(np.nanmax(_skewness(measures))), 6) if len(volume) else 0.0,
        "boundary_faces": boundary, "internal_faces": internal, "nonmanifold_faces": nonmanifold,
        "components": components,
        "patches": {name: int(len(block.conn)) for name, block in mesh.boundary_blocks},
        "quality_gate": "pinneapple.lpm.quality/1",
    }


def _skewness(measures: dict[str, np.ndarray]) -> np.ndarray:
    """Distorção angular: 1 no elemento ideal, → 0 quando um ângulo colapsa para zero."""
    ideal = np.where(measures["kind"] == "triangle", 60.0, 90.0)
    return 1.0 - measures["min_angle_deg"] / ideal


def _face_census(mesh: Mesh) -> tuple[int, int, int]:
    """Faces de fronteira, internas e não-manifold — a contagem que diz se a malha é uma partição do domínio.

    Contadas por aridade: uma malha híbrida tem triângulos e quadriláteros, e comparar as duas formas numa chave só
    faria um quadrilátero nunca coincidir com o triângulo vizinho.
    """
    by_arity: dict[int, list[np.ndarray]] = {}
    for block in mesh.blocks:
        kind = block.linear
        conn = np.asarray(block.corners, dtype=np.int64)
        table = CELL_FACES.get(kind) or CELL_EDGES.get(kind)
        if table is None:
            continue
        for face in table:
            by_arity.setdefault(len(face), []).append(np.sort(conn[:, face], axis=1))
    boundary = internal = nonmanifold = 0
    for groups in by_arity.values():
        _, tally = np.unique(np.vstack(groups), axis=0, return_counts=True)
        boundary += int((tally == 1).sum())
        internal += int((tally == 2).sum())
        nonmanifold += int((tally > 2).sum())
    return boundary, internal, nonmanifold


def _components(mesh: Mesh) -> int:
    """Células ligadas por nó compartilhado: uma malha de duas peças tem dois componentes, e o solver trata cada um."""
    parent = np.arange(mesh.n_points)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for block in mesh.blocks:
        for cell in np.asarray(block.corners, dtype=np.int64):
            first = find(int(cell[0]))
            for node in cell[1:]:
                other = find(int(node))
                if other != first:
                    parent[other] = first
    return int(len({int(find(i)) for i in range(mesh.n_points)}))


def check(mesh: Mesh, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """A malha passa nos pisos declarados? Devolve as razões, não um booleano sem explicação."""
    limits = {**THRESHOLDS, **(thresholds or {})}
    metrics = assess(mesh)
    reasons: list[str] = []
    if metrics["negative_volumes"] > limits["max_negative_volumes"]:
        reasons.append(f"{metrics['negative_volumes']} elemento(s) com volume negativo: a malha está invertida ali")
    if metrics["degenerate"] > limits["max_degenerate"]:
        reasons.append(f"{metrics['degenerate']} elemento(s) degenerado(s) (volume {metrics['volume_ratio_min']:.3g} "
                       f"do mediano)")
    if metrics["nonmanifold_faces"] > limits["max_nonmanifold_faces"]:
        reasons.append(f"{metrics['nonmanifold_faces']} face(s) com mais de duas células")
    if metrics["aspect_ratio_max"] > limits["max_aspect_ratio"]:
        reasons.append(f"razão de aspecto {metrics['aspect_ratio_max']:.1f} acima de {limits['max_aspect_ratio']:.0f}")
    if metrics["min_angle_deg"] < limits["min_angle_deg"]:
        reasons.append(f"ângulo mínimo {metrics['min_angle_deg']:.2f}° abaixo de {limits['min_angle_deg']:.0f}°")
    if metrics["skewness_max"] > limits["max_skewness"]:
        reasons.append(f"distorção {metrics['skewness_max']:.3f} acima de {limits['max_skewness']:.2f}")
    report = {"ok": not reasons, "reasons": reasons, "metrics": metrics, "thresholds": limits}
    mesh.source["quality_check"] = {"ok": report["ok"], "reasons": reasons}
    return report


# ------------------------------------------------------------------------------- independência de malha e GCI
def gci(levels: Sequence[tuple[float, float]], *, safety: float = 1.25,
        order_bounds: tuple[float, float] = (0.5, 4.0)) -> dict[str, Any]:
    """O Grid Convergence Index de Roache a partir de três (ou mais) malhas, do fino para o grosso.

    ``levels`` é ``[(h1, f1), (h2, f2), (h3, f3)]`` com ``h1 < h2 < h3`` e ``f`` a quantidade de interesse — a média
    do ``Cp`` no degrau, o ``cl`` integrado, o pico de pressão de contato. O que sai:

    ``p``
        a ordem observada de convergência, estimada das **próprias soluções** (equação transcendental resolvida por
        iteração). Se ela não existe — a sequência não é monótona, ou o denominador é zero —, ``p`` é ``None`` e a
        razão está em ``note``: publicar uma ordem inventada seria pior que não publicar nenhuma;
    ``extrapolated``
        o valor para ``h → 0`` (Richardson);
    ``gci_fine``
        a faixa de incerteza da malha fina, em fração do valor: ``Fs·|(f2-f1)/f1| / (r^p - 1)`` com ``Fs = 1.25``;
    ``asymptotic``
        se a razão entre os dois GCI consecutivos vale ~1, que é a assinatura de estar na faixa assintótica. Fora dela
        o GCI ainda é uma medida útil, mas não é uma estimativa de erro com garantia.

    A conta é a de Roache (1994/1998) e está escrita por extenso para poder ser conferida contra o artigo.
    """
    if len(levels) < 3:
        raise ValueError("GCI precisa de três malhas: com duas não há ordem observada a estimar")
    ordered = sorted((float(h), float(f)) for h, f in levels)
    (h1, f1), (h2, f2), (h3, f3) = ordered[0], ordered[1], ordered[2]
    if not (h1 < h2 < h3):
        raise ValueError(f"os tamanhos de malha têm de ser distintos e crescentes; recebi {[h for h, _ in ordered]}")
    if not all(np.isfinite([h1, h2, h3, f1, f2, f3])):
        raise ValueError("h ou f não finito: o estudo não tem número")
    r21, r32 = h2 / h1, h3 / h2
    note = ""

    def apparent_order(p: float) -> float:
        eps32 = (f3 - f2) / (f2 - f1) if f2 != f1 else np.inf
        sign = 1.0 if eps32 > 0 else -1.0
        q = math.log((r21 ** p - sign) / (r32 ** p - sign)) if abs(eps32) > 0 else 0.0
        return abs(math.log(abs(eps32)) + q) / math.log(r21)

    low, high = order_bounds
    p_value: float | None = None
    if f2 == f1:
        note = "as duas malhas finas dão o mesmo valor: não há ordem observada a estimar (diferença nula)"
    elif (f3 - f2) * (f2 - f1) < 0:
        note = "a sequência não é monótona entre as três malhas: não há ordem observada a estimar"
    else:
        eps32 = (f3 - f2) / (f2 - f1)
        p_value = low
        for _ in range(200):
            step = apparent_order(p_value)
            if abs(step - p_value) < 1e-10:
                break
            p_value = 0.5 * (p_value + step)
        if not low <= p_value <= high:
            note = f"a ordem observada {p_value:.2f} saiu de [{low:g}, {high:g}]: a sequência não está na faixa " \
                   f"assintótica"
            p_value = None
        del eps32
    if p_value is None:
        return {"p": None, "extrapolated": None, "gci_fine": None, "gci_coarse": None, "asymptotic": None,
                "ratio": (r21, r32), "values": (f1, f2, f3), "h": (h1, h2, h3), "safety": safety, "note": note}

    extrapolated = (r21 ** p_value * f1 - f2) / (r21 ** p_value - 1.0)
    gci_fine = safety * abs((f2 - f1) / f1) / (r21 ** p_value - 1.0) if f1 != 0 else None
    gci_coarse = safety * abs((f3 - f2) / f2) / (r32 ** p_value - 1.0) if f2 != 0 else None
    asymptotic = None
    if gci_fine is not None and gci_coarse not in (None, 0.0):
        asymptotic = float(r21 ** p_value * gci_fine / gci_coarse)
    return {"p": round(p_value, 6), "extrapolated": float(extrapolated),
            "gci_fine": None if gci_fine is None else float(gci_fine),
            "gci_coarse": None if gci_coarse is None else float(gci_coarse),
            "asymptotic": asymptotic, "ratio": (r21, r32), "values": (f1, f2, f3), "h": (h1, h2, h3),
            "safety": safety, "note": note}


def mesh_independence(levels: Sequence[tuple[float, float]], *, tolerance: float = 0.02,
                      safety: float = 1.25) -> dict[str, Any]:
    """O veredito que o cartão publica: o campo desta malha está dentro de ``tolerance`` do contínuo?

    Duas medidas, e as duas vão no relatório: o GCI da malha fina e a variação entre as duas malhas finas. Um caso
    pode passar na segunda (as duas finas concordam) e falhar na primeira (as duas erram junto) quando a ordem
    observada é baixa — e é por isso que a decisão é a **conjunção**, com o número de cada uma ao lado.
    """
    report = gci(levels, safety=safety)
    ordered = sorted(levels)
    change = abs(ordered[1][1] - ordered[0][1]) / max(abs(ordered[0][1]), 1e-300)
    gci_value = report.get("gci_fine")
    reasons = []
    if gci_value is None:
        reasons.append(f"não há GCI: {report['note'] or 'a sequência não permite estimar a ordem'}")
    elif gci_value > tolerance:
        reasons.append(f"GCI da malha fina {gci_value:.3%} acima da tolerância {tolerance:.1%}")
    if change > tolerance:
        reasons.append(f"as duas malhas finas diferem {change:.3%} (tolerância {tolerance:.1%})")
    return {**report, "change_finest": float(change), "tolerance": float(tolerance),
            "independent": not reasons, "reasons": reasons}
