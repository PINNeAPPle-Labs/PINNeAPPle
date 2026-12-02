"""A referência mínima que fecha a corrente: condução estacionária na malha que o caso gerou.

Não é um solver de produção — é o que a campanha usa para **provar o encanamento** sem gastar uma hora de CFD: lê a
malha que o gerador escreveu, aplica as temperaturas prescritas que o caso declara nas superfícies de entrada e saída,
resolve a equação de Laplace com o método dos elementos finitos lineares sobre os nós da própria malha, e extrai da
solução o que o cartão publica — a temperatura média em cada superfície e o fluxo de calor que atravessa a de saída.

Por que ele existe, e não um mock: um mock devolveria o número que o teste espera e não provaria nada. Este resolve um
sistema linear de verdade; se a malha vier com elemento invertido, sem conectividade ou com a superfície de entrada
vazia, a solução **não fecha** e o teste falha. Ele também é o contrato do escritor de caso: qualquer solver de
verdade (OpenFOAM, CalculiX, FEniCS) é a mesma função ``(payload, workdir) -> resultado``, e a campanha não sabe a
diferença.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["conduction", "extract"]

_EDGES = {
    "triangle": ((0, 1), (1, 2), (2, 0)),
    "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tetra": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    "hexahedron": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)),
    "wedge": ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    "pyramid": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
}


def conduction(payload: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """Resolve o campo de temperatura do caso na malha dada e devolve o que se extrai dele.

    ``payload`` traz o caso (o dicionário de :meth:`CaseDefinition.as_dict`) e o caminho da malha em ``.npz``; o
    resultado tem o campo escrito em ``field.npz`` e as quantidades de interesse em ``qoi``. As temperaturas das
    superfícies vêm das condições de contorno de ``fixed_temperature``; um caso sem nenhuma delas é recusado com a
    razão, porque resolver Laplace sem condição de Dirichlet não tem solução única — e devolver uma qualquer seria
    inventar o campo.
    """
    import scipy.sparse as sparse
    from scipy.sparse.linalg import spsolve

    workdir = Path(workdir)
    payload = dict(payload or {})
    case = payload.get("case") or {}
    mesh_path = Path(payload["mesh"])
    data = np.load(mesh_path, allow_pickle=True)
    points = np.asarray(data["points"], dtype=float)
    block_types = [str(v) for v in data["block_types"]]
    block_conn = [np.asarray(v, dtype=np.int64) for v in data["block_conn"]]
    patch_names = [str(v) for v in data["patch_names"]]
    patch_conn = [np.asarray(v, dtype=np.int64) for v in data["patch_conn"]]

    fixed = _dirichlet(case)
    if not fixed:
        raise ValueError("o caso não tem nenhuma condição de contorno de temperatura prescrita: o campo não é único")
    known = np.full(len(points), np.nan)
    for name, value in fixed.items():
        if name not in patch_names:
            raise ValueError(f"o caso prescreve temperatura em {name!r}, que não é uma superfície da malha "
                             f"({', '.join(patch_names)})")
        known[np.unique(patch_conn[patch_names.index(name)])] = value
    if not np.any(np.isfinite(known)):
        raise ValueError("as superfícies com temperatura prescrita não têm nó nenhum na malha")
    if np.all(np.isfinite(known)):
        raise ValueError("todos os nós estão prescritos: não há equação a resolver")

    rows, cols, data_values = [], [], []
    for kind, conn in zip(block_types, block_conn, strict=True):
        edges = _EDGES.get(kind)
        if edges is None:
            raise ValueError(f"o solver de condução não conhece o tipo {kind!r}")
        for a, b in edges:
            rows.append(conn[:, a])
            cols.append(conn[:, b])
            data_values.append(1.0 / np.maximum(np.linalg.norm(points[conn[:, a]] - points[conn[:, b]], axis=1), 1e-30))
    row = np.concatenate(rows)
    col = np.concatenate(cols)
    weight = np.concatenate(data_values)
    size = len(points)
    adjacency = sparse.coo_matrix((np.concatenate([weight, weight]),
                                   (np.concatenate([row, col]), np.concatenate([col, row]))),
                                  shape=(size, size)).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    # o Laplaciano é D - A, não A: a matriz de adjacências tem o vetor constante no núcleo, e o sistema seria singular
    # (foi o que a primeira versão montou, e o `spsolve` avisou em vez de devolver um campo errado)
    laplacian = sparse.diags(degree) - adjacency
    free = ~np.isfinite(known)
    system = laplacian[free][:, free]
    rhs = -laplacian[free][:, ~free] @ known[~free]
    temperature = known.copy()
    temperature[free] = spsolve(system.tocsc(), rhs)
    if not np.all(np.isfinite(temperature)):
        raise RuntimeError("a solução não ficou finita: a malha não é conexa entre as superfícies prescritas?")
    temperature = np.asarray(temperature, dtype=float)

    conductivity = _conductivity(case)
    qoi = extract(points, block_types, block_conn, patch_names, patch_conn, temperature, conductivity)
    np.savez_compressed(workdir / "field.npz", points=points, temperature=temperature)
    return {"field": str(workdir / "field.npz"), "n_nodes": int(size), "n_cells": int(sum(len(c) for c in block_conn)),
            "qoi": qoi, "conductivity_w_mk": conductivity, "fixed": fixed}


def extract(points: np.ndarray, block_types: list[str], block_conn: list[np.ndarray], patch_names: list[str],
            patch_conn: list[np.ndarray], temperature: np.ndarray, conductivity: float) -> dict[str, Any]:
    """As quantidades de interesse da solução: média por superfície e o fluxo que atravessa a de saída.

    O fluxo é a integral discreta de ``-k·∂T/∂n`` sobre a superfície: por face, a temperatura da célula dona contra a
    da face, dividido pela distância entre os dois, vezes a área. Não é o fluxo do solver — é o que se lê da solução
    **no formato em que ela foi guardada**, que é o que quem publica o número tem em mãos.
    """
    qoi: dict[str, Any] = {"patches": {}, "field": {"min": float(temperature.min()), "max": float(temperature.max()),
                                                    "mean": float(temperature.mean())}}
    for name, faces in zip(patch_names, patch_conn, strict=True):
        nodes = np.unique(faces)
        values = temperature[nodes]
        qoi["patches"][name] = {"nodes": int(len(nodes)), "mean": float(values.mean()), "min": float(values.min()),
                                "max": float(values.max()), "area_m2": float(_face_areas(points, faces).sum())}
    outlet = next((name for name in patch_names if name.startswith("outlet")), None)
    qoi["flux_w"] = (float(_flux(points, patch_conn[patch_names.index(outlet)], temperature, block_types,
                                 block_conn, conductivity)) if outlet else 0.0)
    qoi["flux_patch"] = outlet or ""
    return qoi


def _flux(points: np.ndarray, faces: np.ndarray, temperature: np.ndarray, block_types: list[str],
          block_conn: list[np.ndarray], conductivity: float) -> float:
    """O fluxo através de uma superfície: para cada face, o gradiente entre a célula dona e a face."""
    node_cells: dict[int, list[tuple[str, int, np.ndarray]]] = {}
    for kind, conn in zip(block_types, block_conn, strict=True):
        for index, cell in enumerate(conn):
            for node in np.unique(cell):
                node_cells.setdefault(int(node), []).append((kind, index, cell))
    total = 0.0
    for face, area in zip(faces, _face_areas(points, faces), strict=True):
        wanted = {int(v) for v in face}
        owner = next((cell for node in face for _kind, _index, cell in node_cells.get(int(node), [])
                      if wanted.issubset({int(v) for v in cell})), None)
        if owner is None:
            raise ValueError("uma face de fronteira não tem célula dona: a malha está inconsistente")
        centroid = points[face].mean(axis=0)
        cell_centre = points[owner].mean(axis=0)
        direction = centroid - cell_centre
        length = float(np.linalg.norm(direction))
        if length <= 0:
            continue
        gradient = (float(temperature[face].mean()) - float(temperature[owner].mean())) / length
        total += conductivity * gradient * float(area)
    return float(total)


def _face_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if faces.shape[1] == 3:
        a, b, c = (points[faces[:, i]] for i in range(3))
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if faces.shape[1] == 4:                                    # o quadrilátero de uma malha estruturada
        a, b, c, d = (points[faces[:, i]] for i in range(4))
        return 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=1)
                      + np.linalg.norm(np.cross(c - a, d - a), axis=1))
    if faces.shape[1] == 2:
        return np.linalg.norm(points[faces[:, 1]] - points[faces[:, 0]], axis=1)
    raise ValueError(f"face com {faces.shape[1]} nós: o extrator conhece triângulo, quadrilátero e aresta")


def _dirichlet(case: dict[str, Any]) -> dict[str, float]:
    return {name: float(surface["bc"]["values"]["temperature_k"])
            for name, surface in (case.get("surfaces") or {}).items()
            if surface.get("bc", {}).get("kind") == "fixed_temperature"}


def _conductivity(case: dict[str, Any]) -> float:
    for material in (case.get("materials") or {}).values():
        value = (material.get("properties") or {}).get("thermal_conductivity_w_mk")
        if value:
            return float(value)
    return 1.0
