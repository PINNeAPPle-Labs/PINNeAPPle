"""Geometria: geração paramétrica 2-D e 3-D, importação de CAD, e o caso montado a partir de uma ou de outra.

Duas portas, e a diferença entre elas é **quem sabe os nomes**:

* a **paramétrica** sabe. Uma caixa é seis faces chamadas ``x_min``…; um cilindro é a ``wall`` e as duas tampas; um
  perfil extrudado é o ``side`` e as duas tampas. O nome sai da construção, não de uma heurística, e o caso que nasce
  dela é exato;
* o **CAD** não sabe. Um STL é uma sopa de triângulos; um STEP tem faces, mas os nomes, quando existem, são os do
  sistema que exportou. Aqui a geometria é lida e as superfícies são **inferidas** por
  :func:`~pinneapple_neural.lpm_case.case.identify` — blocos contínuos separados por quina, classificados pela normal
  e pela posição —, e o resultado vem com a razão de cada classificação para ser corrigido por quem conhece a peça.

A importação usa o que já existe no repositório em vez de um leitor novo: ``meshio`` para STL, OBJ, PLY, MSH e VTU, e o
kernel OpenCASCADE que vem com o ``gmsh`` para STEP/IGES — o mesmo caminho de
:mod:`pinneapple_design.geometry.mesh.generate`. A geração paramétrica é a única coisa escrita aqui, porque o que ela
tem de diferente é justamente o que importa: cada face nasce nomeada.

O caso montado a partir de uma geometria (:func:`auto_case`) aplica as condições de contorno padrão do tipo de cada
superfície — parede sem escorregamento, velocidade na entrada, pressão na saída, plano de simetria — e devolve o caso
**com a classificação declarada**, para que o engenheiro mude o que precisa em vez de preencher tudo.
"""
from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .case import (
    BoundaryCondition,
    CaseDefinition,
    Component,
    EdgeMesh,
    GeometryRejected,
    Material,
    MeshSpec,
    Surface,
    SurfaceMesh,
    identify,
)

__all__ = [
    "DEFAULT_MATERIALS",
    "FAMILIES",
    "airfoil_surface",
    "auto_case",
    "box_surface",
    "case_from_geometry",
    "cylinder_surface",
    "disk_surface",
    "extrude_surface",
    "import_cad",
    "parametric",
    "plate_with_hole_surface",
    "polygon_surface",
    "rectangle_surface",
    "revolve_surface",
    "save_cad",
    "sphere_surface",
]

#: materiais comuns, em SI. Não são biblioteca de engenharia — são o que evita digitar a densidade da água errada (998
#: contra 1000, e a diferença importa quando o número é comparado com um medido)
DEFAULT_MATERIALS: dict[str, Material] = {
    "water": Material("water", {"density_kg_m3": 998.0, "dynamic_viscosity_pa_s": 1.002e-3,
                                "thermal_conductivity_w_mk": 0.598, "specific_heat_j_kgk": 4182.0},
                      "água a 20 °C"),
    "air": Material("air", {"density_kg_m3": 1.204, "dynamic_viscosity_pa_s": 1.825e-5,
                            "thermal_conductivity_w_mk": 0.0257, "specific_heat_j_kgk": 1005.0},
                    "ar seco a 20 °C, 1 atm"),
    "steel": Material("steel", {"density_kg_m3": 7850.0, "youngs_modulus_pa": 210e9, "poisson_ratio": 0.30,
                                "thermal_conductivity_w_mk": 45.0, "specific_heat_j_kgk": 470.0,
                                "thermal_expansion_1_k": 1.2e-5, "yield_stress_pa": 250e6},
                      "aço carbono"),
    "aluminium": Material("aluminium", {"density_kg_m3": 2700.0, "youngs_modulus_pa": 70e9, "poisson_ratio": 0.33,
                                        "thermal_conductivity_w_mk": 237.0, "specific_heat_j_kgk": 900.0,
                                        "thermal_expansion_1_k": 2.3e-5, "yield_stress_pa": 170e6},
                          "alumínio 6061"),
    "copper": Material("copper", {"density_kg_m3": 8960.0, "youngs_modulus_pa": 110e9, "poisson_ratio": 0.34,
                                  "thermal_conductivity_w_mk": 401.0, "specific_heat_j_kgk": 385.0,
                                  "thermal_expansion_1_k": 1.7e-5, "yield_stress_pa": 70e6},
                       "cobre eletrolítico"),
}

FAMILIES = ("box", "rectangle", "disk", "cylinder", "sphere", "airfoil", "polygon", "extrude", "revolve",
            "plate_with_hole")


# ------------------------------------------------------------------------------------------------- utilidades
def _pad(points: np.ndarray) -> np.ndarray:
    """Leva um polígono (N, 2) para (N, 3): o caso guarda sempre três coordenadas, com z = 0 no plano."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[:, None]
    if points.shape[1] == 2:
        return np.concatenate([points, np.zeros((len(points), 1))], axis=1)
    return points


def _weld(vertices: np.ndarray, connectivity: np.ndarray, *, decimals: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Cola vértices coincidentes e reindexa: a caixa é escrita face por face e tem de sair fechada."""
    vertices = np.asarray(vertices, dtype=float)
    connectivity = np.asarray(connectivity, dtype=np.int64)
    _, first, inverse = np.unique(np.round(vertices, decimals), axis=0, return_index=True, return_inverse=True)
    welded = inverse.ravel()[connectivity]
    alive = (welded != np.roll(welded, -1, axis=1)).all(axis=1)       # o triângulo que colapsou deixa de existir
    return vertices[first], welded[alive]


def _grid_triangles(rows: int, cols: int) -> np.ndarray:
    index = (np.arange(rows)[:, None] * cols + np.arange(cols)[None, :]).astype(np.int64)
    a = index[:-1, :-1].ravel()
    b = index[1:, :-1].ravel()
    c = index[1:, 1:].ravel()
    d = index[:-1, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)], axis=0)


def _orient_outward(vertices: np.ndarray, triangles: np.ndarray, *, axis: int, sign: float) -> np.ndarray:
    """Vira os triângulos de uma face plana para que a normal dela aponte para fora."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a).sum(axis=0)
    if normal[axis] * sign < 0:
        triangles = triangles[:, ::-1]
    return triangles


def _orient_radial(vertices: np.ndarray, triangles: np.ndarray, *, axis: int = 2) -> np.ndarray:
    """Vira cada triângulo de uma parede de revolução para que a normal dele aponte para fora do eixo.

    A grade de uma parede cilíndrica sai com a orientação que a ordem dos índices der — para dentro, na metade dos
    casos. Testar triângulo a triângulo contra a direção radial é o que dispensa saber qual metade: a normal de uma
    parede tem de ter componente radial **positiva** no centro do triângulo, e quem não tem é virado.
    """
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    centroid = np.stack([a, b, c], axis=1).mean(axis=1)
    radial = centroid.copy()
    radial[:, axis] = 0.0
    flip = np.einsum("ij,ij->i", normal, radial) < 0.0
    triangles = np.asarray(triangles, dtype=np.int64).copy()
    triangles[flip] = triangles[flip][:, ::-1]
    return triangles


def _outward(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """A última conferência de um corpo fechado: volume negativo é a malha inteira virada para dentro."""
    a, b, c = (np.asarray(vertices, dtype=float)[np.asarray(triangles, dtype=np.int64)[:, i]] for i in range(3))
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0.0:
        return np.asarray(triangles, dtype=np.int64)[:, ::-1]
    return np.asarray(triangles, dtype=np.int64)


# --------------------------------------------------------------------------------------------- 3-D paramétrica
def box_surface(lo: Sequence[float] = (0.0, 0.0, 0.0), hi: Sequence[float] = (1.0, 1.0, 1.0), *,
                n: int = 2) -> SurfaceMesh:
    """As seis faces de uma caixa, cada uma com o seu nome (``x_min``, ``x_max``, ``y_min``, …) e fechada.

    ``n`` é o número de pontos por aresta de face: 2 é o mínimo (dois triângulos por face) e é o que se quer quando a
    malha vem depois — refinar a superfície aqui não refina a malha, só gasta memória.
    """
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if lo.shape != (3,) or hi.shape != (3,) or np.any(hi <= lo):
        raise ValueError(f"box needs lo < hi in three dimensions, got {lo.tolist()} -> {hi.tolist()}")
    if n < 2:
        raise ValueError("a box needs at least two samples per edge")
    steps = np.linspace(0.0, 1.0, int(n))
    u, v = np.meshgrid(steps, steps, indexing="ij")
    vertices, triangles, names, offset = [], [], [], 0
    for axis in range(3):
        for sign, suffix in ((-1.0, "min"), (1.0, "max")):
            across = [i for i in range(3) if i != axis]
            points = np.zeros((n * n, 3))
            points[:, axis] = hi[axis] if sign > 0 else lo[axis]
            points[:, across[0]] = lo[across[0]] + u.ravel() * (hi[across[0]] - lo[across[0]])
            points[:, across[1]] = lo[across[1]] + v.ravel() * (hi[across[1]] - lo[across[1]])
            face = _grid_triangles(n, n)
            face = _orient_outward(points, face, axis=axis, sign=sign)
            vertices.append(points)
            triangles.append(face + offset)
            names.append(f"{'xyz'[axis]}_{suffix}")
            offset += n * n
    welded_vertices, welded_triangles = _weld(np.vstack(vertices), np.vstack(triangles))
    # a solda reordena os vértices mas não as faces; o nome de cada face continua válido porque as faces não mudam
    per_face = 2 * (n - 1) ** 2
    return SurfaceMesh(welded_vertices, welded_triangles,
                       tuple(name for name in names for _ in range(per_face)),
                       source=f"parametric:box[{lo.tolist()},{hi.tolist()}]")


def cylinder_surface(radius: float = 0.5, height: float = 1.0, *, segments: int = 48, stacks: int = 4,
                     axis: int = 2, origin: Sequence[float] = (0.0, 0.0, 0.0)) -> SurfaceMesh:
    """Um cilindro fechado: a lateral (``wall``) e as duas tampas (``z_min``, ``z_max``)."""
    if radius <= 0 or height <= 0:
        raise ValueError("a cylinder needs a positive radius and height")
    if segments < 8 or stacks < 1:
        raise ValueError("a cylinder needs at least 8 segments and one stack")
    theta = 2.0 * np.pi * np.arange(segments) / segments
    z = np.linspace(0.0, height, stacks + 1)
    cos, sin = np.cos(theta), np.sin(theta)
    lateral = np.array([[r * cos[j], r * sin[j], zz] for zz in z for j in range(segments) for r in [radius]])
    wall = _grid_triangles(stacks + 1, segments)
    # fecha a lateral: a última coluna liga-se à primeira
    wall = np.concatenate([wall, np.stack([np.arange(stacks) * segments + segments - 1,
                                           (np.arange(stacks) + 1) * segments + segments - 1,
                                           (np.arange(stacks) + 1) * segments,
                                           ], axis=1),
                           np.stack([np.arange(stacks) * segments + segments - 1,
                                     (np.arange(stacks) + 1) * segments,
                                     np.arange(stacks) * segments,
                                     ], axis=1)], axis=0)
    wall = _orient_radial(lateral, wall, axis=2)
    vertices = [lateral]
    triangles = [wall]
    names = ["wall"]
    for level, suffix in ((0.0, "min"), (height, "max")):
        centre = np.array([[0.0, 0.0, level]] + [[radius * cos[j], radius * sin[j], level] for j in range(segments)])
        ring = np.arange(1, segments + 1)
        fan = np.stack([np.zeros(segments, dtype=np.int64), np.roll(ring, -1), ring], axis=1)
        fan = _orient_outward(centre, fan, axis=2, sign=-1.0 if level == 0.0 else 1.0)
        vertices.append(centre)
        triangles.append(fan + sum(len(v) for v in vertices[:-1]))
        names.append(f"z_{suffix}")
    welded_vertices, welded_triangles = _weld(np.vstack(vertices), np.vstack(triangles))
    counts = [len(t) for t in triangles]
    face_names = tuple(name for name, count in zip(names, counts, strict=True) for _ in range(count))
    welded_triangles = _outward(welded_vertices, welded_triangles)
    if axis != 2:
        rotated = np.roll(welded_vertices, axis - 2, axis=1)
        welded_vertices = rotated
    return SurfaceMesh(welded_vertices + np.asarray(origin, dtype=float), welded_triangles, face_names,
                       source=f"parametric:cylinder[r={radius},h={height}]")


def sphere_surface(radius: float = 0.5, *, segments: int = 32, rings: int = 16,
                   centre: Sequence[float] = (0.0, 0.0, 0.0)) -> SurfaceMesh:
    """Uma esfera — uma superfície só, porque não há quina nela — fechada nos polos.

    Os polos não são um anel de pontos coincidentes: são **um** vértice cada, e o que fecha a casca é o leque de
    triângulos em volta dele. Montar o polo como uma linha inteira de pontos iguais e soldá-la depois deixa a casca
    aberta — a solda descarta os triângulos que colapsam, e o que sobra é uma esfera sem as duas calotas.
    """
    if radius <= 0 or segments < 8 or rings < 4:
        raise ValueError("a sphere needs a positive radius, at least 8 segments and 4 rings")
    theta = 2.0 * np.pi * np.arange(segments) / segments
    phi = np.linspace(0.0, np.pi, rings + 1)[1:-1]                     # os polos ficam de fora: são vértices únicos
    north = np.array([[0.0, 0.0, radius]])
    south = np.array([[0.0, 0.0, -radius]])
    rings_points = np.array([[radius * np.sin(p) * np.cos(t), radius * np.sin(p) * np.sin(t), radius * np.cos(p)]
                             for p in phi for t in theta])
    vertices = np.vstack([north, rings_points, south])
    north_index, south_index = 0, len(vertices) - 1

    def ring(index: int, j: int) -> int:                               # índice do ponto j do anel `index`
        return 1 + index * segments + j % segments

    triangles = []
    for j in range(segments):                                          # calota norte
        triangles.append([north_index, ring(0, j + 1), ring(0, j)])
    for i in range(len(phi) - 1):                                      # faixas entre anéis
        for j in range(segments):
            a, b = ring(i, j), ring(i, j + 1)
            c, d = ring(i + 1, j), ring(i + 1, j + 1)
            triangles.append([a, c, d])
            triangles.append([a, d, b])
    for j in range(segments):                                          # calota sul
        triangles.append([south_index, ring(len(phi) - 1, j), ring(len(phi) - 1, j + 1)])
    faces = np.asarray(triangles, dtype=np.int64)
    faces = _outward(vertices, faces)
    return SurfaceMesh(vertices + np.asarray(centre, dtype=float), faces, ("wall",) * len(faces),
                       source="parametric:sphere")


def extrude_surface(profile: np.ndarray, length: float, *, axis: int = 2,
                    origin: Sequence[float] = (0.0, 0.0, 0.0)) -> SurfaceMesh:
    """Um perfil plano (N, 2) extrudado: a ``side`` e as duas tampas. É o corpo prismático de um caso 2.5-D."""
    profile = np.asarray(profile, dtype=float)
    if profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 3:
        raise ValueError("an extrusion needs a profile of at least three (x, y) points")
    if length <= 0:
        raise ValueError("an extrusion needs a positive length")
    n = len(profile)
    lower = _pad(profile)
    upper = lower.copy()
    upper[:, 2] = length
    side = []
    for i in range(n):
        j = (i + 1) % n
        side.append([i, j, n + j])
        side.append([i, n + j, n + i])
    side = np.asarray(side, dtype=np.int64)
    # a orientação da lateral segue a do perfil: um perfil anti-horário dá normal para fora
    area = 0.5 * np.sum(profile[:, 0] * np.roll(profile[:, 1], -1) - np.roll(profile[:, 0], -1) * profile[:, 1])
    if area < 0:
        side = side[:, ::-1]
    centre_low = np.array([[profile[:, 0].mean(), profile[:, 1].mean(), 0.0]])
    centre_high = np.array([[profile[:, 0].mean(), profile[:, 1].mean(), length]])
    ring = np.arange(n)
    upper_ring = ring + n
    cap_low = np.stack([np.full(n, 2 * n), np.roll(ring, -1), ring], axis=1)                  # normal para -z
    cap_high = np.stack([np.full(n, 2 * n + 1), upper_ring, np.roll(upper_ring, -1)], axis=1)  # normal para +z
    vertices = np.vstack([lower, upper, centre_low, centre_high])
    triangles = np.vstack([side, cap_low, cap_high])
    vertices, triangles = _weld(vertices, triangles)
    counts = (len(side), n, n)
    face_names = tuple(name for name, count in zip(("side", "z_min", "z_max"), counts, strict=True) for _ in range(count))
    if axis != 2:
        vertices = np.roll(vertices, axis - 2, axis=1)
    return SurfaceMesh(vertices + np.asarray(origin, dtype=float), triangles, face_names,
                       source=f"parametric:extrude[n={n},length={length}]")


def revolve_surface(profile: np.ndarray, *, segments: int = 48, axis: int = 2,
                    origin: Sequence[float] = (0.0, 0.0, 0.0)) -> SurfaceMesh:
    """Um perfil (r, z) girado em torno do eixo: a superfície de revolução é uma ``wall`` só, com tampas se r > 0."""
    profile = np.asarray(profile, dtype=float)
    if profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2:
        raise ValueError("a revolution needs a profile of at least two (r, z) points")
    if profile[:, 0].min() < 0:
        raise ValueError("a revolved profile cannot have a negative radius")
    if segments < 8:
        raise ValueError("a revolution needs at least 8 segments")
    theta = 2.0 * np.pi * np.arange(segments) / segments
    rings = [np.array([[r * np.cos(t), r * np.sin(t), z] for t in theta]) for r, z in profile]
    vertices = np.vstack(rings)
    triangles = []
    for j in range(len(rings) - 1):
        for i in range(segments):
            k = (i + 1) % segments
            a, b = j * segments + i, j * segments + k
            c, d = (j + 1) * segments + i, (j + 1) * segments + k
            triangles.append([a, c, d])
            triangles.append([a, d, b])
    wall = _orient_radial(vertices, np.asarray(triangles, dtype=np.int64), axis=2)
    # tampas: só onde o raio não é nulo (raio zero é o polo, e ali o anel inteiro é um vértice)
    caps, cap_faces = [], []
    for j, sign in ((0, -1.0), (len(rings) - 1, 1.0)):
        if float(profile[j, 0]) <= 1e-12:
            continue
        centre_index = len(vertices) + len(caps)
        caps.append(np.array([[0.0, 0.0, float(profile[j, 1])]]))
        base = j * segments
        fan = [[centre_index, base + (i + 1) % segments, base + i] if sign < 0
               else [centre_index, base + i, base + (i + 1) % segments] for i in range(segments)]
        cap_faces.append(np.asarray(fan, dtype=np.int64))
    all_vertices = np.vstack([vertices, *caps]) if caps else vertices
    faces = np.vstack([wall, *cap_faces]) if cap_faces else wall
    unique, first, inverse = np.unique(np.round(all_vertices, 12), axis=0, return_index=True, return_inverse=True)
    faces = inverse.ravel()[faces]
    faces = faces[(faces != np.roll(faces, -1, axis=1)).all(axis=1)]
    faces = _outward(unique, faces)
    if axis != 2:
        unique = np.roll(unique, axis - 2, axis=1)
    return SurfaceMesh(unique + np.asarray(origin, dtype=float), faces, ("wall",) * len(faces),
                       source="parametric:revolve")


def plate_with_hole_surface(width: float = 2.0, height: float = 1.0, hole_radius: float = 0.2, *,
                            segments: int = 64) -> EdgeMesh:
    """Uma placa 2-D com um furo: o contorno externo e o furo são **dois** componentes, e é isso que o caso guarda."""
    if width <= 0 or height <= 0 or hole_radius <= 0:
        raise ValueError("a plate needs positive width, height and hole radius")
    if hole_radius >= 0.5 * min(width, height):
        raise ValueError("the hole does not fit in the plate")
    cx, cy = 0.5 * width, 0.5 * height
    outer = np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]])
    theta = 2.0 * np.pi * np.arange(segments) / segments
    hole = np.stack([cx + hole_radius * np.cos(theta), cy + hole_radius * np.sin(theta)], axis=1)[::-1]  # horário
    vertices = _pad(np.vstack([outer, hole]))
    segments_index = [[i, (i + 1) % 4] for i in range(4)]
    offset = 4
    segments_index += [[offset + i, offset + (i + 1) % segments] for i in range(segments)]
    names = ("outer",) * 4 + ("hole",) * segments
    return EdgeMesh(vertices, np.asarray(segments_index, dtype=np.int64), names, source="parametric:plate_with_hole")


# --------------------------------------------------------------------------------------------- 2-D paramétrica
def rectangle_surface(lo: Sequence[float] = (0.0, 0.0), hi: Sequence[float] = (1.0, 1.0)) -> EdgeMesh:
    """O contorno de um retângulo, quatro lados nomeados (``x_min``, ``x_max``, ``y_min``, ``y_max``)."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if lo.shape != (2,) or hi.shape != (2,) or np.any(hi <= lo):
        raise ValueError(f"a rectangle needs lo < hi in two dimensions, got {lo.tolist()} -> {hi.tolist()}")
    points = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    names = ("y_min", "x_max", "y_max", "x_min")
    return EdgeMesh(_pad(points), segments, names, source=f"parametric:rectangle[{lo.tolist()},{hi.tolist()}]")


def disk_surface(radius: float = 0.5, *, segments: int = 64, centre: Sequence[float] = (0.0, 0.0)) -> EdgeMesh:
    """O contorno de um disco: um laço anti-horário, com a normal apontando para fora."""
    if radius <= 0 or segments < 8:
        raise ValueError("a disk needs a positive radius and at least 8 segments")
    theta = 2.0 * np.pi * np.arange(segments) / segments
    points = np.stack([centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta)], axis=1)
    edges = np.array([[i, (i + 1) % segments] for i in range(segments)], dtype=np.int64)
    return EdgeMesh(_pad(points), edges, ("wall",) * segments, source=f"parametric:disk[r={radius}]")


def polygon_surface(points: np.ndarray, *, name: str = "wall") -> EdgeMesh:
    """O contorno de um polígono fechado. A ordem dos pontos é a orientação: anti-horária deixa o sólido à esquerda."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("a polygon needs at least three (x, y) points")
    n = len(points)
    edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
    return EdgeMesh(_pad(points), edges, (name,) * n, source=f"parametric:polygon[n={n}]")


def airfoil_surface(chord: float = 1.0, thickness_pct: float = 12.0, camber_pct: float = 2.0,
                    camber_pos: float = 0.4, *, points: int = 81) -> EdgeMesh:
    """Um perfil NACA de quatro dígitos como contorno 2-D, com as superfícies ``upper`` e ``lower`` nomeadas.

    O bordo de ataque não é um ponto duplicado: a espessura vai a zero em ``x = 0`` e em ``x = 1``, e a solda do
    primeiro e do último ponto é o que faz o laço fechar. O perfil é de espessura fechada (o coeficiente ``-0.1036``
    do último termo, em vez do ``-0.1015`` clássico), porque um bordo de fuga aberto é uma superfície aberta num caso
    que devia ser fechado.
    """
    if chord <= 0 or not 0 < thickness_pct < 40:
        raise ValueError("an airfoil needs a positive chord and a thickness in (0, 40) percent")
    if not 0 <= camber_pct < 10 or not 0 < camber_pos < 1:
        raise ValueError("an airfoil needs a camber in [0, 10) percent and a position in (0, 1)")
    beta = np.linspace(0.0, np.pi, int(points))
    x = 0.5 * (1.0 - np.cos(beta))                                    # espaçamento em cosseno: aglomera nas bordas
    t = thickness_pct / 100.0
    m = camber_pct / 100.0
    p = camber_pos
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
    dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    angle = np.arctan(dyc)
    upper = np.stack([(x - yt * np.sin(angle)) * chord, (yc + yt * np.cos(angle)) * chord], axis=1)
    lower = np.stack([(x + yt * np.sin(angle)) * chord, (yc - yt * np.cos(angle)) * chord], axis=1)
    # laço fechado: bordo de fuga -> superfície superior -> bordo de ataque -> superfície inferior -> bordo de fuga
    loop = np.vstack([upper, lower[::-1][1:-1]])
    if 0.5 * np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]) < 0:
        loop = loop[::-1]
    n = len(loop)
    edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
    names = tuple("upper" if np.asarray(loop[i])[1] >= np.asarray(loop[(i + 1) % n])[1] else "lower"
                  for i in range(n))
    return EdgeMesh(_pad(loop), edges, names, source=f"parametric:airfoil[NACA{t:g}{m:g}{p:g}]")


# ------------------------------------------------------------------------------------------ importação de CAD
_MESH_SUFFIXES = (".stl", ".obj", ".ply", ".msh", ".vtk", ".vtu")
_CAD_SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep")


def import_cad(path: str | Path, *, scale: float = 1.0, feature_deg: float = 35.0) -> SurfaceMesh:
    """Lê um corpo de um arquivo e devolve a superfície com as superfícies **inferidas** e nomeadas.

    ``scale`` converte a unidade do arquivo para metros (``1e-3`` para milímetros) — um STL não carrega unidade, e um
    corpo em milímetros lido como metros passa o portão de forma e falha o de escala depois; aqui ele é convertido de
    uma vez. ``feature_deg`` é o ângulo acima do qual a aresta é quina e separa duas superfícies.

    Um arquivo com malha de volume (``.msh``, ``.vtu`` com tetraedros) contribui com a **fronteira**: o que a
    importação quer é o corpo, e as células internas são da malha, que é gerada depois e de novo a partir do caso.
    """
    path = Path(path)
    if not path.is_file():
        raise GeometryRejected(f"o arquivo de geometria não existe: {path}")
    if scale <= 0:
        raise GeometryRejected(f"scale = {scale!r}: o fator para metros tem de ser positivo")
    suffix = path.suffix.lower()
    if suffix in _CAD_SUFFIXES:
        vertices, triangles, names, _parts = _read_occ(path, scale)
    elif suffix in _MESH_SUFFIXES:
        vertices, triangles = _read_meshio(path)
        vertices = vertices * float(scale)
        names = ("surface",) * len(triangles)
    else:
        raise GeometryRejected(f"formato {suffix!r} não é lido; use {', '.join(_MESH_SUFFIXES + _CAD_SUFFIXES)}")
    mesh = SurfaceMesh(vertices, triangles, tuple(names), source=f"cad:{path.name}")
    if feature_deg != 35.0:
        patches = mesh.patch_components(feature_deg)
        label = np.empty(len(mesh.triangles), dtype=object)
        for index, block in enumerate(patches):
            label[block] = f"surface_{index + 1}"
        mesh = SurfaceMesh(mesh.vertices, mesh.triangles, tuple(str(v) for v in label), source=mesh.source)
    return mesh


@dataclass
class Solids:
    """As peças de um arquivo CAD: a geometria e **de quem é cada face**.

    Num STEP de montagem os sólidos são as unidades de material — duas peças do mesmo arquivo podem ser de aço e de
    alumínio —, e a superfície sozinha perde essa informação: as faces viravam ``surface_1``, ``surface_2`` e o corpo
    inteiro recebia um material só. Aqui cada face sabe a que sólido pertence, e cada sólido traz o volume que o
    kernel do CAD calculou — que é a conferência da tesselação, não uma segunda medida do mesmo número.
    """

    geometry: SurfaceMesh
    parts: dict[str, dict[str, Any]]
    source: str = ""

    def names(self) -> list[str]:
        """Os nomes das superfícies, na ordem do arquivo."""
        return list(self.geometry.names())

    def part_of(self, surface: str) -> list[str]:
        """As peças donas desta superfície — duas quando ela é a interface entre duas peças."""
        return [name for name, part in self.parts.items() if surface in part["surfaces"]]

    def _signature(self) -> dict[str, dict[str, Any]]:
        """Centroide, área e normal de cada superfície nomeada — a assinatura que revela faces sobrepostas."""
        vertices, triangles = self.geometry.vertices, self.geometry.triangles
        faces_of: dict[str, list[int]] = {}
        for face, name in enumerate(self.geometry.face_names):
            faces_of.setdefault(str(name), []).append(face)
        out: dict[str, dict[str, Any]] = {}
        for name, faces in faces_of.items():
            corners = triangles[np.asarray(faces, dtype=np.int64)]
            p0, p1, p2 = vertices[corners[:, 0]], vertices[corners[:, 1]], vertices[corners[:, 2]]
            cross = np.cross(p1 - p0, p2 - p0)
            areas = 0.5 * np.linalg.norm(cross, axis=1)
            total = float(areas.sum())
            if total <= 0.0:
                continue
            centres = (p0 + p1 + p2) / 3.0
            out[name] = {"centroid": (centres * areas[:, None]).sum(axis=0) / total, "area": total,
                         "normal": cross.sum(axis=0) / (2.0 * total)}
        return out

    def interfaces(self, tolerance: float | None = None) -> list[dict[str, Any]]:
        """Os pares de superfícies que são a mesma interface física: a face compartilhada e a face duplicada.

        Duas peças de um STEP podem dividir a **mesma** face (o kernel devolve o mesmo ``tag`` para as duas) ou
        carregar **duas faces sobrepostas**, quando a exportação duplicou a superfície. As duas formas são a mesma
        coisa na peça, e o caso precisa saber disso: uma interface não é parede, é continuidade entre materiais.
        """
        pairs: list[dict[str, Any]] = []
        for left, right in itertools.combinations(sorted(self.parts), 2):
            for name in sorted(set(self.parts[left]["surfaces"]) & set(self.parts[right]["surfaces"])):
                pairs.append({"a": name, "b": name, "parts": [left, right], "kind": "face compartilhada"})
        signature = self._signature()
        extent = float(np.max(np.ptp(self.geometry.vertices, axis=0))) or 1.0
        tol = float(tolerance if tolerance is not None else 1e-6 * extent)
        for left, right in itertools.combinations(sorted(signature), 2):
            if set(self.part_of(left)) & set(self.part_of(right)):
                continue                                     # mesma peça: não é interface entre materiais
            a, b = signature[left], signature[right]
            if float(np.linalg.norm(a["centroid"] - b["centroid"])) > tol:
                continue
            if abs(a["area"] - b["area"]) > tol * max(a["area"], 1e-12) ** 0.5 + 1e-12:
                continue
            if float(a["normal"] @ b["normal"]) > -0.999:
                continue                                     # coincidentes, mas viradas para o mesmo lado
            pairs.append({"a": left, "b": right, "parts": [self.part_of(left)[0], self.part_of(right)[0]],
                          "kind": "face duplicada", "area_m2": round(a["area"], 12)})
        return pairs

    def shared(self) -> list[str]:
        """As superfícies que fazem parte de uma interface — compartilhada pelo kernel ou duplicada no arquivo."""
        names: set[str] = set()
        for pair in self.interfaces():
            names.update((pair["a"], pair["b"]))
        return sorted(names)

    def volume_of(self, part: str) -> float | None:
        return self.parts[part].get("volume_m3")

    def volume_error(self) -> dict[str, dict[str, float | None]]:
        """O volume do CAD ao lado do volume da superfície fechada: a diferença é o erro da tesselação."""
        out: dict[str, dict[str, float | None]] = {}
        for name, part in self.parts.items():
            faces = np.asarray(part.get("faces", []), dtype=np.int64)
            if not len(faces):
                continue
            sub = SurfaceMesh(self.geometry.vertices, self.geometry.triangles[faces],
                              tuple(np.asarray(self.geometry.face_names, dtype=object)[faces]),
                              source=self.geometry.source)
            shell = float(sub.signed_volume()) if sub.edge_statistics()["watertight"] else None
            cad = part.get("volume_m3")
            out[name] = {"cad_m3": cad, "surface_m3": shell,
                         "relative": (abs(shell - cad) / cad if (shell is not None and cad) else None)}
        return out

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "surfaces": self.names(),
                "parts": {name: {"surfaces": list(part["surfaces"]), "volume_m3": part.get("volume_m3"),
                                 "faces": len(part.get("faces", []))}
                          for name, part in self.parts.items()},
                "shared": self.shared(), "interfaces": self.interfaces(),
                "volume_error": self.volume_error()}


def import_solids(path: str | Path, *, scale: float = 1.0, feature_deg: float = 35.0) -> Solids:
    """Lê um arquivo CAD **com as peças**: cada sólido do STEP vira um componente com as suas superfícies.

    Um STL ou um OBJ não carrega sólidos — a superfície é só uma nuvem de triângulos —, e o arquivo volta com uma
    peça única chamada ``body``, que é a verdade sobre ele. Um STEP de montagem, não: os volumes existem no arquivo,
    e ``gmsh.model.getBoundary`` diz quais faces são de cada um.
    """
    path = Path(path)
    if not path.is_file():
        raise GeometryRejected(f"o arquivo de geometria não existe: {path}")
    if scale <= 0:
        raise GeometryRejected(f"scale = {scale!r}: o fator para metros tem de ser positivo")
    suffix = path.suffix.lower()
    if suffix in _CAD_SUFFIXES:
        vertices, triangles, names, parts = _read_occ(path, scale)
    elif suffix in _MESH_SUFFIXES:
        vertices, triangles = _read_meshio(path)
        vertices = vertices * float(scale)
        names = ["surface"] * len(triangles)
        parts = {"body": {"surfaces": ["surface"], "volume_m3": None, "faces": list(range(len(names)))}}
    else:
        raise GeometryRejected(f"formato {suffix!r} não é lido; use {', '.join(_MESH_SUFFIXES + _CAD_SUFFIXES)}")
    geometry = SurfaceMesh(vertices, triangles, tuple(names), source=f"cad:{path.name}")
    if feature_deg != 35.0:
        patches = geometry.patch_components(feature_deg)
        label = np.empty(len(geometry.triangles), dtype=object)
        for index, block in enumerate(patches):
            label[block] = f"surface_{index + 1}"
        geometry = SurfaceMesh(geometry.vertices, geometry.triangles, tuple(str(v) for v in label),
                               source=geometry.source)
    for part in parts.values():
        part["faces"] = [int(i) for i in part.get("faces", [])]
    return Solids(geometry=geometry, parts=parts, source=f"cad:{path.name}")


def _kinds_by_surface(geometry: SurfaceMesh, *, flow_axis: Sequence[float],
                      symmetry_axes: Iterable[int] = ()) -> dict[str, str]:
    """O tipo de cada superfície do CAD pela identificação: a maioria das faces daquela superfície decide."""
    found = identify(geometry, flow_axis=flow_axis, symmetry_axes=symmetry_axes)
    found.pop("_report", None)
    per_face: dict[int, str] = {}
    for entry in found.values():
        if isinstance(entry, dict):
            for face in entry["faces"]:
                per_face[int(face)] = str(entry["kind"])
    votes: dict[str, dict[str, int]] = {}
    for face, name in enumerate(geometry.face_names):       # por face: names() devolve só os nomes únicos
        kind = per_face.get(face)
        if kind is None:
            continue
        votes.setdefault(name, {}).setdefault(kind, 0)
        votes[name][kind] += 1
    return {name: max(counts.items(), key=lambda item: (item[1], item[0]))[0] for name, counts in votes.items()}


def case_from_solids(solids: Solids, *, name: str = "", materials: dict[str, Material | str] | None = None,
                     default_material: Material | str = "steel", mesh: MeshSpec | None = None,
                     operating: dict[str, float] | None = None, flow_axis: Sequence[float] = (1.0, 0.0, 0.0),
                     speed_m_s: float = 1.0, pressure_pa: float = 0.0, symmetry_axes: Iterable[int] = (),
                     surfaces: dict[str, tuple[str, BoundaryCondition]] | None = None,
                     overrides: dict[str, str] | None = None, characteristic_length_m: float = 0.0,
                     provenance: dict[str, Any] | None = None) -> CaseDefinition:
    """O caso de uma montagem: **um componente (e um material) por sólido do CAD**.

    As superfícies mantêm o nome que o CAD deu a elas — ``surface_7`` é o nome que o cliente vai reconhecer —, e o
    tipo de cada uma vem da identificação (entrada, saída, parede, simetria), com ``overrides`` para corrigir. A
    superfície compartilhada por duas peças é a **interface**: ela não é fronteira do domínio, é a continuidade entre
    dois materiais, e o caso a marca como tal em vez de tratá-la como parede.
    """
    materials = dict(materials or {})
    by_part: dict[str, Material] = {}
    for part in solids.parts:
        chosen = materials.get(part, default_material)
        if isinstance(chosen, Material):
            by_part[part] = chosen
        elif isinstance(chosen, str) and chosen in DEFAULT_MATERIALS:
            by_part[part] = DEFAULT_MATERIALS[chosen]
        else:
            raise GeometryRejected(f"peça {part!r}: material {chosen!r} não é um Material nem um nome conhecido "
                                   f"({', '.join(DEFAULT_MATERIALS)})")
    shared = set(solids.shared())
    if surfaces is None:
        kinds = _kinds_by_surface(solids.geometry, flow_axis=flow_axis, symmetry_axes=symmetry_axes)
        declared: dict[str, tuple[str, BoundaryCondition]] = {}
        for surface in solids.names():
            if surface in shared:
                declared[surface] = ("interface", BoundaryCondition("interface"))
                continue
            kind = (overrides or {}).get(surface, kinds.get(surface, "wall"))
            declared[surface] = (kind, default_bc(kind, speed_m_s=speed_m_s, pressure_pa=pressure_pa))
    else:
        declared = dict(surfaces)
    model: dict[str, Surface] = {}
    for surface, (kind, bc) in declared.items():
        owners = solids.part_of(surface)
        component = "" if surface in shared else (owners[0] if owners else "")
        model[surface] = Surface(surface, kind, bc, component)
    components = {part: Component(part, by_part[part].name, tuple(solids.parts[part]["surfaces"]),
                                  note=("volume do CAD: " + f"{solids.parts[part]['volume_m3']:.6g} m3"
                                        if solids.parts[part].get("volume_m3") else ""))
                  for part in solids.parts}
    file_stem = Path(solids.source.split(":")[-1]).stem
    return CaseDefinition(
        name=name or f"montagem:{file_stem}",
        geometry=solids.geometry, surfaces=model, components=components,
        materials={material.name: material for material in by_part.values()},
        mesh=mesh or MeshSpec(h_m=_suggest_h(solids.geometry)), operating=dict(operating or {}),
        flow_axis=tuple(float(v) for v in flow_axis), characteristic_length_m=float(characteristic_length_m),
        provenance=dict(provenance or {}, geometry=solids.geometry.source, solids=solids.as_dict()))



def _read_meshio(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        import meshio
    except ImportError as exc:                                     # pragma: no cover - ambiente sem meshio
        raise GeometryRejected("ler STL/OBJ/PLY/MSH precisa do meshio instalado") from exc
    try:
        data = meshio.read(str(path))
    except Exception as exc:                                        # noqa: BLE001 - o erro é do arquivo do usuário
        raise GeometryRejected(f"{path.name}: não foi possível ler ({type(exc).__name__}: {exc})") from exc
    points = np.asarray(data.points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise GeometryRejected(f"{path.name}: os pontos têm forma {points.shape}, não (V, 3)")
    triangles = []
    for block in data.cells:
        kind = block.type
        if kind == "triangle":
            triangles.append(np.asarray(block.data, dtype=np.int64))
        elif kind == "quad":
            quad = np.asarray(block.data, dtype=np.int64)
            triangles.append(np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]))
    if not triangles:
        raise GeometryRejected(f"{path.name}: não tem triângulos; um arquivo só com células de volume não é uma "
                               f"geometria de superfície (exporte a fronteira)")
    return points, np.vstack(triangles)


def _read_occ(path: Path, scale: float) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, dict[str, Any]]]:
    """STEP/IGES pelo kernel OpenCASCADE do gmsh, com o nome de cada face e **de que sólido ela é**.

    O quarto valor é o mapa das peças: ````{peça: {surfaces, volume_m3}}``. Num STEP de montagem os sólidos são as
    unidades de material — duas peças do mesmo arquivo podem ser de aço e de alumínio —, e a superfície sozinha perde
    essa informação. Um arquivo sem sólidos (IGES, ou um STEP só de faces) devolve uma peça única chamada ``body``.
    """
    try:
        import gmsh
    except ImportError as exc:                                     # pragma: no cover - ambiente sem gmsh
        raise GeometryRejected("ler STEP/IGES precisa do gmsh instalado") from exc
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("lpm_cad")
        try:
            gmsh.model.occ.importShapes(str(path))
        except Exception as exc:                                    # noqa: BLE001 - arquivo do usuário
            raise GeometryRejected(f"{path.name}: o kernel OCC não abriu o arquivo ({exc})") from exc
        gmsh.model.occ.synchronize()
        volume_names: dict[int, str] = {}
        for _, group in gmsh.model.getPhysicalGroups(3):
            name = gmsh.model.getPhysicalName(3, group)
            for _, tag in gmsh.model.getEntitiesForPhysicalGroup(3, group):
                volume_names[int(tag)] = name or f"solid_{tag}"
        parts: dict[str, dict[str, Any]] = {}
        surface_of_volume: dict[int, list[int]] = {}
        for _, tag in gmsh.model.getEntities(3):
            tag = int(tag)
            boundary = gmsh.model.getBoundary([(3, tag)], oriented=False, recursive=False)
            surface_of_volume[tag] = [int(t) for dim, t in boundary if dim == 2]
            name = volume_names.get(tag, f"solid_{tag}")
            volume: float | None = None
            try:
                volume = float(gmsh.model.occ.getMass(3, tag)) * float(scale) ** 3
            except Exception:                                       # noqa: BLE001 - o volume é um extra
                volume = None
            parts[name] = {"surfaces": [], "volume_m3": volume, "tag": tag}
        if scale != 1.0:
            gmsh.model.occ.dilate(gmsh.model.getEntities(), 0.0, 0.0, 0.0, scale, scale, scale)
            gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1.0e3 * scale)
        gmsh.model.mesh.generate(2)
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        index_of = {int(tag): row for row, tag in enumerate(node_tags)}
        vertices = np.asarray(coordinates, dtype=float).reshape(-1, 3)
        names_of_tag: dict[int, str] = {}
        for _, group in gmsh.model.getPhysicalGroups(2):
            name = gmsh.model.getPhysicalName(2, group)
            for _, tag in gmsh.model.getEntitiesForPhysicalGroup(2, group):
                names_of_tag[int(tag)] = name or f"surface_{tag}"
        part_of_surface: dict[int, list[str]] = {}
        for volume, surfaces in surface_of_volume.items():
            for surface in surfaces:
                part_of_surface.setdefault(surface, []).append(volume_names.get(volume, f"solid_{volume}"))
        faces_of_part: dict[str, list[int]] = {name: [] for name in parts}
        triangles, names = [], []
        for _, tag in gmsh.model.getEntities(2):
            tag = int(tag)
            kinds, _, node_lists = gmsh.model.mesh.getElements(2, tag)
            label = names_of_tag.get(tag, f"surface_{tag}")
            for kind, nodes in zip(kinds, node_lists, strict=True):
                if kind != 2:                                      # só triângulos; mande o CAD com faces simples
                    continue
                tags = np.asarray(nodes, dtype=np.int64).reshape(-1, 3)
                block = np.vectorize(index_of.__getitem__, otypes=[np.int64])(tags)
                for part in part_of_surface.get(tag, []):
                    if label not in parts[part]["surfaces"]:
                        parts[part]["surfaces"].append(label)
                triangles.append(block)
                names.extend([label] * len(tags))
                for part in part_of_surface.get(tag, []):
                    faces_of_part[part].extend(range(len(names) - len(tags), len(names)))
        if not triangles:
            raise GeometryRejected(f"{path.name}: o CAD não gerou triângulos — o arquivo tem faces que não são "
                                   f"superfícies simples?")
        if not parts:
            faces = np.arange(len(names))
            parts = {"body": {"surfaces": sorted(set(names)), "volume_m3": None, "tag": 0}}
            faces_of_part = {"body": list(faces)}
        for name, part in parts.items():
            part["faces"] = faces_of_part.get(name, [])
        return vertices, np.vstack(triangles), names, parts
    finally:
        gmsh.finalize()


def save_cad(mesh: SurfaceMesh | EdgeMesh, path: str | Path) -> Path:
    """Grava a geometria em STL/OBJ/PLY (meshio) — o que se manda a quem não abre o caso."""
    try:
        import meshio
    except ImportError as exc:                                     # pragma: no cover - ambiente sem meshio
        raise GeometryRejected("gravar STL/OBJ precisa do meshio instalado") from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(mesh, EdgeMesh):
        lines = np.asarray(mesh.segments, dtype=np.int64)
        meshio.write(str(path), meshio.Mesh(mesh.vertices, [("line", lines)]))
    else:
        meshio.write(str(path), meshio.Mesh(mesh.vertices, [("triangle", np.asarray(mesh.triangles, np.int64))]))
    return path


# ------------------------------------------------------------------------------------------------- a fábrica
def parametric(kind: str, **params: Any) -> SurfaceMesh | EdgeMesh:
    """A geometria paramétrica pelo nome — o que a campanha enfileira e o que o usuário pede por ``kind``."""
    builders = {
        "box": box_surface, "rectangle": rectangle_surface, "disk": disk_surface, "cylinder": cylinder_surface,
        "sphere": sphere_surface, "airfoil": airfoil_surface, "polygon": polygon_surface, "extrude": extrude_surface,
        "revolve": revolve_surface, "plate_with_hole": plate_with_hole_surface,
    }
    if kind not in builders:
        raise KeyError(f"geometria {kind!r} não existe; conhecidas: {', '.join(FAMILIES)}")
    return builders[kind](**params)


def case_from_geometry(geometry: SurfaceMesh | EdgeMesh, *, name: str, surfaces: dict[str, tuple[str, BoundaryCondition]],
                       material: Material | str, mesh: MeshSpec, operating: dict[str, float] | None = None,
                       flow_axis: Sequence[float] = (1.0, 0.0, 0.0),
                       components: dict[str, Component] | None = None,
                       characteristic_length_m: float = 0.0,
                       provenance: dict[str, Any] | None = None) -> CaseDefinition:
    """O caso com as superfícies que **quem conhece a peça** declarou: ``{nome: (tipo, condição)}``."""
    material = DEFAULT_MATERIALS.get(material, material) if isinstance(material, str) else material
    if not isinstance(material, Material):
        raise TypeError(f"material tem de ser um Material ou um nome conhecido ({', '.join(DEFAULT_MATERIALS)})")
    declared = set(geometry.names())
    extra = sorted(set(surfaces) - declared)
    if extra:
        raise GeometryRejected(f"{name}: superfícies declaradas que a geometria não tem: {', '.join(extra)}")
    missing = sorted(declared - set(surfaces))
    if missing:
        raise GeometryRejected(f"{name}: a geometria tem superfícies sem condição de contorno: {', '.join(missing)}")
    model = {key: Surface(key, kind, bc, component="body") for key, (kind, bc) in surfaces.items()}
    body = Component("body", material.name, tuple(sorted(model)))
    return CaseDefinition(name=name, geometry=geometry, surfaces=model,
                          components=components or {"body": body},
                          materials={material.name: material}, mesh=mesh, operating=dict(operating or {}),
                          flow_axis=tuple(float(v) for v in flow_axis),
                          characteristic_length_m=float(characteristic_length_m),
                          provenance=dict(provenance or {}, geometry=geometry.source))


def auto_case(geometry: SurfaceMesh | EdgeMesh, *, name: str = "", material: Material | str = "water",
              mesh: MeshSpec | None = None, flow_axis: Sequence[float] | None = (1.0, 0.0, 0.0),
              speed_m_s: float = 1.0, pressure_pa: float = 0.0, symmetry_axes: Iterable[int] = (),
              overrides: dict[str, str] | None = None,
              provenance: dict[str, Any] | None = None) -> CaseDefinition:
    """O caso automático: identifica as superfícies e aplica o contorno padrão de cada tipo.

    Entrada ``velocity_inlet``, saída ``pressure_outlet``, parede ``wall_no_slip``, simetria ``symmetry`` — os quatro
    que 90 % dos casos de CFD incompressível usam. Com ``flow_axis=None`` não há entrada nem saída: é um sólido, e o
    contorno dele é parede (condução, elasticidade, um corpo imerso). ``overrides`` troca a condição padrão de uma
    superfície pelo nome, porque a classificação é o ponto de partida, não o veredito.

    A geometria é **renomeada** com os nomes da identificação: um STL traz "surface" em todas as faces, e um caso cujas
    superfícies se chamam todas ``surface`` não tem condição de contorno que se possa declarar. Quem quiser os nomes do
    CAD chama :func:`~.case.identify` e monta o caso à mão.
    """
    if flow_axis is None:
        found = identify(geometry, flow_axis=(0.0, 0.0, 1.0), symmetry_axes=(), tolerance_deg=0.0)
        for value in found.values():
            if isinstance(value, dict):
                value["kind"] = "wall"
    else:
        found = identify(geometry, flow_axis=flow_axis, symmetry_axes=symmetry_axes)
    report = found.pop("_report")
    labels = np.empty(len(geometry.triangles if isinstance(geometry, SurfaceMesh) else geometry.segments),
                      dtype=object)
    surfaces: dict[str, tuple[str, BoundaryCondition]] = {}
    for key, entry in found.items():
        kind = (overrides or {}).get(key, entry["kind"])
        labels[entry["faces"]] = key
        surfaces[key] = (kind, default_bc(kind, speed_m_s=speed_m_s, pressure_pa=pressure_pa))
    renamed = (SurfaceMesh(geometry.vertices, geometry.triangles, tuple(str(v) for v in labels), geometry.source)
               if isinstance(geometry, SurfaceMesh)
               else EdgeMesh(geometry.vertices, geometry.segments, tuple(str(v) for v in labels), geometry.source))
    return case_from_geometry(renamed, name=name or f"{geometry.source.split(':')[-1]}", surfaces=surfaces,
                              material=material, mesh=mesh or MeshSpec(h_m=_suggest_h(geometry)),
                              flow_axis=flow_axis if flow_axis is not None else (1.0, 0.0, 0.0),
                              provenance=dict(provenance or {}, identification=report,
                                              raw_identification={k: v["reason"] for k, v in found.items()}))


def default_bc(kind: str, *, speed_m_s: float, pressure_pa: float) -> BoundaryCondition:
    if kind == "inlet":
        return BoundaryCondition("velocity_inlet", {"speed_m_s": float(speed_m_s)})
    if kind == "outlet":
        return BoundaryCondition("pressure_outlet", {"pressure_pa": float(pressure_pa)})
    if kind == "symmetry":
        return BoundaryCondition("symmetry")
    return BoundaryCondition("wall_no_slip")


def _suggest_h(geometry: SurfaceMesh | EdgeMesh) -> float:
    """Um ``h`` inicial: vinte células ao longo do maior lado. É sugestão, não medida — e está escrita como tal."""
    extent = float(np.max(np.ptp(geometry.vertices, axis=0)))
    return float(f"{max(extent / 20.0, 1e-6):.3g}")


def file_digest(path: str | Path) -> str:
    """O sha-256 de um arquivo de geometria, para o caso declarar de onde veio e o cache distinguir duas versões."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
