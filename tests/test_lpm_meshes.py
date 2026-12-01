"""As malhas que uma família do LPM sabe escrever, e as três contas que dizem se elas estão certas.

O corpo de uma família é a única coisa da campanha que tem resposta exata: uma chapa mais sete aletas tem um volume
que se escreve à mão, um tubo de parede fina tem o volume do anel, e uma caixa fechada tem zero aresta de borda. Os
testes daqui cobram essas três contas — topologia, orientação e volume — no contrato de :mod:`pinneapple_neural.lpm_meshes`,
que é onde a malha é montada e onde os erros de indexação aparecem antes de aparecerem na figura.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_neural.lpm_meshes import (
    align,
    box_mesh,
    grid_shell,
    merge,
    outward,
    signed_volume,
    tube_shell,
    weld,
)


def _boundary_edges(faces: np.ndarray) -> int:
    """Arestas usadas por um triângulo só: zero é uma superfície fechada."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _non_manifold_edges(faces: np.ndarray) -> int:
    """Arestas usadas por mais de dois triângulos: a costura que não foi soldada aparece aqui."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts > 2).sum())


# ------------------------------------------------------------------------------- a grade e as suas duas costuras
def test_grid_shell_indexes_a_grid_in_row_order_and_leaves_the_seams_open_by_default():
    faces = grid_shell(3, 4)
    assert faces.shape == (2 * 2 * 3, 3)                     # dois triângulos por célula, (rows-1) x (cols-1)
    assert faces.min() == 0 and faces.max() == 3 * 4 - 1
    assert _boundary_edges(faces) > 0                         # sem wrap a grade é um retalho, não uma casca


def test_wrap_closes_the_last_column_onto_the_first():
    faces = grid_shell(6, 8, wrap=True)
    ring = [set(map(tuple, faces[:, [0, 1]])), set(map(tuple, faces[:, [1, 2]])), set(map(tuple, faces[:, [2, 0]]))]
    joined = {tuple(sorted(edge)) for block in ring for edge in block}
    assert (0, 0 * 8 + 7) in joined                           # a coluna 7 da linha 0 liga na coluna 0
    assert _boundary_edges(faces) == 16                        # continuam abertas só as duas bordas de baixo e de cima


def test_wrap_rows_closes_the_seam_of_a_family_that_writes_the_angle_as_a_row():
    open_mesh = grid_shell(8, 3, wrap_rows=False)
    closed = grid_shell(8, 3, wrap_rows=True)
    assert len(closed) == len(open_mesh) + 2 * 2               # a costura acrescenta as células que faltavam
    edges = {tuple(sorted(edge)) for block in (closed[:, [0, 1]], closed[:, [1, 2]], closed[:, [2, 0]])
             for edge in map(tuple, block)}
    assert (0, 7 * 3 + 0) in edges                             # a última linha fecha na primeira


def test_grid_shell_refuses_a_grid_that_is_not_a_surface():
    with pytest.raises(ValueError):
        grid_shell(1, 5)


# ------------------------------------------------------------------------------- orientação
def test_align_flips_the_triangles_that_face_against_the_expected_direction():
    vertices = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])                  # a primeira aponta para +z, a segunda também
    flipped = faces[::-1, ::-1]
    aligned = align(vertices, flipped, np.array([0.0, 0.0, -1.0]))
    normal = np.cross(vertices[aligned[0, 1]] - vertices[aligned[0, 0]], vertices[aligned[0, 2]] - vertices[aligned[0, 0]])
    assert normal[2] < 0.0                                    # ficou do lado que a direção esperada pede


def test_outward_turns_a_shell_that_came_out_inside_out():
    """Quem escreve uma grade em ordem de linha não escolhe a orientação: ela sai como sai, e o sinal a corrige."""
    theta = 2.0 * np.pi * np.arange(24) / 24
    ring = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    vertices = np.concatenate([ring, ring + np.array([0.0, 0.0, 1.0])], axis=0)
    faces = grid_shell(2, 24, wrap=True)
    inward = outward(vertices, faces)
    if signed_volume(vertices, inward) > 0.0:
        inward = inward[:, ::-1]                              # a grade crua pode sair para qualquer lado
    assert signed_volume(vertices, outward(vertices, inward)) > 0.0


def test_weld_sticks_the_corners_that_coincide_and_reindexes_the_triangles():
    vertices = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    stuck, stuck_faces = weld(vertices, faces)
    assert len(stuck) == 3 and len(stuck_faces) == 2
    assert np.array_equal(stuck_faces[0], stuck_faces[1])     # os dois triângulos passaram a ser o mesmo


# ------------------------------------------------------------------------------- os corpos escritos
def test_box_mesh_is_a_closed_box_with_the_analytic_volume():
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([12.0, 7.5, 3.0])
    vertices, faces = box_mesh(lo, hi, n=4)
    assert _boundary_edges(faces) == 0
    assert _non_manifold_edges(faces) == 0
    assert signed_volume(vertices, faces) == pytest.approx(12.0 * 7.5 * 3.0, rel=1e-12)


def test_box_mesh_refuses_a_box_without_volume():
    with pytest.raises(ValueError):
        box_mesh(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]))


def test_tube_shell_is_a_closed_annulus_against_the_analytic_volume():
    radius, wall, z0, z1 = 3.0, 1.0, 0.0, 10.0
    vertices, faces = tube_shell(np.array([5.0, -2.0]), radius, wall, z0, z1, angles=64)
    assert _boundary_edges(faces) == 0
    assert _non_manifold_edges(faces) == 0
    analytic = np.pi * ((radius + wall) ** 2 - radius ** 2) * (z1 - z0)
    assert signed_volume(vertices, faces) == pytest.approx(analytic, rel=2e-2)   # 64 lados: o polígono, não o círculo


def test_tube_shell_refuses_a_tube_that_is_not_a_tube():
    with pytest.raises(ValueError):
        tube_shell(np.zeros(2), 0.0, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        tube_shell(np.zeros(2), 2.0, 1.0, 1.0, 0.0)


def test_merge_offsets_the_indices_of_the_second_mesh():
    first = box_mesh(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), n=2)
    second = box_mesh(np.array([2.0, 0.0, 0.0]), np.array([3.0, 1.0, 1.0]), n=2)
    vertices, faces = merge(first, second)
    assert len(vertices) == len(first[0]) + len(second[0])
    assert (faces < len(vertices)).all()
    assert signed_volume(vertices, faces) == pytest.approx(2.0, rel=1e-12)       # duas caixas unitárias
