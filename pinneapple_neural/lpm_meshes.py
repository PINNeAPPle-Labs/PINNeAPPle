"""As malhas que uma família sabe escrever: a superfície do corpo quando ela não é só uma nuvem de pontos.

Uma família entrega pontos de superfície porque é isso que o modelo aprende. Algumas, porém, **escrevem a geometria**
— duas caixas, um cone de revolução, uma esfera de direções — e nesse caso a malha é exata e não precisa ser inferida.
A diferença aparece no render: uma nuvem de 128 pontos de um cone vira uma explosão de pastilhas, e o cone que eles
sustentam é um bocal. Quem sabe a malha entrega a malha (:meth:`FieldFamily.geometry_mesh`), e quem não sabe continua
sendo desenhado pela nuvem, com a diferença dita na legenda.

    from pinneapple_neural.lpm_meshes import grid_shell
    faces = grid_shell(16, 8, wrap=True)              # uma casca de 16 x 8 em torno do eixo

Os índices são os da nuvem achatada em ordem de linha — ``indice = i * colunas + j`` —, que é como as famílias já
escrevem os seus pontos. Nada aqui move um vértice: a malha usa os pontos que a família produziu, e só diz quais deles
são vizinhos.
"""
from __future__ import annotations

import numpy as np

__all__ = ["grid_shell", "merge", "weld"]


def grid_shell(rows: int, cols: int, *, wrap: bool = False, pole_rows: tuple[int, ...] = (),
               offset: int = 0) -> np.ndarray:
    """Triângulos de uma grade estruturada ``(rows, cols)`` achatada em ordem de linha.

    ``wrap`` fecha a última coluna na primeira (um corpo de revolução não tem costura), e ``pole_rows`` são as linhas
    em que todos os pontos coincidem — o polo de uma esfera —, onde o quadrilátero degenera e só o triângulo existe.
    ``offset`` desloca os índices para uma malha que junta vários blocos na mesma lista de vértices.
    """
    if rows < 2 or cols < 2:
        raise ValueError(f"a grid needs at least 2 x 2 points, got {rows} x {cols}")
    span = cols if wrap else cols - 1
    index = (np.arange(rows)[:, None] * cols + np.arange(cols)[None, :]).astype(np.int64)
    next_row = np.roll(index, -1, axis=0)                      # a linha seguinte; a última é descartada abaixo
    next_col = np.roll(index, -1, axis=1)
    next_both = np.roll(next_row, -1, axis=1)
    rows_used = rows - 1
    a = index[:rows_used, :span].ravel()
    b = next_row[:rows_used, :span].ravel()
    c = next_both[:rows_used, :span].ravel()
    d = next_col[:rows_used, :span].ravel()
    triangles = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)], axis=0)
    if pole_rows:                                              # no polo, o quadrilátero é um triângulo
        flat = {int(row) * cols for row in pole_rows}
        degenerate = (np.isin(triangles[:, 0], list(flat)) & np.isin(triangles[:, 1], list(flat))) | \
                     (np.isin(triangles[:, 1], list(flat)) & np.isin(triangles[:, 2], list(flat))) | \
                     (np.isin(triangles[:, 0], list(flat)) & np.isin(triangles[:, 2], list(flat)))
        triangles = triangles[~degenerate]
    return triangles + offset


def merge(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Junta malhas numa só, deslocando os índices: um corpo feito de duas caixas é uma malha com dois blocos."""
    verts, faces, offset = [], [], 0
    for vertices, triangles in meshes:
        vertices = np.asarray(vertices, dtype=float)
        verts.append(vertices)
        faces.append(np.asarray(triangles, dtype=np.int64) + offset)
        offset += len(vertices)
    if not verts:
        raise ValueError("merge needs at least one mesh")
    return np.vstack(verts), np.vstack(faces)


def weld(vertices: np.ndarray, faces: np.ndarray, *, decimals: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Cola vértices que coincidem e reindexa os triângulos: as costuras de uma malha montada em blocos.

    As faces de uma caixa são escritas uma a uma e cada uma tem os seus próprios vértices nos cantos; sem soldar, o
    corpo tem uma aresta de borda em cada quina e não é fechado, por mais que os pontos coincidam. ``decimals`` é a
    tolerância em casas decimais — os vértices vêm da mesma expressão, então coincidem exatamente.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    _, first, inverse = np.unique(np.round(vertices, decimals), axis=0, return_index=True, return_inverse=True)
    return vertices[first], inverse.ravel()[faces]

