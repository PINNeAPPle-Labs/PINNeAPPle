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
são vizinhos. A exceção são :func:`box_mesh` e :func:`tube_shell`, que **escrevem** o corpo: uma chapa com nove tubos
passantes não está amostrada na nuvem, e a malha dela não pode sair de pontos que a família não tem.
"""
from __future__ import annotations

import numpy as np

__all__ = ["align", "box_mesh", "grid_shell", "merge", "outward", "signed_volume", "tube_shell",
           "vertex_areas", "vertex_normals", "weld"]


def grid_shell(rows: int, cols: int, *, wrap: bool = False, wrap_rows: bool = False,
               pole_rows: tuple[int, ...] = (), offset: int = 0) -> np.ndarray:
    """Triângulos de uma grade estruturada ``(rows, cols)`` achatada em ordem de linha.

    ``wrap`` fecha a última coluna na primeira (um corpo de revolução não tem costura), ``wrap_rows`` faz o mesmo entre
    a última linha e a primeira — é o caso de uma família que escreve o ângulo como linha e o eixo como coluna, e
    ``pole_rows`` são as linhas em que todos os pontos coincidem — o polo de uma esfera —, onde o quadrilátero degenera
    e só o triângulo existe. ``offset`` desloca os índices para uma malha que junta vários blocos na mesma lista de
    vértices.
    """
    if rows < 2 or cols < 2:
        raise ValueError(f"a grid needs at least 2 x 2 points, got {rows} x {cols}")
    span = cols if wrap else cols - 1
    index = (np.arange(rows)[:, None] * cols + np.arange(cols)[None, :]).astype(np.int64)
    next_row = np.roll(index, -1, axis=0)                      # a linha seguinte; a última é descartada abaixo
    next_col = np.roll(index, -1, axis=1)
    next_both = np.roll(next_row, -1, axis=1)
    rows_used = rows if wrap_rows else rows - 1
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

    Um triângulo que **colapsa** na solda (dois dos seus três cantos viram o mesmo vértice) deixa de existir: ele não
    tem área, e mantê-lo faz a malha deixar de ser fechada naquele ponto. Era o que acontecia na esfera de direções da
    antena, onde a fileira do polo vira um vértice só: 32 triângulos de área zero, 34 arestas não-manifold e a esfera
    aberta em 33 cascas. Soldados e descartados, ela fica fechada, com uma casca e volume positivo.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    _, first, inverse = np.unique(np.round(vertices, decimals), axis=0, return_index=True, return_inverse=True)
    welded = inverse.ravel()[faces]
    collapsed = ((welded[:, 0] == welded[:, 1]) | (welded[:, 1] == welded[:, 2]) | (welded[:, 0] == welded[:, 2]))
    return vertices[first], welded[~collapsed]


def vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A área de superfície que cabe a cada vértice: um terço de cada triângulo que o usa.

    É o peso que falta para transformar um campo em uma força: a integral de ``Cp`` sobre o corpo é ``Σ Cp · n · dA``,
    e ``dA`` por vértice é isto. A malha já sabe a área melhor do que a distância entre pontos vizinhos — num bordo de
    ataque curvo, o espaçamento entre pontos não é a área do painel.
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    out = np.zeros(len(vertices))
    np.add.at(out, faces.ravel(), np.repeat(area / 3.0, 3))
    return out


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A normal unitária em cada vértice: a soma das normais dos triângulos que o usam, pesadas pela área."""
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normal = np.cross(b - a, c - a)                      # o comprimento é o dobro da área: já vem pesada
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], normal)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(length > 0.0, length, 1.0)


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """O volume que a malha encerra, pelo teorema da divergência — e o sinal diz para onde as faces apontam.

    Um corpo fechado com as normais para fora dá volume positivo; o mesmo corpo com as faces viradas para dentro dá o
    mesmo número com o sinal trocado. É a checagem que faltava: a malha de um bocal pode estar com os vértices certos e
    as faces ao contrário, e isso não aparece na figura.
    """
    a, b, c = (np.asarray(vertices, float)[np.asarray(faces, np.int64)[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def align(vertices: np.ndarray, faces: np.ndarray, outward: np.ndarray) -> np.ndarray:
    """Vira cada triângulo que aponta contra a direção esperada.

    ``outward`` é uma direção só (a tampa olha para +z) ou uma por triângulo (a parede de um furo olha para o eixo). A
    malha é montada em blocos e cada bloco tem a sua convenção; sem isto, metade das faces fica para dentro e o material
    do Studio acha que está vendo o avesso do corpo.
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    expected = np.broadcast_to(np.asarray(outward, float), normal.shape)
    backward = (normal * expected).sum(axis=1) < 0.0
    faces = faces.copy()
    faces[backward] = faces[backward][:, ::-1]
    return faces


def outward(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vira a malha inteira quando as faces apontam para dentro.

    Uma casca fechada tem volume positivo com as normais para fora; uma casca aberta — o cone de um bocal, a pele de
    uma asa, um tubo sem as tampas — dá um número com sinal, e o sinal diz a mesma coisa. Basta virar todas as faces
    de uma vez: quem escreve a grade em ordem de linha não escolhe a orientação, ela sai como sai.
    """
    faces = np.asarray(faces, np.int64)
    return faces[:, ::-1] if signed_volume(vertices, faces) < 0.0 else faces


def box_mesh(lo: np.ndarray, hi: np.ndarray, *, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """As seis faces de uma caixa, soldadas: um corpo que a família escreve em vez de amostrar.

    ``n`` é o número de amostras por aresta de face. As normais apontam para fora — cada face é orientada pela sua
    própria direção antes de soldar, então o volume que a malha encerra sai positivo.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if n < 2 or np.any(hi <= lo):
        raise ValueError("a box needs two samples per edge and a positive extent")
    steps = np.linspace(0.0, 1.0, n)
    u, v = np.meshgrid(steps, steps, indexing="ij")
    verts, faces, offset = [], [], 0
    for axis in range(3):
        for sign in (-1.0, 1.0):
            across = [i for i in range(3) if i != axis]
            points = np.zeros((n * n, 3))
            points[:, axis] = hi[axis] if sign > 0 else lo[axis]
            points[:, across[0]] = lo[across[0]] + u.ravel() * (hi[across[0]] - lo[across[0]])
            points[:, across[1]] = lo[across[1]] + v.ravel() * (hi[across[1]] - lo[across[1]])
            outside = np.zeros(3)
            outside[axis] = sign
            verts.append(points)
            faces.append(align(points, grid_shell(n, n), outside) + offset)
            offset += n * n
    return weld(np.vstack(verts), np.vstack(faces))


def tube_shell(centre: np.ndarray, radius: float, wall: float, z0: float, z1: float, *,
               angles: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Um tubo de parede fina e fechado: a parede de dentro, a de fora e os dois anéis das pontas.

    É assim que um furo atravessado se desenha sem inventar uma malha com buraco: o espelho de tubos é a chapa sólida
    mais nove tubos que a atravessam, que é o corpo de verdade — e a parede de dentro do tubo é exatamente a superfície
    onde a família lê o campo. A malha é fechada por construção e não tem costura entre peças.
    """
    centre = np.asarray(centre, float)
    if radius <= 0.0 or wall <= 0.0 or z1 <= z0:
        raise ValueError("a tube needs a positive radius, a positive wall and an upward span")
    theta = 2.0 * np.pi * np.arange(angles) / angles
    direction = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    x, y = centre[0], centre[1]
    inner, outer = radius, radius + wall
    rings = {
        "in": np.stack([x + inner * direction[:, 0], y + inner * direction[:, 1]], axis=1),
        "out": np.stack([x + outer * direction[:, 0], y + outer * direction[:, 1]], axis=1),
    }
    verts, faces = [], []

    def ring(name: str, z: float) -> np.ndarray:
        return np.concatenate([rings[name], np.full((angles, 1), z)], axis=1)

    for name, sign in (("in", -1.0), ("out", 1.0)):
        block = np.concatenate([ring(name, z0), ring(name, z1)], axis=0)
        offset = sum(len(v) for v in verts)
        verts.append(block)
        grid = grid_shell(2, angles, wrap=True)
        radial = block[grid].mean(axis=1)[:, :2] - np.array([x, y])
        unit = radial / np.linalg.norm(radial, axis=1, keepdims=True)
        expected = np.concatenate([sign * unit, np.zeros((len(grid), 1))], axis=1)
        faces.append(align(block, grid, expected) + offset)
    for z, sign in ((z0, -1.0), (z1, 1.0)):
        annulus = np.concatenate([ring("out", z), ring("in", z)], axis=0)
        offset = sum(len(v) for v in verts)
        verts.append(annulus)
        quad = np.concatenate([np.stack([np.arange(angles), (np.arange(angles) + 1) % angles,
                                         angles + (np.arange(angles) + 1) % angles, angles + np.arange(angles)],
                                        axis=1)])
        triangles = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]], axis=0)
        faces.append(align(annulus, triangles, np.array([0.0, 0.0, sign])) + offset)
    return weld(np.vstack(verts), np.vstack(faces), decimals=9)
