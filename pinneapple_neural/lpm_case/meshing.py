"""Malha: geração, conversão, refinamento e particionamento — e o que cada solver exige, declarado.

Os três tipos não são gosto, são exigência do solver e do corpo:

``structured``
    uma grade tensorial dentro de uma caixa ou de um retângulo. É a malha mais precisa por célula e a única que permite
    dizer "a linha 12 é a parede"; em troca, só existe quando o domínio é uma caixa. Um corpo com furo **não** cabe
    aqui, e pedir estruturada para ele é um erro de quem pediu, não do gerador;
``unstructured``
    tetraedros em 3-D (gmsh, sobre a superfície do caso) e triângulos em 2-D (gmsh, sobre o contorno fechado com
    furos). É o que aceita qualquer corpo;
``hybrid``
    tetraedros no interior e prismas nas paredes — a camada-limite que um caso de CFD com parede precisa para não
    resolver o gradiente com três células. O gmsh a gera a partir do STL, e o
    :func:`pinneapple_design.geometry.mesh.generate.generate_mesh` já embala essa chamada: aqui ela é reusada, não
    reescrita.

O que este módulo garante, e é o que a campanha precisa: toda malha sai com as **superfícies nomeadas** do caso
(``boundary_blocks``), com a contagem por tipo e com as métricas de qualidade medidas; e toda malha tem um
identificador de conteúdo (a mesma geometria e o mesmo ``h`` dão a mesma malha), que é o que o cache usa.
"""
from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_data.cae.model import CELL_EDGES, CELL_FACES, CellBlock, Mesh

from .case import CaseDefinition, EdgeMesh, GeometryRejected, MeshSpec, SurfaceMesh

__all__ = [
    "MESH_SCHEMA",
    "SOLVER_NEEDS",
    "build",
    "check_for_solver",
    "convert",
    "decompose_par_dict",
    "mesh_id",
    "partition",
    "refine",
    "solver_needs",
    "structured",
    "unstructured",
]

MESH_SCHEMA = "pinneapple.lpm.mesh/1"

#: o que cada solver aceita, e o que ele **precisa** que exista. Não é catálogo de formatos: é a lista do que faz o
#: caso rodar contra a do que faz o solver recusar depois de uma hora de malha
SOLVER_NEEDS: dict[str, dict[str, Any]] = {
    "openfoam": {"cells": ("tetra", "hexahedron", "wedge", "pyramid", "triangle", "quad"), "dimensions": (2, 3),
                 "patches": True, "note": "poliedros de qualquer tipo; as fronteiras viram patches com nome, e uma "
                                          "malha 2-D precisa do eixo vazio declarado"},
    "calculix": {"cells": ("tetra", "hexahedron", "wedge"), "dimensions": (3,), "patches": True,
                 "note": "abaqus-like: tetraedros C3D4, hexaedros C3D8, cunhas C3D6; contorno por *NSET"},
    "fenics": {"cells": ("triangle", "tetra"), "dimensions": (2, 3), "patches": False,
               "note": "simplices; o contorno é uma MeshFunction, não um grupo nomeado"},
    "generic": {"cells": (), "dimensions": (2, 3), "patches": False, "note": "nenhuma exigência declarada"},
}


def solver_needs(solver: str) -> dict[str, Any]:
    """O que este solver aceita. Um solver desconhecido não é um erro: é um caso sem exigência declarada."""
    return dict(SOLVER_NEEDS.get(str(solver).lower(), SOLVER_NEEDS["generic"]))


def mesh_id(mesh: Mesh) -> str:
    """Identificador de conteúdo de uma malha: pontos e conectividade, mais o tipo de célula."""
    import hashlib

    digest = hashlib.sha256()
    digest.update(np.round(np.asarray(mesh.points, dtype=float), 9).tobytes())
    for block in mesh.blocks:
        digest.update(str(block.type).encode())
        digest.update(np.asarray(block.conn, dtype=np.int64).tobytes())
    for name, block in mesh.boundary_blocks:
        digest.update(str(name).encode())
        digest.update(np.asarray(block.conn, dtype=np.int64).tobytes())
    return digest.hexdigest()[:16]


#: o tipo de elemento de uma face de fronteira, pelo número de nós — o que o ``.npz`` não precisa guardar
_FACE_KIND = {2: "line", 3: "triangle", 4: "quad"}


def save_mesh(path: str | Path, mesh: Mesh) -> str:
    """A malha num ``.npz``: pontos, conectividade por bloco e os nomes das fronteiras.

    ``.npz`` e não ``.msh``: o que a campanha consome é a nuvem de pontos, a conectividade e os nomes das fronteiras —
    e um ``.npz`` carrega os três sem leitor de formato e sem ambiguidade de ordem. O arquivo é gravado de forma
    atômica (``.tmp`` + ``replace``): um processo morto no meio não deixa uma malha pela metade no cache.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # o numpy só respeita o nome se ele terminar em ``.npz`` — um temporário sem a extensão vira ``.tmp.npz`` e o
    # ``replace`` falha com o arquivo escrito ao lado
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        points=np.asarray(mesh.points, float),
        block_types=np.asarray([block.type for block in mesh.blocks], dtype=object),
        block_conn=np.asarray([np.asarray(block.conn, np.int64) for block in mesh.blocks], dtype=object),
        patch_names=np.asarray([name for name, _ in mesh.boundary_blocks], dtype=object),
        patch_conn=np.asarray([np.asarray(block.conn, np.int64) for _, block in mesh.boundary_blocks], dtype=object),
        dim=np.asarray(int(mesh.dim)),
        mesh_id=np.asarray(mesh_id(mesh)),
    )
    temporary.replace(path)
    return mesh_id(mesh)


def load_mesh(path: str | Path) -> Mesh:
    """A malha de volta do ``.npz`` — com os blocos de célula e os ``boundary_blocks`` que o escritor consome."""
    data = np.load(Path(path), allow_pickle=True)
    blocks = [CellBlock(str(kind), np.asarray(conn, np.int64))
              for kind, conn in zip(data["block_types"], data["block_conn"], strict=True)]
    boundary = []
    for name, conn in zip(data["patch_names"], data["patch_conn"], strict=True):
        conn = np.asarray(conn, np.int64)
        if conn.size == 0:
            continue
        width = int(conn.shape[1])
        if width not in _FACE_KIND:
            raise GeometryRejected(f"a fronteira {str(name)!r} do cache tem faces de {width} nós")
        boundary.append((str(name), CellBlock(_FACE_KIND[width], conn)))
    return Mesh(points=np.asarray(data["points"], float), blocks=blocks, boundary_blocks=boundary,
                source={"format": "npz", "path": str(path), "mesh_id": str(data["mesh_id"])})


# -------------------------------------------------------------------------------------------------- construção
def build(case: CaseDefinition, spec: MeshSpec | None = None, *, out_dir: str | Path | None = None) -> Mesh:
    """A malha do caso, no tipo que o ``spec`` pede, com as superfícies do caso nomeadas na saída."""
    case.require()
    spec = spec or case.mesh
    if not 1.0 < float(spec.growth) <= 3.0:
        raise GeometryRejected(f"growth = {spec.growth:g} fora de (1, 3]")
    if spec.kind == "structured":
        mesh = structured(case.geometry, spec)
    elif spec.kind == "hybrid":
        mesh = unstructured(case.geometry, spec, out_dir=out_dir, layers=True)
    elif spec.kind == "unstructured":
        mesh = unstructured(case.geometry, spec, out_dir=out_dir)
    else:
        raise GeometryRejected(f"tipo de malha {spec.kind!r}; use structured, unstructured ou hybrid")
    _name_patches(mesh, case.geometry)
    mesh.source.update({"spec": spec.as_dict(), "case_id": case.case_id(), "mesh_id": mesh_id(mesh)})
    if spec.solver:
        check_for_solver(mesh, spec.solver)
    return mesh


def structured(geometry: SurfaceMesh | EdgeMesh, spec: MeshSpec) -> Mesh:
    """Grade tensorial dentro da caixa (3-D) ou do retângulo (2-D) delimitados pela geometria.

    As células são as mesmas em toda a malha — é isso que a torna estruturada —, e a contagem por direção vem de
    ``h``: ``n = ceil(extensão / h)`` com um mínimo de duas células por direção. Um corpo que não é uma caixa é
    recusado com o nome do que ele é, porque a alternativa (recortar células) deixa de ser estruturada no primeiro
    recorte.
    """
    lo = geometry.vertices.min(axis=0)
    hi = geometry.vertices.max(axis=0)
    extent = hi - lo
    if geometry.dim == 3:
        if not _is_box_like(geometry):
            raise GeometryRejected("malha estruturada precisa de uma caixa alinhada aos eixos; este corpo tem "
                                   f"{len(geometry.patch_components())} superfícies — use unstructured")
        n = np.maximum(2, np.ceil(extent / float(spec.h_m)).astype(int))
        points, hexes = _grid_3d(lo, hi, n)
        mesh = Mesh(points=points, blocks=[CellBlock("hexahedron", hexes)])
    elif isinstance(geometry, EdgeMesh):
        if not _is_rectangle_like(geometry):
            raise GeometryRejected("malha estruturada 2-D precisa de um retângulo alinhado aos eixos; este contorno "
                                   f"tem {len(geometry.patch_components())} trechos — use unstructured")
        n = np.maximum(2, np.ceil(extent[:2] / float(spec.h_m)).astype(int))
        points, quads = _grid_2d(lo[:2], hi[:2], n)
        mesh = Mesh(points=points, blocks=[CellBlock("quad", quads)])
    else:
        raise GeometryRejected("uma superfície 3-D não vira malha 2-D: geometria e spec discordam da dimensão")
    mesh.source.update({"generator": "structured", "kind": "structured", "h_m": float(spec.h_m)})
    return mesh


def unstructured(geometry: SurfaceMesh | EdgeMesh, spec: MeshSpec, *, out_dir: str | Path | None = None,
                 layers: bool = False) -> Mesh:
    """Malha de simplexos por gmsh: tetraedros em 3-D (com prismas de parede, em ``layers``) ou triângulos em 2-D."""
    try:
        import gmsh  # noqa: F401 - a presença é o que se testa
    except ImportError as exc:                                     # pragma: no cover - ambiente sem gmsh
        raise GeometryRejected("gerar malha não estruturada precisa do gmsh instalado") from exc
    if isinstance(geometry, EdgeMesh):
        if layers:
            raise GeometryRejected("camada-limite prismática é 3-D; em 2-D a camada é anisotrópica e não é gerada "
                                   "aqui")
        return _mesh_2d(geometry, spec)
    return _mesh_3d(geometry, spec, layers=layers)


def _mesh_2d(geometry: EdgeMesh, spec: MeshSpec) -> Mesh:
    """gmsh sobre o contorno fechado, com os furos como laços internos."""
    import gmsh

    loops = _ordered_loops(geometry)
    if not loops:
        raise GeometryRejected("o contorno 2-D não forma laço fechado")
    if len(loops) > 1:
        # o maior laço é o contorno externo; os outros são furos. Um furo maior que o contorno é um erro de CAD
        areas = [abs(_polygon_area(geometry.vertices[np.asarray(loop), :2])) for loop in loops]
        order = np.argsort(areas)[::-1]
        loops = [loops[i] for i in order]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("lpm_2d")
        points = {}
        for index, xyz in enumerate(geometry.vertices):
            points[index] = gmsh.model.occ.addPoint(float(xyz[0]), float(xyz[1]), 0.0, float(spec.h_m))
        edge_tags: dict[tuple[int, int], int] = {}
        for a, b in np.asarray(geometry.segments, dtype=int):
            edge_tags[(int(a), int(b))] = gmsh.model.occ.addLine(points[int(a)], points[int(b)])
        curve_loops = []
        for loop in loops:
            tags = []
            for i in range(len(loop)):
                a, b = int(loop[i]), int(loop[(i + 1) % len(loop)])
                tags.append(edge_tags.get((a, b)) or edge_tags[(b, a)])
            curve_loops.append(gmsh.model.occ.addCurveLoop(tags))
        gmsh.model.occ.addPlaneSurface(curve_loops)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)
        points_array, triangles = _gmsh_elements(2)
        return Mesh(points=points_array, blocks=[CellBlock("triangle", triangles)],
                    source={"generator": "gmsh", "kind": "unstructured", "h_m": float(spec.h_m)})
    finally:
        gmsh.finalize()


def _mesh_3d(geometry: SurfaceMesh, spec: MeshSpec, *, layers: bool = False) -> Mesh:
    """A malha de volume a partir da superfície, pelo ``generate_mesh`` que já existe no repositório.

    Reusa :mod:`pinneapple_design.geometry.mesh.generate` de propósito: é ele que escreve o STL temporário, monta o
    *surface loop* e o volume no gmsh, recusa malha aberta e devolve a qualidade por elemento. Reescrever isso aqui
    seria reescrever a parte testada do repositório — e o que este módulo acrescenta é outro: os nomes das superfícies
    na saída e a malha no formato que o resto da campanha consome.
    """
    from pinneapple_design.geometry.mesh.generate import generate_mesh

    stats = geometry.edge_statistics()
    if not stats["watertight"]:
        raise GeometryRejected(f"malha de volume precisa de superfície fechada; esta tem "
                               f"{stats['boundary_edges']} aresta(s) de borda")
    layer = None
    if layers:
        declared = dict(spec.boundary_layer or {})
        first = declared.pop("first_layer_m", None) or max(float(spec.h_m) * 0.2, 1e-9)
        layer = {"first_layer": float(first), "n_layers": int(declared.pop("n_layers", 3)),
                 "growth": float(declared.pop("growth", spec.growth))}
        layer.update(declared)
    with tempfile.TemporaryDirectory() as tmp:
        import meshio

        stl = Path(tmp) / "surface.stl"
        meshio.write(str(stl), meshio.Mesh(np.asarray(geometry.vertices, float),
                                           [("triangle", np.asarray(geometry.triangles, np.int64))]))
        out = generate_mesh(str(stl), h=float(spec.h_m), boundary_layer=layer,
                            refine=[dict(ball) for ball in spec.refinements], out_dir=tmp)
        data = meshio.read(out["files"]["msh"])
    points = np.asarray(data.points, dtype=float)
    blocks = [CellBlock(block.type, np.asarray(block.data, dtype=np.int64)) for block in data.cells
              if block.type in ("tetra", "hexahedron", "wedge", "pyramid")]
    if not blocks:
        raise GeometryRejected("a malha de volume não devolveu células 3-D")
    mesh = Mesh(points=points, blocks=blocks)
    mesh.source.update({"generator": "gmsh", "kind": "hybrid" if layers else "unstructured",
                        "h_m": float(spec.h_m), "boundary_layer": layer,
                        "quality": {k: out.get(k) for k in ("sicn_min", "gamma_min", "aspect_ratio_max")}})
    return mesh


def _gmsh_ball(gmsh, ball: dict[str, Any]) -> None:
    """Um refino local: o gmsh não tem "esfera de tamanho", tem um campo de malha em forma de bola."""
    centre = ball.get("center")
    radius = ball.get("radius")
    size = ball.get("h")
    if centre is None or radius is None or size is None:
        raise GeometryRejected(f"refino mal declarado: {ball!r} (center, radius e h)")
    tag = gmsh.model.mesh.field.add("Ball")
    gmsh.model.mesh.field.setNumber(tag, "XCenter", float(centre[0]))
    gmsh.model.mesh.field.setNumber(tag, "YCenter", float(centre[1]))
    gmsh.model.mesh.field.setNumber(tag, "ZCenter", float(centre[2]) if len(centre) > 2 else 0.0)
    gmsh.model.mesh.field.setNumber(tag, "Radius", float(radius))
    gmsh.model.mesh.field.setNumber(tag, "Thickness", float(radius))
    gmsh.model.mesh.field.setNumber(tag, "VIn", float(size))
    gmsh.model.mesh.field.setNumber(tag, "VOut", float(size) * 2.0)
    gmsh.model.mesh.field.setAsBackgroundMesh(tag)
    for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(option, 0)


def _gmsh_elements(dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Os nós e as células de dimensão ``dimension`` (2 ou 3) da malha que o gmsh acabou de gerar.

    O gmsh identifica o tipo do elemento por um número, e uma malha híbrida devolve mais de um tipo na mesma chamada;
    o que sai daqui é o tipo **dominante**, porque uma malha com tetraedros e prismas é um caso que o ``hybrid``
    trata, e misturar os dois numa ``CellBlock`` só faria o consumidor separá-los de novo.
    """
    import gmsh

    node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    points = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    index = {int(tag): row for row, tag in enumerate(node_tags)}
    kinds = {2: ("triangle", 3), 3: ("quad", 4), 4: ("tetra", 4), 5: ("hexahedron", 8), 6: ("wedge", 6),
             7: ("pyramid", 5)}
    found: dict[str, list[np.ndarray]] = {}
    types, _, node_lists = gmsh.model.mesh.getElements(dimension)
    for kind, nodes in zip(types, node_lists, strict=True):
        kind = int(kind)
        if kind not in kinds:
            continue
        name, size = kinds[kind]
        block = np.asarray(nodes, dtype=np.int64).reshape(-1, size)
        found.setdefault(name, []).append(np.vectorize(index.__getitem__, otypes=[np.int64])(block))
    if not found:
        raise GeometryRejected(f"o gmsh não gerou células de dimensão {dimension}")
    name = max(found, key=lambda key: sum(len(block) for block in found[key]))
    return points, np.vstack(found[name])


# ------------------------------------------------------------------------------------------------ utilidades
def _grid_3d(lo: np.ndarray, hi: np.ndarray, n: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    nx, ny, nz = (int(v) for v in n)
    x = np.linspace(lo[0], hi[0], nx + 1)
    y = np.linspace(lo[1], hi[1], ny + 1)
    z = np.linspace(lo[2], hi[2], nz + 1)
    grid = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)
    index = np.arange(points.shape[0]).reshape(nx + 1, ny + 1, nz + 1)
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    # a ordem dos cantos é a do VTK para hexaedros: (0,0,0), (1,0,0), (1,1,0), (0,1,0), e os quatro de cima
    corners = np.stack([index[i, j, k], index[i + 1, j, k], index[i + 1, j + 1, k], index[i, j + 1, k],
                        index[i, j, k + 1], index[i + 1, j, k + 1], index[i + 1, j + 1, k + 1],
                        index[i, j + 1, k + 1]], axis=-1)
    return points, corners.reshape(-1, 8)


def _grid_2d(lo: np.ndarray, hi: np.ndarray, n: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    nx, ny = (int(v) for v in n)
    x = np.linspace(lo[0], hi[0], nx + 1)
    y = np.linspace(lo[1], hi[1], ny + 1)
    grid = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    points = np.concatenate([grid, np.zeros((len(grid), 1))], axis=1)
    index = np.arange(points.shape[0]).reshape(nx + 1, ny + 1)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    quads = np.stack([index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]], axis=-1)
    return points, quads.reshape(-1, 4)


def _is_box_like(geometry: SurfaceMesh, tolerance: float = 1e-6) -> bool:
    patches = geometry.patch_components()
    if len(patches) != 6:
        return False
    # uma caixa tem seis faces planas, cada uma num dos seis planos coordenados do seu paralelepípedo
    lo, hi = geometry.vertices.min(axis=0), geometry.vertices.max(axis=0)
    for block in patches:
        points = geometry.vertices[np.unique(np.asarray(geometry.triangles)[block])]
        if np.ptp(points, axis=0).max() <= tolerance:
            continue
        for axis in range(3):
            if np.all(np.abs(points[:, axis] - lo[axis]) <= tolerance) or \
                    np.all(np.abs(points[:, axis] - hi[axis]) <= tolerance):
                break
        else:
            return False
    return True


def _is_rectangle_like(geometry: EdgeMesh, tolerance: float = 1e-6) -> bool:
    return len(geometry.segments) == 4 and len(geometry.loops()) == 1


def _ordered_loops(geometry: EdgeMesh) -> list[list[int]]:
    """Os laços do contorno na ordem dos vértices: é o que o ``addCurveLoop`` do gmsh exige."""
    adjacency: dict[int, list[int]] = {}
    for a, b in np.asarray(geometry.segments, dtype=int):
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    loops, visited = [], set()
    for start in adjacency:
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        current, previous = start, None
        while True:
            choices = [v for v in adjacency[current] if v != previous]
            if not choices:
                break
            step = choices[0]
            if step == start:
                break
            if step in visited:
                break
            loop.append(step)
            visited.add(step)
            previous, current = current, step
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _polygon_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# ---------------------------------------------------------------------------------------------- superfícies
def _boundary_faces(mesh: Mesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """As faces (3-D) ou arestas (2-D) que pertencem a **uma** célula só, agrupadas pela quantidade de nós.

    Uma malha híbrida tem faces de três e de quatro nós ao mesmo tempo (o tetraedro dá triângulos, a cunha dá
    triângulos *e* quadriláteros), e uma matriz única não as comporta. O agrupamento por aridade é o que permite
    tratar as duas sem inventar um nó repetido.
    """
    faces: list[np.ndarray] = []
    owner: list[np.ndarray] = []
    start = 0
    for block in mesh.blocks:
        kind = block.linear
        conn = np.asarray(block.corners, dtype=np.int64)
        if kind in CELL_FACES:
            for face in CELL_FACES[kind]:
                faces.append(conn[:, face])
                owner.append(np.arange(len(conn)) + start)
        elif kind in CELL_EDGES:
            for edge in CELL_EDGES[kind]:
                faces.append(conn[:, edge])
                owner.append(np.arange(len(conn)) + start)
        else:
            raise GeometryRejected(f"tipo de célula {kind!r} sem tabela de faces")
        start += len(conn)
    if not faces:
        return []
    by_arity: dict[int, list[np.ndarray]] = {}
    owner_by_arity: dict[int, list[np.ndarray]] = {}
    for face, cells in zip(faces, owner, strict=True):
        by_arity.setdefault(face.shape[1], []).append(face)
        owner_by_arity.setdefault(face.shape[1], []).append(cells)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for arity, group in by_arity.items():
        all_faces = np.vstack(group)
        all_owner = np.concatenate(owner_by_arity[arity])
        key = np.sort(all_faces, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        boundary = counts[inverse.ravel()] == 1
        if boundary.any():
            out.append((all_faces[boundary], all_owner[boundary]))
    return out


def _name_patches(mesh: Mesh, geometry: SurfaceMesh | EdgeMesh) -> None:
    """Dá nome às fronteiras da malha pela superfície do caso mais próxima — o que o solver vai chamar de *patch*.

    A malha não carrega os nomes de origem (o gmsh gerou a partir de um STL, que não os tem), mas cada face de
    fronteira está **sobre** uma das superfícies do caso: a mais próxima dela é a dona. A distância é ponto a
    **triângulo** (ou ponto a segmento, em 2-D), não a centroide: numa caixa, as faces de fronteira perto da quina
    ficam a uma distância parecida dos centroides de duas superfícies vizinhas, e a atribuição por centroide mandava
    metade da tampa para a lateral — 192 faces na entrada onde havia 96.
    """
    groups = _boundary_faces(mesh)
    if not groups or not len(mesh.points):
        return
    names = geometry.names()
    types = {2: "line", 3: "triangle", 4: "quad"}
    mesh.boundary_blocks = []
    report: dict[str, int] = {}
    for faces, _owner in groups:
        centroids = mesh.points[faces].mean(axis=1)
        distance = np.full((len(centroids), len(names)), np.inf)
        for column, name in enumerate(names):
            index = geometry.faces_of(name)
            if not len(index):
                continue
            distance[:, column] = _distance_to_patch(geometry, index, centroids)
        nearest = np.argmin(distance, axis=1)
        kind = types.get(faces.shape[1], "triangle")
        for column, name in enumerate(names):
            selected = faces[nearest == column]
            if len(selected):
                mesh.boundary_blocks.append((name, CellBlock(kind, np.asarray(selected, dtype=np.int64))))
                report[name] = report.get(name, 0) + int(len(selected))
    mesh.source["patches"] = report
    mesh.source["patch_assign_distance_max"] = round(float(distance.min(axis=1).max()), 12)


def _distance_to_patch(geometry: SurfaceMesh | EdgeMesh, index: np.ndarray, points: np.ndarray) -> np.ndarray:
    """A menor distância de cada ponto à superfície formada pelas faces ``index`` — em blocos, para não explodir."""
    out = np.full(len(points), np.inf)
    for start in range(0, len(points), 256):
        block = points[start: start + 256]
        if isinstance(geometry, SurfaceMesh):
            triangles = geometry.vertices[geometry.triangles[index]]          # (F, 3, 3)
            out[start: start + 256] = _point_triangle_distance(block, triangles)
        else:
            segments = geometry.vertices[geometry.segments[index]]             # (F, 2, 3)
            out[start: start + 256] = _point_segment_distance(block, segments)
    return out


def _point_triangle_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Distância de cada ponto ao triângulo mais próximo do conjunto.

    O algoritmo é o de Ericson (``Real-Time Collision Detection``, 5.1.5): projeta o ponto nas regiões do triângulo e
    fica com a distância da região em que ele caiu. É o que evita a resposta errada do plano infinito — um ponto acima
    do meio de uma parede dista 0 da *reta* da aresta e metros do *segmento*, e a atribuição de patch precisa da
    segunda.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    out = np.full(len(points), np.inf)
    for i, point in enumerate(points):
        ap = point - a
        d1 = np.einsum("ij,ij->i", ab, ap)
        d2 = np.einsum("ij,ij->i", ac, ap)
        bp = point - b
        d3 = np.einsum("ij,ij->i", ab, bp)
        d4 = np.einsum("ij,ij->i", ac, bp)
        cp = point - c
        d5 = np.einsum("ij,ij->i", ab, cp)
        d6 = np.einsum("ij,ij->i", ac, cp)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        denom = va + vb + vc
        denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
        v = vb / denom
        w = vc / denom
        closest = a + ab * v[:, None] + ac * w[:, None]
        inside = (va >= 0) & (vb >= 0) & (vc >= 0)
        # fora dele, a resposta é a distância ao segmento mais próximo dos três
        edge_bc = _segment_distance(point, b, c)
        edge_ac = _segment_distance(point, a, c)
        edge_ab = _segment_distance(point, a, b)
        boundary = np.minimum(np.minimum(edge_ab, edge_ac), edge_bc)
        distance_inside = np.linalg.norm(closest - point, axis=1)
        out[i] = float(np.min(np.where(inside, distance_inside, boundary)))
    return out


def _segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distância de um ponto aos segmentos ``a→b`` (vetorizado sobre os segmentos)."""
    ab = b - a
    length2 = np.einsum("ij,ij->i", ab, ab)
    t = np.einsum("ij,ij->i", point - a, ab) / np.maximum(length2, 1e-300)
    t = np.clip(t, 0.0, 1.0)
    projection = a + ab * t[:, None]
    return np.linalg.norm(projection - point, axis=1)


def _point_segment_distance(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    out = np.full(len(points), np.inf)
    for i, point in enumerate(points):
        out[i] = float(_segment_distance(point, segments[:, 0], segments[:, 1]).min())
    return out


# ------------------------------------------------------------------------------------------------- conversão
def convert(mesh: Mesh, path: str | Path, *, fmt: str | None = None) -> Path:
    """Grava a malha num formato de troca (``msh``, ``vtu``, ``stl``, ``obj``): o que se manda a quem não abre o caso."""
    try:
        import meshio
    except ImportError as exc:                                     # pragma: no cover - ambiente sem meshio
        raise GeometryRejected("converter malha precisa do meshio instalado") from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = [(block.type, np.asarray(block.conn, dtype=np.int64)) for block in mesh.blocks]
    if path.suffix.lower() in (".stl", ".obj"):
        boundary = _boundary_faces(mesh)
        triangles = [face for face, _ in boundary if face.shape[1] == 3]
        if not triangles:
            raise GeometryRejected("a malha não tem fronteira triangular para exportar como STL/OBJ")
        cells = [("triangle", np.vstack(triangles))]
    meshio.write(str(path), meshio.Mesh(np.asarray(mesh.points, float), cells))
    return path


# ------------------------------------------------------------------------------------------------- refino
def refine(case: CaseDefinition, factor: float = 2.0, *, level: int = 0) -> tuple[Mesh, MeshSpec]:
    """A mesma geometria com ``h / factor`` na malha: o nível seguinte de um estudo de independência de malha."""
    if factor <= 1.0:
        raise GeometryRejected(f"refinar com factor = {factor:g} não refina nada")
    spec = case.mesh
    refined = MeshSpec(kind=spec.kind, h_m=float(spec.h_m) / float(factor), growth=spec.growth,
                       boundary_layer={k: (float(v) / float(factor) if k == "first_layer_m" else v)
                                       for k, v in (spec.boundary_layer or {}).items()},
                       refinements=spec.refinements, partitions=spec.partitions, solver=spec.solver)
    mesh = build(case, refined)
    mesh.source.update({"refinement_level": int(level), "parent_h_m": float(spec.h_m), "factor": float(factor)})
    return mesh, refined


# --------------------------------------------------------------------------------------------- particionamento
def partition(mesh: Mesh, n: int, *, method: str = "rcb") -> dict[str, Any]:
    """Divide as células em ``n`` partes por bisseção recursiva de coordenadas, e mede o balanceamento.

    O particionamento existe para o solver rodar em paralelo, e o que importa nele é o **balanço** (nenhuma parte com
    o dobro das células de outra) e a **interface** (quantos nós são compartilhados entre partes, porque cada um
    deles é uma mensagem a cada iteração). O RCB é mais grosseiro que o METIS — não olha o grafo de vizinhança, só as
    coordenadas —, e é escolha declarada: ele é determinístico, não precisa de dependência e dá o balanço em O(n log
    n). Para a contagem de partes de uma rodada local, é o que basta; o METIS fica para a escala de 2027.
    """
    if method != "rcb":
        raise GeometryRejected(f"particionamento {method!r}; o único implementado é 'rcb'")
    if n < 1:
        raise GeometryRejected(f"n = {n} não é um número de partes")
    if n > mesh.n_cells:
        raise GeometryRejected(f"{n} partes para {mesh.n_cells} células: cada parte ficaria vazia")
    owner = _cell_nodes(mesh)
    centroids = np.vstack([mesh.points[np.asarray(block.corners)].mean(axis=1) for block in mesh.blocks])
    labels = np.zeros(len(centroids), dtype=int)
    _bisect(centroids, labels, np.arange(len(centroids)), n)
    counts = np.bincount(labels, minlength=n)
    nonempty = counts[counts > 0]
    balance = float(nonempty.max() / max(nonempty.min(), 1)) if len(nonempty) else float("inf")
    parts_of_node: dict[int, set[int]] = {}
    for cell, part in enumerate(labels):
        for node in owner[cell].tolist():
            parts_of_node.setdefault(int(node), set()).add(int(part))
    interface = sum(1 for parts in parts_of_node.values() if len(parts) > 1)
    return {"parts": int(n), "counts": counts.tolist(), "balance": round(balance, 4), "method": method,
            "labels": labels, "interface_nodes": int(interface), "empty_parts": int((counts == 0).sum())}


def _cell_nodes(mesh: Mesh) -> list[np.ndarray]:
    out = []
    for block in mesh.blocks:
        conn = np.asarray(block.corners, dtype=np.int64)
        out.extend(conn)
    return out


def _bisect(centroids: np.ndarray, labels: np.ndarray, index: np.ndarray, n: int, *, offset: int = 0) -> None:
    """Bisseção recursiva: divide as **células** na proporção das partes, não as partes no número de células.

    O corte é ``len(index) * left / n`` e não ``len(index) // 2``: a segunda forma dá uma célula para uma parte e as
    outras todas para a última sempre que a recursão desce com poucas células — foi o que fez um cilindro de 479
    células sair com a partição [1, 1, 1, 476].
    """
    if n <= 1 or len(index) <= 1:
        labels[index] = offset
        return
    values = centroids[index]
    axis = int(np.argmax(np.ptp(values, axis=0)))
    order = index[np.argsort(values[:, axis], kind="stable")]
    left_parts = n // 2
    cut = int(round(len(index) * left_parts / n))
    cut = min(max(cut, 1), len(index) - 1)
    _bisect(centroids, labels, order[:cut], left_parts, offset=offset)
    _bisect(centroids, labels, order[cut:], n - left_parts, offset=offset + left_parts)


def decompose_par_dict(n: int, *, method: str = "scotch") -> str:
    """O ``decomposeParDict`` do OpenFOAM: o texto que traduz a partição para o solver."""
    if n < 1:
        raise GeometryRejected(f"n = {n} não é um número de partes")
    return ("/*--------------------------------*- C++ -*----------------------------------*\\\n"
            "| =========                 |                                                 |\n"
            "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n"
            "|  \\\\    /   O peration     | Version:  v2606                                 |\n"
            "|   \\\\  /    A nd           | Website:  www.openfoam.com                      |\n"
            "|    \\\\/     M anipulation  |                                                 |\n"
            "\\*---------------------------------------------------------------------------*/\n"
            "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n"
            "    object      decomposeParDict;\n}\n\n"
            f"numberOfSubdomains {int(n)};\n\n"
            f"method          {method};\n\n"
            "simpleCoeffs\n{\n    n           (1 1 1);\n    delta       0.001;\n}\n\n"
            "hierarchicalCoeffs\n{\n    n           (1 1 1);\n    delta       0.001;\n    order       xyz;\n}\n\n"
            "// ************************************************************************* //\n")


# ------------------------------------------------------------------------------------------- exigência do solver
def check_for_solver(mesh: Mesh, solver: str) -> dict[str, Any]:
    """A malha serve a este solver? Devolve o veredito com as razões, em vez de deixar o solver reclamar depois."""
    needs = solver_needs(solver)
    kinds = {block.linear for block in mesh.blocks}
    reasons: list[str] = []
    if needs["dimensions"] and mesh.dim not in needs["dimensions"]:
        reasons.append(f"{solver} trabalha em {needs['dimensions']}-D; esta malha é {mesh.dim}-D")
    if needs["cells"]:
        unsupported = sorted(kinds - set(needs["cells"]))
        if unsupported:
            reasons.append(f"{solver} não aceita {', '.join(unsupported)}")
    if needs["patches"] and not mesh.boundary_blocks:
        reasons.append(f"{solver} precisa das fronteiras nomeadas, e a malha não tem nenhuma")
    report = {"solver": solver, "ok": not reasons, "reasons": reasons, "cells": sorted(kinds), "dim": int(mesh.dim),
              "patches": [name for name, _ in mesh.boundary_blocks], "need": needs["note"]}
    mesh.source["solver_check"] = report
    return report
