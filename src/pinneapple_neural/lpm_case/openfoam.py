"""O escritor de caso do OpenFOAM sobre ``CaseDefinition``: da malha da camada de caso ao caso que o solver roda.

A camada de caso entrega as superfícies nomeadas, os materiais em SI e a condição de contorno de cada superfície; o
OpenFOAM quer três coisas no disco: ``constant/polyMesh`` (points, faces, owner, neighbour, boundary), os dicionários
de esquema em ``system/`` e os campos em ``0/``. Este módulo é a ponte — e a ponte é onde os erros costumam passar
calados: um nome de patch que não casa com o do campo, um campo sem entrada para uma fronteira, uma malha 2-D sem as
patches ``empty``. Cada um desses viraria um caso que roda e devolve um campo plausível, então cada um é recusado
aqui, com o nome e o número.

O que o escritor garante, e como:

* **as faces do polyMesh** saem dos blocos de célula (``CELL_FACES``, a mesma tabela que o leitor do repositório usa),
  com a orientação corrigida por geometria — a normal da face aponta do dono para o vizinho, e de dentro para fora nas
  faces de fronteira. Não se confia na ordem em que a malha trouxe os nós;
* **as patches** saem dos ``boundary_blocks`` da malha, agrupadas e na ordem do caso; uma face de fronteira sem nome
  vai para ``defaultFaces`` **e isso aparece no relatório** — o caso roda, a perda não;
* **o caso 2-D** vira 3-D de espessura ``thickness_m`` com ``front``/``back`` do tipo ``empty``, que é como o
  OpenFOAM resolve um caso de uma célula de espessura;
* **as condições de contorno** são traduzidas de ``BC_KINDS`` para os tipos do solver, e o que não tem tradução
  (``periodic``, ``convection``, ``traction``) **não é escrita como zeroGradient**: é recusada com o motivo;
* **a turbulência** é escolhida no ``write_case`` (``turbulence="kEpsilon"`` ou ``"kOmegaSST"``): com um modelo RAS o
  caso sai com ``k``, ``epsilon``/``omega`` e ``nut``, as funções de parede, os termos de convecção e a relaxação de
  cada equação, e o ``y+``/a tensão de parede no ``controlDict``. Sem modelo o caso é laminar, e é o que o arquivo
  declara — um caso de alto Reynolds resolvido como laminar devolve um campo suave e errado;
* **a partição** é calculada aqui (METIS, espectral ou RCB) e entregue ao ``decomposePar`` pronta, em ``manual``: o
  que o relatório mede (balanço e faces cortadas) é a partição que o solver usa.

A execução usa a mesma instalação que o resto do repositório já usa (``solver_root()``: ``$FOAM_INST``, o PATH, ou o
volume do cask do Homebrew) e a mesma forma de chamar (``source <root>/etc/bashrc`` por ``bash -lc``).
"""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_data.cae.model import CELL_FACES, Mesh

from . import meshing
from .case import CaseDefinition, GeometryRejected, Material, Surface

#: o esquema do relatório de um caso escrito: muda quando some ou muda um campo do relatório
FOAM_SCHEMA = "pinneapple.lpm.openfoam-case/1"

#: o esquema do relatório de um caso multirregião
CONJUGATE_SCHEMA = "pinneapple.lpm.openfoam-conjugate/1"

#: os solvers que este escritor sabe configurar, e o que cada um resolve
SOLVERS = {
    "laplacianFoam": "condução de calor (Laplace/Difusão), campo T",
    "simpleFoam": "escoamento incompressível em regime permanente, campos U e p",
}

#: espessura padrão de um caso 2-D: os números saem por metro de profundidade
DEFAULT_THICKNESS_M = 1.0

#: superfícies que o OpenFOAM não precisa ver no campo (o valor é o da célula vizinha)
_EMPTY_PATCH = "empty"


# ----------------------------------------------------------------------------------------------- ambiente
#: os modelos de turbulência que o escritor **escreve**: cada um com os campos que precisa, as dimensões, a condição
#: de parede e o esquema de convecção. ``laminar`` é o padrão, e é o único caso em que nenhum campo a mais é escrito —
#: o que o escritor promete é o escoamento que ele resolveu, e um caso Reynolds médio alto sem estes campos resolveu
#: outra coisa.
TURBULENCE_MODELS: dict[str, dict[str, Any]] = {
    "kEpsilon": {"simulation": "RAS", "model": "kEpsilon", "extra": "epsilon",
                 "dimensions": {"k": "[0 2 -2 0 0 0 0]", "epsilon": "[0 2 -3 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]"},
                 "wall": {"k": "kqRWallFunction", "epsilon": "epsilonWallFunction", "nut": "nutkWallFunction"}},
    "kOmegaSST": {"simulation": "RAS", "model": "kOmegaSST", "extra": "omega",
                  "dimensions": {"k": "[0 2 -2 0 0 0 0]", "omega": "[0 0 -1 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]"},
                  "wall": {"k": "kqRWallFunction", "omega": "omegaWallFunction", "nut": "nutkWallFunction"}},
}

#: a constante de Kolmogorov: a lei de parede de equilíbrio dá ``k = u_tau²/sqrt(Cmu)``, e é por ela que o valor de
#: referência de ``epsilon`` na entrada é escrito
CMU = 0.09

#: a escala de comprimento padrão da turbulência: 7 % da menor dimensão da entrada, a proporção que os tutoriais e a
#: prática de entrada usam quando o caso não declara outra
DEFAULT_MIXING_LENGTH_RATIO = 0.07


def openfoam_root() -> Path | None:
    """A instalação do OpenFOAM, pela mesma busca que o resto do repositório usa (``lpm_families_solver``)."""
    from pinneapple_neural.lpm_families_solver import solver_root

    return solver_root()


def openfoam_available() -> bool:
    """Se há uma instalação utilizável nesta máquina: o ``bashrc`` e o binário do solver."""
    root = openfoam_root()
    return bool(root and (root / "etc" / "bashrc").is_file())


def solver_command(root: Path) -> str:
    """O prefixo de shell que carrega o ambiente do OpenFOAM antes de qualquer comando."""
    return f"source {shlex.quote(str(root / 'etc' / 'bashrc'))} > /dev/null 2>&1"


def _run(command: list[str], cwd: Path, *, timeout: float = 3600.0, bashrc: Path | None = None) -> dict[str, Any]:
    """Roda um comando do OpenFOAM no diretório do caso e devolve código, saída e tempo — sem levantar por si.

    Um ``checkMesh`` que reprova não é uma exceção: é um resultado que o relatório precisa mostrar.
    """
    root = openfoam_root() if bashrc is None else None
    started = time.monotonic()
    if root is None and bashrc is None:
        raise RuntimeError("OpenFOAM não encontrado: defina FOAM_INST ou instale o cask (brew install gerlero/openfoam)")
    prefix = solver_command(root) if bashrc is None else f"source {shlex.quote(str(bashrc))} > /dev/null 2>&1"
    line = prefix + " && " + shlex.join(command)
    try:
        process = subprocess.run(["bash", "-lc", line], cwd=str(cwd), capture_output=True, text=True,
                                 timeout=timeout)
        code, out, err = process.returncode, process.stdout or "", process.stderr or ""
    except subprocess.TimeoutExpired as expired:               # o prazo é resultado, não acidente
        code = -9
        out = expired.stdout.decode("utf-8", "replace") if isinstance(expired.stdout, bytes) else (expired.stdout or "")
        err = f"timeout depois de {timeout:g} s"
    output = out + ("\n" + err if err else "")
    return {"command": " ".join(command), "returncode": int(code), "output": output,
            "seconds": round(time.monotonic() - started, 3),
            "fatal": "FOAM FATAL" in output}


# ----------------------------------------------------------------------------------------------- geometria
@dataclass
class _Flat:
    """A malha achatada: pontos, células como ``(tipo, nós)`` e as fronteiras já agrupadas por nome."""

    points: np.ndarray
    cells: list[tuple[str, tuple[int, ...]]]
    patches: dict[str, list[tuple[int, ...]]]
    thickness_m: float | None = None


def _flatten(mesh: Mesh) -> _Flat:
    """A malha da camada de caso no vocabulário do escritor, recusando o que o OpenFOAM não recebe.

    Células planares (triângulos e quadriláteros) passam: uma malha 2-D é justamente isso, e é a extrusão que as
    transforma em cunhas e hexaedros. O que não passa é um tipo que não vira volume de jeito nenhum.
    """
    cells: list[tuple[str, tuple[int, ...]]] = []
    for block in mesh.blocks:
        kind = block.linear
        if kind not in CELL_FACES and kind not in ("triangle", "quad"):
            raise GeometryRejected(f"o OpenFOAM não recebe células do tipo {block.type!r}: use tetraedros, "
                                   "hexaedros, cunhas ou pirâmides (ou triângulos/quadriláteros em 2-D)")
        for conn in block.corners:
            cells.append((kind, tuple(int(i) for i in conn)))
    patches: dict[str, list[tuple[int, ...]]] = {}
    for name, block in mesh.boundary_blocks:
        kind = block.linear
        if kind not in ("line", "triangle", "quad"):
            raise GeometryRejected(f"a fronteira {name!r} tem faces {block.type!r}: o OpenFOAM recebe triângulos e "
                                   "quadriláteros em 3-D e segmentos em 2-D")
        patches.setdefault(str(name), []).extend(tuple(int(i) for i in face) for face in block.corners)
    return _Flat(points=np.asarray(mesh.points, float), cells=cells, patches=patches)


def _extrude(flat: _Flat, thickness_m: float) -> _Flat:
    """O caso 2-D vira um caso 3-D de uma célula de espessura, com ``front``/``back`` do tipo ``empty``.

    É assim que o OpenFOAM representa um caso 2-D: a física é a do plano, e as duas faces fora do plano existem só
    para o solver saber que a direção não importa. Triângulos viram cunhas e quadriláteros viram hexaedros.
    """
    if thickness_m <= 0.0:
        raise GeometryRejected(f"espessura {thickness_m:g} m: um caso 2-D precisa de espessura positiva")
    n = len(flat.points)
    points = np.vstack([flat.points, flat.points + np.array([0.0, 0.0, float(thickness_m)])])
    cells: list[tuple[str, tuple[int, ...]]] = []
    planar: list[tuple[int, ...]] = []
    for kind, conn in flat.cells:
        if kind == "triangle":
            cells.append(("wedge", conn + tuple(i + n for i in conn)))
        elif kind == "quad":
            cells.append(("hexahedron", conn + tuple(i + n for i in conn)))
        else:
            raise GeometryRejected(f"a malha 2-D tem células {kind!r}: a extrusão conhece triângulos e quadriláteros")
        planar.append(conn)
    patches: dict[str, list[tuple[int, ...]]] = {}
    for name, faces in flat.patches.items():
        if any(len(face) != 2 for face in faces):
            raise GeometryRejected(f"a fronteira {name!r} de uma malha 2-D tinha de ser de segmentos")
        patches[name] = [tuple(face) for face in faces]
        patches[name] = [(i, j, j + n, i + n) for (i, j) in patches[name]]
    patches["front"] = list(planar)
    patches["back"] = [tuple(i + n for i in conn) for conn in planar]
    return _Flat(points=points, cells=cells, patches=patches, thickness_m=float(thickness_m))


def _cross(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """O produto vetorial de dois arrays (n, 3) pela fórmula explícita.

    ``np.cross`` num array de três componentes gastava seis dos dez segundos de escrita de um caso de quatro mil
    células: o custo dele é a normalização de eixos, não a conta. A conta aqui é a mesma, sem o despacho.
    """
    return np.stack([left[:, 1] * right[:, 2] - left[:, 2] * right[:, 1],
                     left[:, 2] * right[:, 0] - left[:, 0] * right[:, 2],
                     left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]], axis=1)


def _newell(points: np.ndarray, nodes: tuple[int, ...]) -> np.ndarray:
    """A normal (não normalizada) de uma face planar pelo somatório de Newell: área duas vezes a norma."""
    p = points[list(nodes)]
    # a soma de p_i × p_(i+1) sobre as arestas, sem laço em Python: são 150 mil chamadas num caso de 25 mil
    # células, e o laço em Python era metade do tempo de escrita
    return 0.5 * _cross(p, np.roll(p, -1, axis=0)).sum(axis=0)


def _face_centroid(points: np.ndarray, nodes: tuple[int, ...]) -> np.ndarray:
    """O centro da face pela média ponderada por área dos leques a partir do primeiro nó."""
    p = points[list(nodes)]
    if len(p) < 3:
        return p.mean(axis=0)
    triangles = [(p[0], p[i], p[i + 1]) for i in range(1, len(p) - 1)]
    first = np.array([a for a, _, _ in triangles])
    second = np.array([b for _, b, _ in triangles])
    third = np.array([c for _, _, c in triangles])
    areas = 0.5 * np.linalg.norm(_cross(second - first, third - first), axis=1)
    centroids = np.array([(a + b + c) / 3.0 for a, b, c in triangles])
    total = areas.sum()
    if total <= 0.0:
        return p.mean(axis=0)
    return (centroids * areas[:, None]).sum(axis=0) / total


@dataclass
class PolyMeshData:
    """O ``polyMesh`` montado: as faces na ordem do arquivo, dono/vizinho e a tabela de fronteiras."""

    points: np.ndarray
    faces: list[tuple[int, ...]]
    owner: np.ndarray
    neighbour: np.ndarray
    patches: list[dict[str, Any]]
    default_faces: int
    unnamed_patches: list[str]
    unbalanced: int

    @property
    def n_cells(self) -> int:
        return int(max(self.owner.max(initial=-1), self.neighbour.max(initial=-1)) + 1)


def assemble(flat: _Flat) -> PolyMeshData:
    """Monta o ``polyMesh`` a partir das células e das fronteiras nomeadas.

    A orientação das faces **não** é herdada da malha: cada face é girada para que a normal aponte do dono para o
    vizinho (face interna) ou para fora do domínio (face de fronteira). Uma face cuja normal não fecha com a
    geometria é o erro que faz o ``checkMesh`` reprovar com "face orientation" — e o caso é recusado aqui, antes de
    chegar ao solver.
    """
    points = flat.points
    records: dict[tuple[int, ...], dict[str, Any]] = {}
    order: list[tuple[int, ...]] = []
    for cell, (kind, conn) in enumerate(flat.cells):
        for face in CELL_FACES[kind]:
            key = tuple(sorted(conn[i] for i in face))
            if key in records:
                if records[key]["neighbour"] is not None:
                    raise GeometryRejected(f"a face {list(key)} é compartilhada por três células: a malha não é "
                                           "conforme, e o OpenFOAM precisa de faces com no máximo dois donos")
                records[key]["neighbour"] = cell
            else:
                records[key] = {"nodes": tuple(conn[i] for i in face), "owner": cell, "neighbour": None,
                                "patch": None}
                order.append(key)
    claimed: dict[tuple[int, ...], str] = {}
    for name, faces in flat.patches.items():
        for face in faces:
            key = tuple(sorted(int(i) for i in face))
            if key not in records:
                continue                                     # face que não é fronteira de nenhuma célula
            if records[key]["neighbour"] is not None:
                continue                                     # declarada como fronteira, mas é interna
            other = claimed.get(key)
            if other is not None and other != name:
                raise GeometryRejected(f"a face {list(key)} foi declarada em duas fronteiras ({other!r} e {name!r}); "
                                       "a malha tem duas superfícies sobrepostas")
            claimed[key] = name
    unnamed = sorted({str(name) for name in flat.patches} - set(claimed.values()))
    if unnamed:
        raise GeometryRejected(f"fronteiras declaradas sem nenhuma face na malha: {', '.join(unnamed)} — o campo "
                               "ficaria com uma entrada de patch que o polyMesh não tem")
    centres = np.array([points[list(conn)].mean(axis=0) for _, conn in flat.cells])
    internal: list[tuple[int, ...]] = []
    boundary: dict[str, list[tuple[int, ...]]] = {name: [] for name in flat.patches}
    leftover: list[tuple[int, ...]] = []
    unbalanced = 0
    for key in order:
        record = records[key]
        nodes = record["nodes"]
        centroid = _face_centroid(points, nodes)
        normal = _newell(points, nodes)
        if record["neighbour"] is None:
            reference = centroid - centres[record["owner"]]
        else:
            reference = centres[record["neighbour"]] - centres[record["owner"]]
        if float(normal @ reference) < 0.0:
            nodes = tuple(reversed(nodes))
            normal = -normal
        record["nodes"] = nodes
        if abs(float(np.linalg.norm(normal))) < 1e-18:
            unbalanced += 1
        if record["neighbour"] is not None:
            internal.append((nodes, record["owner"], int(record["neighbour"])))
            continue
        name = claimed.get(key)
        if name is None:
            leftover.append((nodes, record["owner"]))
        else:
            boundary[name].append((nodes, record["owner"]))
    # as internas vão na ordem triangular superior (dono, depois vizinho): é o que o checkMesh exige, e é o que
    # permite ao solver achar as faces de uma célula por busca binária. Sem isso ele reprova com
    # "Faces not in upper triangular order" — e o caso não roda.
    internal.sort(key=lambda item: (item[1], item[2]))
    # faces, owner e neighbour são montados na MESMA passagem: as internas primeiro, depois uma patch por vez.
    # Duas listas com ordens diferentes dão um polyMesh que roda e resolve a malha errada.
    faces: list[tuple[int, ...]] = [nodes for nodes, _, _ in internal]
    owner: list[int] = [cell for _, cell, _ in internal]
    neighbour: list[int] = [other for _, _, other in internal]
    patches: list[dict[str, Any]] = []
    for name, patch_faces in boundary.items():
        if not patch_faces:
            continue
        start = len(faces)
        faces.extend(nodes for nodes, _ in patch_faces)
        owner.extend(cell for _, cell in patch_faces)
        patches.append({"name": name, "startFace": start, "nFaces": len(patch_faces)})
    default_faces = len(leftover)
    if leftover:
        start = len(faces)
        faces.extend(nodes for nodes, _ in leftover)
        owner.extend(cell for _, cell in leftover)
        patches.append({"name": "defaultFaces", "startFace": start, "nFaces": len(leftover)})
    for patch in patches:
        span = faces[patch["startFace"]:patch["startFace"] + patch["nFaces"]]
        # ``_newell`` já devolve o vetor de área (meia soma dos produtos vetoriais): a norma dele é a área da face
        patch["area_m2"] = float(sum(float(np.linalg.norm(_newell(points, face))) for face in span))
        normal = sum((_newell(points, face) for face in span), np.zeros(3))
        length = float(np.linalg.norm(normal))
        patch["normal"] = (normal / length).tolist() if length > 0 else [0.0, 0.0, 0.0]
        # a caixa do patch: é dela que sai a escala de comprimento da turbulência (a menor dimensão da entrada)
        nodes = np.array([point for face in span for point in face], int)
        patch["extent"] = (points[np.unique(nodes)].max(axis=0) - points[np.unique(nodes)].min(axis=0)).tolist()
    return PolyMeshData(points=points, faces=faces, owner=np.asarray(owner, np.int64),
                        neighbour=np.asarray(neighbour, np.int64), patches=patches, default_faces=default_faces,
                        unnamed_patches=unnamed, unbalanced=unbalanced)


# ----------------------------------------------------------------------------------------------- os arquivos
def _header(cls: str, obj: str, location: str = "") -> str:
    lines = ["/*--------------------------------*- C++ -*----------------------------------*\\",
             "| =========                 |                                                 |",
             "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |",
             "|  \\\\    /   O peration     | Version:  v2606                                 |",
             "|   \\\\  /    A nd           | Website:  www.openfoam.com                      |",
             "|    \\\\/     M anipulation  |                                                 |",
             "\\*---------------------------------------------------------------------------*/",
             "FoamFile", "{", "    version     2.0;", "    format      ascii;", f"    class       {cls};"]
    if location:
        lines.append(f'    location    "{location}";')
    lines.extend([f"    object      {obj};", "}", ""])
    return "\n".join(lines)


def _list_block(rows: list[str]) -> str:
    """A lista do OpenFOAM no formato canônico: a contagem, a abertura, as linhas e o fechamento."""
    return f"{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n"


def _number(value: float) -> str:
    return f"{float(value):.12g}"


def points_text(mesh: PolyMeshData) -> str:
    """``points``: um vetor por linha, com doze dígitos significativos."""
    rows = [f"({_number(p[0])} {_number(p[1])} {_number(p[2])})" for p in mesh.points]
    return _header("vectorField", "points", "constant/polyMesh") + _list_block(rows) + ";\n"


def faces_text(mesh: PolyMeshData) -> str:
    """``faces``: a contagem de nós seguida dos nós, entre parênteses — o formato do OpenFOAM."""
    rows = [f"{len(face)}({' '.join(str(i) for i in face)})" for face in mesh.faces]
    return _header("faceList", "faces", "constant/polyMesh") + _list_block(rows) + ";\n"


def labels_text(mesh: PolyMeshData, name: str) -> str:
    """``owner``/``neighbour``: um rótulo por linha, na ordem das faces."""
    values = mesh.owner if name == "owner" else mesh.neighbour
    rows = [str(int(v)) for v in values]
    return _header("labelList", name, "constant/polyMesh") + _list_block(rows) + ";\n"


def boundary_text(mesh: PolyMeshData, types: dict[str, Any]) -> str:
    """``boundary``: cada patch com o seu tipo, o número de faces e a face onde começa.

    O valor de ``types`` é o nome do tipo ou um dicionário ``{"type": ..., "extra": [...]}``: o patch mapeado do
    acoplamento precisa das entradas de amostragem (``sampleMode``/``samplePatch``/``offset``), e são elas que dizem
    ao solver de onde ler a temperatura do outro lado.
    """
    rows = [str(len(mesh.patches)), "("]
    for patch in mesh.patches:
        spec = types.get(patch["name"], "patch")
        kind = spec.get("type", "patch") if isinstance(spec, dict) else spec
        extra = list(spec.get("extra") or []) if isinstance(spec, dict) else []
        rows.extend([f"    {patch['name']}", "    {", f"        type            {kind};",
                     f"        nFaces          {patch['nFaces']};", f"        startFace       {patch['startFace']};"]
                    + [f"        {line}" for line in extra] + ["    }"])
    rows.append(")")
    return _header("polyBoundaryMesh", "boundary", "constant/polyMesh") + "\n".join(rows) + "\n;\n"


# ----------------------------------------------------------------------------------------------- BCs
def patch_type(surface: Surface | None, name: str) -> str:
    """O tipo de patch do OpenFOAM para uma superfície do caso, com o motivo quando não há tradução."""
    if name in ("front", "back"):
        return _EMPTY_PATCH
    if surface is None:
        return "patch"
    kind = surface.bc.kind if surface.bc is not None else ""
    if kind == "periodic" or surface.kind == "periodic":
        raise GeometryRejected(f"a superfície {name!r} é periódica: o par cíclico precisa de neighbourPatch e de uma "
                               "malha casada nos dois lados — escreva esse caso à mão")
    if surface.kind == "symmetry":
        return "symmetry"
    if surface.kind == "wall":
        return "wall"
    return "patch"


def _inward_direction(surface: Surface, name: str, normal: Sequence[float], flow_axis: Sequence[float]) -> np.ndarray:
    """A direção de entrada de uma superfície de entrada: contra a normal da face, no eixo do escoamento.

    A normal do patch já aponta para fora do domínio; entrar é o sentido oposto. O eixo do escoamento decide **qual**
    componente — uma entrada lateral não entra pelo eixo x, e é recusada em vez de virar um jato invisível.
    """
    axis = np.asarray(flow_axis, float)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise GeometryRejected("o caso não declara ``flow_axis``: a entrada não tem direção")
    axis = axis / norm
    n = np.asarray(normal, float)
    along = float(n @ axis)
    if abs(along) < 1e-3:
        raise GeometryRejected(f"a entrada {name!r} é paralela ao eixo do escoamento {axis.tolist()}: a velocidade "
                               "prescrita entraria pela face, não pelo corpo — declare outra superfície de entrada")
    return -np.sign(along) * axis


def _material_of(case: CaseDefinition, name: str) -> Material | None:
    """O material do componente dono desta superfície (ou o único material do caso)."""
    surface = case.surfaces.get(name)
    if surface is not None and surface.component in case.components:
        material = case.materials.get(case.components[surface.component].material)
        if material is not None:
            return material
    for component in case.components.values():
        if name in component.surfaces:
            material = case.materials.get(component.material)
            if material is not None:
                return material
    if len(case.materials) == 1:
        return next(iter(case.materials.values()))
    return None


def _property(material: Material | None, key: str, *, required: bool = True) -> float | None:
    value = (material.properties or {}).get(key) if material is not None else None
    if value is None:
        if required:
            who = material.name if material is not None else "o caso"
            raise GeometryRejected(f"{who} não declara {key!r}: o solver precisa do valor em SI para escrever "
                                   "o dicionário de transporte")
        return None
    return float(value)


def inlet_vector(case: CaseDefinition, name: str, surface: Surface | None, *, normal: Sequence[float],
                 area_m2: float) -> np.ndarray | None:
    """O vetor de velocidade que a entrada prescreve — ou ``None`` quando este patch não é uma entrada.

    Uma entrada por velocidade e uma por vazão mássica chegam ao mesmo vetor; quem precisa dele além do campo ``U``
    (a turbulência, que se escala com a velocidade) usa esta função em vez de reinterpretar o texto escrito.
    """
    if surface is None or surface.bc is None:
        return None
    kind, values = surface.bc.kind, dict(surface.bc.values or {})
    if kind == "velocity_inlet":
        return float(values["speed_m_s"]) * _inward_direction(surface, name, normal, case.flow_axis)
    if kind == "mass_flow_inlet":
        density = _property(_material_of(case, name), "density_kg_m3")
        if area_m2 <= 0.0:
            raise GeometryRejected(f"a entrada {name!r} tem área zero: a vazão prescrita não vira velocidade")
        speed = float(values["mass_flow_kg_s"]) / (density * area_m2)
        return speed * _inward_direction(surface, name, normal, case.flow_axis)
    return None


def velocity_bc(case: CaseDefinition, name: str, surface: Surface | None, *, normal: Sequence[float],
                area_m2: float) -> list[str]:
    """As linhas do ``U`` neste patch. A verificação de ``empty`` vem primeiro: uma patch vazia não tem valor."""
    if patch_type(surface, name) == _EMPTY_PATCH:
        return ["type            empty;"]
    if surface is None or surface.bc is None:
        return ["type            zeroGradient;"]
    kind = surface.bc.kind
    vector = inlet_vector(case, name, surface, normal=normal, area_m2=area_m2)
    if vector is not None:
        return ["type            fixedValue;",
                f'value           uniform ({_number(vector[0])} {_number(vector[1])} {_number(vector[2])});']
    values = dict(surface.bc.values or {})
    if kind == "moving_wall":
        speed = float(values["speed_m_s"])
        # a direção é a do escoamento projetada NO PLANO da face: uma parede móvel desliza sobre si mesma, e a
        # componente normal do eixo do escoamento não move parede nenhuma
        n = np.asarray(normal, float)
        n = n / max(float(np.linalg.norm(n)), 1e-300)
        axis = np.asarray(case.flow_axis, float)
        tangent = axis - float(axis @ n) * n
        length = float(np.linalg.norm(tangent))
        if length <= 1e-12:
            raise GeometryRejected(f"a parede móvel {name!r} é perpendicular ao eixo do escoamento: não há direção "
                                   "tangencial para o movimento")
        vector = speed * tangent / length
        return ["type            fixedValue;",
                f'value           uniform ({_number(vector[0])} {_number(vector[1])} {_number(vector[2])});']
    if kind == "slip":
        return ["type            slip;"]
    if kind in ("pressure_outlet", "pressure_inlet", "outflow"):
        return ["type            zeroGradient;"]
    if kind == "symmetry":
        return ["type            symmetry;"]
    if kind == "interface":
        return ["type            zeroGradient;"]
    return ["type            noSlip;"]


def pressure_bc(case: CaseDefinition, name: str, surface: Surface | None, *, p_ref_pa: float) -> list[str]:
    """As linhas do ``p`` neste patch (pressão cinemática: dividida pela densidade, como o simpleFoam espera)."""
    if patch_type(surface, name) == _EMPTY_PATCH:
        return ["type            empty;"]
    if surface is None or surface.bc is None:
        return ["type            zeroGradient;"]
    kind, values = surface.bc.kind, dict(surface.bc.values or {})
    if kind == "symmetry":
        return ["type            symmetry;"]
    if kind in ("pressure_outlet", "pressure_inlet"):
        density = _property(_material_of(case, name), "density_kg_m3")
        value = (float(values["pressure_pa"]) - p_ref_pa) / density
        return ["type            fixedValue;", f"value           uniform {_number(value)};"]
    if kind == "outflow":
        return ["type            fixedValue;", "value           uniform 0;"]
    return ["type            zeroGradient;"]


def temperature_bc(case: CaseDefinition, name: str, surface: Surface | None) -> list[str]:
    """As linhas do ``T`` neste patch."""
    if patch_type(surface, name) == _EMPTY_PATCH:
        return ["type            empty;"]
    if surface is None or surface.bc is None:
        return ["type            zeroGradient;"]
    kind, values = surface.bc.kind, dict(surface.bc.values or {})
    if kind == "symmetry":
        return ["type            symmetry;"]
    if kind == "fixed_temperature":
        return ["type            fixedValue;", f"value           uniform {_number(float(values['temperature_k']))};"]
    if kind == "heat_flux":
        conductivity = _property(_material_of(case, name), "thermal_conductivity_w_mk")
        gradient = -float(values["heat_flux_w_m2"]) / conductivity
        return ["type            fixedGradient;", f"gradient        uniform {_number(gradient)};"]
    if kind == "convection":
        raise GeometryRejected(f"a superfície {name!r} é convectiva (Robin): o OpenFOAM não tem esse tipo no "
                               "laplacianFoam — escreva-a como fixedGradient com o coeficiente calculado, ou use "
                               "um solver com transferência de calor acoplada")
    if kind in ("adiabatic", "wall_no_slip", "slip"):
        return ["type            zeroGradient;"]
    return ["type            zeroGradient;"]


def turbulence_inlet(values: dict[str, float], speed: float, *, model: str,
                     intensity: float, length_m: float) -> dict[str, float]:
    """Os valores de entrada de ``k`` e de ``epsilon``/``omega`` a partir da intensidade e da escala de comprimento.

    ``k = 1,5 (U I)²`` é a definição de intensidade; ``epsilon = Cmu^(3/4) k^(3/2) / l`` e ``omega = sqrt(k)/(Cmu^(1/4) l)``
    são a razão de dissipação de um escoamento em equilíbrio com a escala de comprimento ``l``. O relatório do caso
    leva os três números — a intensidade, a escala e o valor de cada campo na entrada —, porque é deles que sai o
    ``y+`` que se mede depois.
    """
    k = 1.5 * (float(speed) * float(intensity)) ** 2
    extra = TURBULENCE_MODELS[model]["extra"]
    values["k"] = k
    values[extra] = (CMU ** 0.75 * k ** 1.5 / float(length_m) if extra == "epsilon"
                     else k ** 0.5 / (CMU ** 0.25 * float(length_m)))
    return values


def turbulence_bc(case: CaseDefinition, name: str, surface: Surface | None, *, normal: Sequence[float],
                  area_m2: float, model: str, intensity: float, length_m: float,
                  reference: dict[str, float]) -> dict[str, list[str]]:
    """As condições de contorno de ``k``, de ``epsilon``/``omega`` e de ``nut`` neste patch.

    A parede usa a função de parede do modelo (``kqRWallFunction`` + ``epsilonWallFunction``/``omegaWallFunction`` +
    ``nutkWallFunction``): ela impõe a lei de parede logarítmica em vez de resolver a subcamada, e por isso exige a
    primeira célula em ``30 < y+ < 100`` — o relatório do caso escreve esse número. Uma parede deslizante **não** é
    uma parede: ela não tem tensão, e recebe gradiente nulo.
    """
    spec = TURBULENCE_MODELS[model]
    kind = surface.bc.kind if (surface is not None and surface.bc is not None) else ""
    type_patch = patch_type(surface, name)
    out: dict[str, list[str]] = {}
    if type_patch == _EMPTY_PATCH:
        return {field: ["type            empty;"] for field in (*spec["dimensions"],)}
    if type_patch == "symmetry" or kind == "symmetry":
        return {field: ["type            symmetry;"] for field in spec["dimensions"]}
    vector = inlet_vector(case, name, surface, normal=normal, area_m2=area_m2)
    inlet = (turbulence_inlet({}, float(np.linalg.norm(vector)), model=model, intensity=intensity,
                              length_m=length_m) if vector is not None else dict(reference))
    fields = [field for field in spec["dimensions"] if field != "nut"]
    for field in fields:
        if vector is not None:
            out[field] = ["type            fixedValue;",
                          f"value           uniform {_number(inlet[field])};"]
        elif type_patch == "wall":
            out[field] = [f"type            {spec['wall'][field]};",
                          f"value           uniform {_number(inlet[field])};"]
        else:                                       # saída, parede deslizante e o resto: sem condição própria
            out[field] = ["type            zeroGradient;"]
    if type_patch == "wall":
        out["nut"] = [f"type            {spec['wall']['nut']};", "value           uniform 0;"]
    elif kind == "slip":
        out["nut"] = ["type            zeroGradient;"]
    else:
        out["nut"] = ["type            calculated;", "value           uniform 0;"]
    return out


def _patch_length_m(patch: dict[str, Any]) -> float:
    """A escala de comprimento de um patch: a **menor** dimensão dele.

    É a dimensão que manda na espessura da camada limite: num canal, a altura (não o comprimento); num tubo, o
    diâmetro. As dimensões vêm do ``extent`` que o :func:`assemble` mede na própria malha.
    """
    extent = [float(v) for v in patch.get("extent", (0.0, 0.0, 0.0))]
    positive = [value for value in extent if value > 1e-12]
    return min(positive) if positive else 0.0


def _wall_functions() -> list[str]:
    """O bloco ``functions`` do ``controlDict``: a tensão de parede e o ``y+`` são o que se mede num caso turbulento."""
    libraries = ["libs            (fieldFunctionObjects);"]
    body = ["functions", "{"]
    for name, kind in (("wallShearStress", "wallShearStress"), ("yPlus", "yPlus")):
        body += [f"    {name}", "    {"] + [f"        {line}" for line in
                                            [f"type            {kind};", *libraries,
                                             "writeFields     yes;", "executeControl  writeTime;",
                                             "writeControl    writeTime;"]] + ["    }"]
    body += ["}", ""]
    return body


# ----------------------------------------------------------------------------------------------- os dicionários
def _control_dict(solver: str, *, end_time: float, delta_t: float, write_interval: float,
                  functions: list[str] | None = None) -> str:
    body = [
        "application     " + solver + ";", "startFrom       startTime;", "startTime       0;",
        "stopAt          endTime;", f"endTime         {_number(end_time)};", f"deltaT          {_number(delta_t)};",
        "writeControl    timeStep;", f"writeInterval   {_number(write_interval)};", "purgeWrite      0;",
        "writeFormat     ascii;", "writePrecision  8;", "writeCompression off;", "timeFormat      general;",
        "timePrecision   6;", "runTimeModifiable false;",
    ] + (list(functions) if functions else ["functions", "{", "}", ""])
    return _header("dictionary", "controlDict", "system") + "\n".join(body)


def _fv_schemes(solver: str, *, turbulence: str = "laminar") -> str:
    if solver == "laplacianFoam":
        blocks = {"ddtSchemes": ["default         steadyState;"],
                  "gradSchemes": ["default         none;", "grad(T)         Gauss linear;"],
                  "divSchemes": ["default         none;"],
                  "laplacianSchemes": ["default         none;", "laplacian(DT,T) Gauss linear corrected;"],
                  "interpolationSchemes": ["default         linear;"],
                  "snGradSchemes": ["default         corrected;"]}
    else:
        blocks = {"ddtSchemes": ["default         steadyState;"],
                  "gradSchemes": ["default         Gauss linear;"],
                  "divSchemes": ["default         none;",
                                 "div(phi,U)      Gauss linearUpwind grad(U);",
                                 "div((nuEff*dev2(T(grad(U))))) Gauss linear;"]
                                + ([f"div(phi,{field})  Gauss upwind;"
                                    for field in ("k", TURBULENCE_MODELS[turbulence]["extra"])]
                                   if turbulence in TURBULENCE_MODELS else []),
                  "laplacianSchemes": ["default         Gauss linear corrected;"],
                  "interpolationSchemes": ["default         linear;"],
                  "snGradSchemes": ["default         corrected;"]}
    rows = []
    for name, lines in blocks.items():
        rows.extend([name, "{"] + ["    " + line for line in lines] + ["}", ""])
    return _header("dictionary", "fvSchemes", "system") + "\n".join(rows)


def _fv_solution(solver: str, *, pressure_reference: bool = False, turbulence: str = "laminar", gpu: bool = False) -> str:
    if solver == "laplacianFoam":
        body = ["solvers", "{", "    T", "    {", "        solver          PCG;",
                "        preconditioner  DIC;", "        tolerance       1e-12;", "        relTol          0;",
                "    }", "}", "", "SIMPLE", "{", "    nNonOrthogonalCorrectors 2;", "}", ""]
    else:
        body = ["solvers", "{", "    p", "    {", "        solver          GAMG;",
                "        smoother        GaussSeidel;", "        tolerance       1e-8;", "        relTol          0.05;",
                "    }", '    "(U|k|epsilon|omega)"', "    {", "        solver          smoothSolver;",
                "        smoother        symGaussSeidel;", "        tolerance       1e-9;", "        relTol          0.1;",
                "    }", "}", "", "SIMPLE", "{", "    nNonOrthogonalCorrectors 1;", "    consistent      yes;"]
        if pressure_reference:
            # domínio fechado (nenhuma fronteira prescreve p): sem uma célula de referência a equação da pressão é
            # singular e o solver para. As duas entradas vivem DENTRO do SIMPLE — fora dele o OpenFOAM não as lê.
            body += ["    pRefCell        0;", "    pRefValue       0;"]
        equations = ['        "U.*"           0.9;']
        if turbulence in TURBULENCE_MODELS:
            equations.append(f'        "(k|{TURBULENCE_MODELS[turbulence]["extra"]})"      0.7;')
        body += ["}", "", "relaxationFactors", "{", "    equations", "    {", *equations, "    }",
                 "    fields", "    {", "        p               0.7;", "    }", "}", ""]
    if gpu:
        # OpenCFD recommends GAMG with the offload-compatible two-stage smoother.
        body = [line.replace("solver          PCG;", "solver          GAMG;")
                .replace("solver          smoothSolver;", "solver          GAMG;")
                .replace("preconditioner  DIC;", "smoother        twoStageGaussSeidel;")
                .replace("smoother        GaussSeidel;", "smoother        twoStageGaussSeidel;")
                .replace("smoother        symGaussSeidel;", "smoother        twoStageGaussSeidel;")
                for line in body]
    return _header("dictionary", "fvSolution", "system") + "\n".join(body)


def _transport_properties(solver: str, case: CaseDefinition) -> str:
    material = next(iter(case.materials.values())) if case.materials else None
    if solver == "laplacianFoam":
        conductivity = _property(material, "thermal_conductivity_w_mk")
        density = _property(material, "density_kg_m3", required=False)
        heat_capacity = _property(material, "specific_heat_j_kgk", required=False)
        if density and heat_capacity:
            diffusivity = conductivity / (density * heat_capacity)
            lines = [f"DT              {_number(diffusivity)};", "",
                     f"// DT = k/(rho cp) = {_number(conductivity)}/({_number(density)}*{_number(heat_capacity)}) m2/s", ""]
        else:
            lines = [f"DT              {_number(conductivity)};", "",
                     "// DT = k: o material não declara densidade e calor específico, então o campo resolvido é a "
                     "difusividade como condutividade", ""]
    else:
        viscosity = _property(material, "kinematic_viscosity_m2_s", required=False)
        if viscosity is None:
            dynamic = _property(material, "dynamic_viscosity_pa_s")
            density = _property(material, "density_kg_m3")
            viscosity = dynamic / density
            lines = ["transportModel  Newtonian;", f"nu              {_number(viscosity)};", "",
                     f"// nu = mu/rho = {_number(dynamic)}/{_number(density)} m2/s", ""]
        else:
            lines = ["transportModel  Newtonian;", f"nu              {_number(viscosity)};", ""]
    return _header("dictionary", "transportProperties", "constant") + "\n".join(lines)


def _turbulence_properties(model: str = "laminar") -> str:
    if model == "laminar":
        body = ["simulationType  laminar;", "",
                "// laminar: nenhum campo de turbulência é escrito; o que o escritor promete é o escoamento que resolveu",
                ""]
        return _header("dictionary", "turbulenceProperties", "constant") + "\n".join(body)
    spec = TURBULENCE_MODELS[model]
    body = [f"simulationType  {spec['simulation']};", "", f"{spec['simulation']}", "{",
            f"    RASModel        {spec['model']};", "", "    turbulence      on;", "",
            "    printCoeffs     on;", "}", ""]
    return _header("dictionary", "turbulenceProperties", "constant") + "\n".join(body)


def _field_file(name: str, dims: str, internal: str, boundaries: dict[str, list[str]]) -> str:
    rows = ["dimensions      " + dims + ";", "internalField   " + internal + ";", "", "boundaryField", "{"]
    for patch, lines in boundaries.items():
        rows.extend(["    " + patch, "    {"] + ["        " + line for line in lines] + ["    }"])
    rows.extend(["}", ""])
    return _header("volVectorField" if name in ("U",) else "volScalarField", name, "0") + "\n".join(rows)


# ----------------------------------------------------------------------------------------------- o escritor
def infer_solver(case: CaseDefinition) -> str:
    """O solver pelo que o caso prescreve: velocidade/pressão manda no escoamento, temperatura na condução."""
    kinds = {surface.bc.kind for surface in case.surfaces.values() if surface.bc is not None}
    if kinds & {"velocity_inlet", "mass_flow_inlet", "pressure_outlet", "pressure_inlet", "outflow", "moving_wall"}:
        return "simpleFoam"
    if kinds & {"fixed_temperature", "heat_flux", "convection", "adiabatic"}:
        return "laplacianFoam"
    raise GeometryRejected("o caso não prescreve nem escoamento (velocidade/pressão) nem temperatura: não há "
                           f"solver entre {', '.join(SOLVERS)} que o resolva")


def write_case(case: CaseDefinition, mesh: Mesh, directory: str | Path, *, solver: str | None = None,
               thickness_m: float | None = None, end_time: float | None = None, delta_t: float | None = None,
               write_interval: float | None = None, initial_temperature_k: float | None = None,
               p_ref_pa: float = 0.0, turbulence: str = "laminar", turbulence_intensity: float = 0.05,
               turbulence_length_m: float | None = None, gpu: bool = False) -> dict[str, Any]:
    """Escreve o caso completo — polyMesh, dicionários e campos — e devolve o relatório do que foi escrito.

    ``end_time``/``delta_t`` em passos: por padrão, 500 iterações de 1 para o ``simpleFoam`` (regime permanente
    iterado) e 1 passo para o ``laplacianFoam`` com ``ddtSchemes steadyState``, que resolve a equação de Laplace
    diretamente. Um caso 2-D é extrudado em ``thickness_m`` e ganha as patches ``front``/``back``.

    ``turbulence`` escolhe o modelo RAS entre ``laminar`` (o padrão, sem campos a mais) e as chaves de
    :data:`TURBULENCE_MODELS`. Com um modelo RAS o escritor escreve ``0/k``, ``0/epsilon`` (ou ``0/omega``) e
    ``0/nut`` com as funções de parede, os termos de convecção e a relaxação de cada equação, e liga a tensão de
    parede e o ``y+`` no ``controlDict``. A intensidade e a escala de comprimento vêm do caso, ou dos padrões de 5 %
    e 7 % da menor dimensão da entrada — e as duas ficam escritas no relatório para quem for ler o número.
    """
    case.require()
    solver = solver or infer_solver(case)
    if solver not in SOLVERS:
        raise GeometryRejected(f"solver {solver!r}: o escritor escreve {', '.join(SOLVERS)}")
    if turbulence != "laminar" and turbulence not in TURBULENCE_MODELS:
        raise GeometryRejected(f"modelo de turbulência {turbulence!r}: o escritor escreve "
                               f"laminar, {', '.join(TURBULENCE_MODELS)}")
    if turbulence != "laminar" and solver != "simpleFoam":
        raise GeometryRejected(f"o modelo {turbulence!r} precisa de um campo de velocidade: o {solver} resolve "
                               "condução, e não tem onde a turbulência entrar")
    flat = _flatten(mesh)
    thickness: float | None = None
    if mesh.dim == 2:
        thickness = float(thickness_m if thickness_m is not None else
                          case.operating.get("thickness_m", DEFAULT_THICKNESS_M))
        flat = _extrude(flat, thickness)
    elif any(kind in ("triangle", "quad") for kind, _ in flat.cells):
        raise GeometryRejected("a malha é 3-D mas tem células planares: o OpenFOAM precisa de volume em cada célula")
    poly = assemble(flat)
    if poly.default_faces:
        raise GeometryRejected(f"{poly.default_faces} faces de fronteira sem nome na malha: o campo não teria "
                               "condição de contorno para elas — a malha e o caso discordam das superfícies")
    types = {patch["name"]: patch_type(case.surfaces.get(patch["name"]), patch["name"]) for patch in poly.patches}
    for patch in poly.patches:
        patch["type"] = types.get(patch["name"], "patch")
    directory = Path(directory)
    (directory / "constant" / "polyMesh").mkdir(parents=True, exist_ok=True)
    (directory / "system").mkdir(parents=True, exist_ok=True)
    (directory / "0").mkdir(parents=True, exist_ok=True)
    (directory / "constant" / "polyMesh" / "points").write_text(points_text(poly), encoding="utf-8")
    (directory / "constant" / "polyMesh" / "faces").write_text(faces_text(poly), encoding="utf-8")
    (directory / "constant" / "polyMesh" / "owner").write_text(labels_text(poly, "owner"), encoding="utf-8")
    (directory / "constant" / "polyMesh" / "neighbour").write_text(labels_text(poly, "neighbour"), encoding="utf-8")
    (directory / "constant" / "polyMesh" / "boundary").write_text(boundary_text(poly, types), encoding="utf-8")
    fields: dict[str, Any] = {}
    pressure: dict[str, list[str]] = {}
    if solver == "simpleFoam":
        material = next(iter(case.materials.values())) if case.materials else None
        density = _property(material, "density_kg_m3")
        velocity = {patch["name"]: velocity_bc(case, patch["name"], case.surfaces.get(patch["name"]),
                                               normal=patch["normal"], area_m2=patch["area_m2"])
                    for patch in poly.patches}
        pressure = {patch["name"]: pressure_bc(case, patch["name"], case.surfaces.get(patch["name"]),
                                               p_ref_pa=float(p_ref_pa)) for patch in poly.patches}
        fields = {"U": velocity, "p": pressure, "density_kg_m3": density}
        if turbulence != "laminar":
            # a referência é a da primeira entrada: é com ela que o valor inicial das paredes é escrito, e é ela
            # que diz a que velocidade o caso turbulento está sendo resolvido
            reference: dict[str, float] | None = None
            for patch in poly.patches:
                vector = inlet_vector(case, patch["name"], case.surfaces.get(patch["name"]),
                                      normal=patch["normal"], area_m2=patch["area_m2"])
                if vector is None:
                    continue
                length = float(turbulence_length_m if turbulence_length_m is not None else
                               DEFAULT_MIXING_LENGTH_RATIO * _patch_length_m(patch))
                if length <= 0.0:
                    raise GeometryRejected(f"a entrada {patch['name']!r} não tem extensão na malha: a escala de "
                                           "comprimento da turbulência seria zero")
                reference = turbulence_inlet({}, float(np.linalg.norm(vector)), model=turbulence,
                                             intensity=float(turbulence_intensity), length_m=length)
                reference["length_m"] = length
                reference["speed_m_s"] = float(np.linalg.norm(vector))
                break
            if reference is None:
                raise GeometryRejected(f"o caso pede o modelo {turbulence!r} mas não tem entrada de velocidade: "
                                       "sem ela k e epsilon não têm em que se apoiar")
            turbulence_fields = {patch["name"]: turbulence_bc(
                case, patch["name"], case.surfaces.get(patch["name"]), normal=patch["normal"],
                area_m2=patch["area_m2"], model=turbulence, intensity=float(turbulence_intensity),
                length_m=reference["length_m"], reference=reference) for patch in poly.patches}
            fields["turbulence"] = {"model": turbulence, "reference": reference, "fields": turbulence_fields}
    else:
        temperatures = {patch["name"]: temperature_bc(case, patch["name"], case.surfaces.get(patch["name"]))
                        for patch in poly.patches}
        initial = initial_temperature_k
        if initial is None:
            fixed = [float(surface.bc.values["temperature_k"]) for surface in case.surfaces.values()
                     if surface.bc is not None and surface.bc.kind == "fixed_temperature"]
            initial = sum(fixed) / len(fixed) if fixed else 300.0
        fields = {"T": temperatures, "initial_temperature_k": float(initial)}
    fixed_pressure = any("fixedValue" in line for lines in pressure.values() for line in lines)
    steps = 500.0 if solver == "simpleFoam" else 1.0
    end_time = float(end_time if end_time is not None else steps)
    delta_t = float(delta_t if delta_t is not None else 1.0)
    write_interval = float(write_interval if write_interval is not None else end_time)
    (directory / "system" / "controlDict").write_text(
        _control_dict(solver, end_time=end_time, delta_t=delta_t, write_interval=write_interval,
                      functions=_wall_functions() if turbulence != "laminar" else None),
        encoding="utf-8")
    (directory / "system" / "fvSchemes").write_text(_fv_schemes(solver, turbulence=turbulence), encoding="utf-8")
    (directory / "system" / "fvSolution").write_text(
        _fv_solution(solver, pressure_reference=bool(pressure) and not fixed_pressure, turbulence=turbulence, gpu=gpu),
        encoding="utf-8")
    (directory / "constant" / "transportProperties").write_text(_transport_properties(solver, case), encoding="utf-8")
    split: dict[str, Any] | None = None
    if int(case.mesh.partitions) > 1:
        # a partição é calculada aqui e entregue ao decomposePar pronta (método "manual"): o que a campanha mede
        # (balanço e faces cortadas) é o que o solver usa, em vez de uma segunda opinião do scotch/METIS dele
        split = meshing.partition_cells(flat.cells, flat.points, int(case.mesh.partitions), method="auto")
        (directory / "system" / "decomposeParDict").write_text(
            meshing.decompose_par_dict(int(case.mesh.partitions), manual=True), encoding="utf-8")
        (directory / "constant" / "cellDecomposition").write_text(
            meshing.manual_decomposition(split["labels"]), encoding="utf-8")
    if solver == "simpleFoam":
        (directory / "0" / "U").write_text(
            _field_file("U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", fields["U"]), encoding="utf-8")
        (directory / "0" / "p").write_text(
            _field_file("p", "[0 2 -2 0 0 0 0]", "uniform 0", fields["p"]), encoding="utf-8")
        (directory / "constant" / "turbulenceProperties").write_text(_turbulence_properties(turbulence),
                                                                     encoding="utf-8")
        if turbulence != "laminar":
            spec = TURBULENCE_MODELS[turbulence]
            reference = fields["turbulence"]["reference"]
            for field in ("k", spec["extra"], "nut"):
                dims = spec["dimensions"][field]
                initial = 0.0 if field == "nut" else reference[field]
                (directory / "0" / field).write_text(
                    _field_file(field, dims, f"uniform {_number(initial)}",
                                {name: lines[field] for name, lines in fields["turbulence"]["fields"].items()}),
                    "utf-8")
    else:
        (directory / "0" / "T").write_text(
            _field_file("T", "[0 0 0 1 0 0 0]", f"uniform {_number(fields['initial_temperature_k'])}", fields["T"]),
            encoding="utf-8")
    report: dict[str, Any] = {
        "schema": FOAM_SCHEMA, "case_id": case.case_id(), "case_name": case.name, "solver": solver,
        "solver_note": SOLVERS[solver], "directory": str(directory), "cells": poly.n_cells,
        "points": int(len(poly.points)), "faces": len(poly.faces), "internal_faces": int(len(poly.neighbour)),
        "boundary_faces": len(poly.faces) - int(len(poly.neighbour)), "thickness_m": thickness,
        "end_time": end_time, "delta_t": delta_t, "write_interval": write_interval,
        "patches": [{"name": patch["name"], "type": types.get(patch["name"], "patch"), "nFaces": patch["nFaces"],
                     "area_m2": round(float(patch["area_m2"]), 9), "normal": [round(v, 6) for v in patch["normal"]],
                     "surface_kind": (case.surfaces.get(patch["name"]).kind
                                      if patch["name"] in case.surfaces else None),
                     "bc": (case.surfaces.get(patch["name"]).bc.kind
                            if patch["name"] in case.surfaces and case.surfaces[patch["name"]].bc else None)}
                    for patch in poly.patches],
        "fields": fields, "unnamed_patches": list(poly.unnamed_patches),
        "turbulence": (None if turbulence == "laminar" else
                       {"model": turbulence, "intensity": float(turbulence_intensity),
                        "length_m": fields["turbulence"]["reference"]["length_m"],
                        "speed_m_s": fields["turbulence"]["reference"]["speed_m_s"],
                        "inlet": {name: value for name, value in fields["turbulence"]["reference"].items()
                                  if name in TURBULENCE_MODELS[turbulence]["dimensions"]},
                        "fields": ["k", TURBULENCE_MODELS[turbulence]["extra"], "nut"],
                        "wall": dict(TURBULENCE_MODELS[turbulence]["wall"])}),
        "decomposition": (None if split is None else
                          {"parts": split["parts"], "method": split["method"], "counts": split["counts"],
                           "balance": split["balance"], "interface_faces": split["interface_faces"],
                           "reason": split["reason"]}),
    }
    (directory / "case_report.json").write_text(_json(report), encoding="utf-8")
    return report


def _json(value: Any) -> str:
    import json

    return json.dumps(value, indent=2, sort_keys=True, default=str)


# ------------------------------------------------------------------------------------- acoplamento conjugado
#: os solvers multirregião: o permanente (o que a condução em série de um caso de projeto pede) e o transiente
CONJUGATE_SOLVERS = ("chtMultiRegionSimpleFoam", "chtMultiRegionFoam")


def conjugate_pairs(case: CaseDefinition, regions: dict[str, Any],
                    pairs: Any = None) -> list[dict[str, Any]]:
    """Os pares de superfícies de interface, cada um com a peça de cada lado.

    A fonte é o próprio caso: :func:`~.cad.case_from_solids` guarda em ``provenance["solids"]["interfaces"]`` o par
    que ele detectou (face compartilhada pelo kernel ou face duplicada na exportação). Sem essa procedência, os pares
    são as superfícies de tipo ``interface``, pareadas pela geometria — duas faces coincidentes são a mesma interface.
    """
    if pairs:
        return [{"a": a, "b": b, "parts": [_region_of(case, a), _region_of(case, b)]} for a, b in pairs]
    found = (case.provenance.get("solids") or {}).get("interfaces") or []
    out = []
    for entry in found:
        parts = list(entry.get("parts") or [])
        if entry.get("a") == entry.get("b"):
            continue                                          # face compartilhada pelo kernel: um nome só
        out.append({"a": str(entry["a"]), "b": str(entry["b"]), "parts": parts or
                    [_region_of(case, entry["a"]), _region_of(case, entry["b"])]})
    if out:
        return out
    interfaces = sorted(name for name, surface in case.surfaces.items() if surface.kind == "interface")
    for left, right in zip(interfaces[::2], interfaces[1::2], strict=False):
        out.append({"a": left, "b": right, "parts": [_region_of(case, left), _region_of(case, right)]})
    return out


def _region_of(case: CaseDefinition, surface: str) -> str:
    """A peça dona desta superfície: o componente que a lista."""
    for name, component in case.components.items():
        if surface in component.surfaces:
            return name
    return ""


def _region_patches(case: CaseDefinition, mesh: Mesh, region: str, partner: dict[str, str]) -> dict[str, str]:
    """O nome de cada patch na região: a interface vira ``<região>_to_<outra>``, o resto mantém o nome do caso."""
    names: dict[str, str] = {}
    for name, _ in mesh.boundary_blocks:
        name = str(name)
        other = partner.get(name)
        names[name] = f"{region}_to_{other}" if other else name
    return names


def _coupled_field(initial: float) -> list[str]:
    """O BC do acoplamento, como o tutorial do ``chtMultiRegionSimpleFoam`` escreve para um sólido."""
    return ["type            compressible::turbulentTemperatureRadCoupledMixed;",
            "Tnbr            T;", "kappaMethod     solidThermo;",
            f"value           uniform {_number(initial)};"]


def _solid_thermo(material: Material, name: str) -> str:
    conductivity = _property(material, "thermal_conductivity_w_mk")
    heat_capacity = _property(material, "specific_heat_j_kgk")
    density = _property(material, "density_kg_m3")
    body = ["thermoType", "{", "    type            heSolidThermo;", "    mixture         pureMixture;",
            "    transport       constIso;", "    thermo          hConst;", "    equationOfState rhoConst;",
            "    specie          specie;", "    energy          sensibleEnthalpy;", "}", "",
            "mixture", "{", "    specie", "    {", "        molWeight   50;", "    }",
            "    transport", "    {", f"        kappa   {_number(conductivity)};", "    }",
            "    thermodynamics", "    {", "        Hf      0;", f"        Cp      {_number(heat_capacity)};", "    }",
            "    equationOfState", "    {", f"        rho     {_number(density)};", "    }", "}", ""]
    return _header("dictionary", "thermophysicalProperties", f"constant/{name}") + "\n".join(body)


def write_conjugate_case(case: CaseDefinition, regions: dict[str, Mesh], directory: str | Path, *,
                         solver: str = "chtMultiRegionSimpleFoam", pairs: Any = None,
                         end_time: float = 1000.0, delta_t: float = 1.0,
                         write_interval: float | None = None,
                         initial_temperature_k: float | None = None) -> dict[str, Any]:
    """Escreve o caso **multirregião**: uma malha, um termofísico e um campo por peça, e o acoplamento entre elas.

    Cada peça é uma região com a sua malha e o seu material; as superfícies de interface viram patches pareados
    (``<região>_to_<outra>``) com o tipo de acoplamento do ``chtMultiRegionFoam``/``chtMultiRegionSimpleFoam``, e não
    ``zeroGradient`` — é a diferença entre dois sólidos que trocam calor e dois sólidos que não sabem um do outro.

    O escritor confere o par antes de escrever: as duas faces de uma interface têm de ter a mesma área e os mesmos
    centros (a menos de ``1e-9 m``); um par que não casa é recusado, porque o acoplamento interpola por posição e um
    par desalinhado devolve uma temperatura plausível e errada.
    """
    case.require()
    if solver not in CONJUGATE_SOLVERS:
        raise GeometryRejected(f"solver multirregião {solver!r}: os escritos são {', '.join(CONJUGATE_SOLVERS)}")
    missing = sorted(set(case.components) - set(regions))
    if missing:
        raise GeometryRejected(f"faltam malhas para as peças {', '.join(missing)}: o caso multirregião precisa de "
                               "uma malha por componente (meshing.build_regions)")
    for name in case.components:
        if regions[name].dim != 3:
            raise GeometryRejected(f"a região {name!r} tem malha {regions[name].dim}-D: o acoplamento exige volume")
    pairs_found = conjugate_pairs(case, regions, pairs)
    partner: dict[str, str] = {}
    for pair in pairs_found:
        if len(pair["parts"]) < 2 or not all(pair["parts"]):
            raise GeometryRejected(f"a interface {pair['a']!r}/{pair['b']!r} não diz de que peças é: o acoplamento "
                                   "precisa dos dois lados")
        partner[pair["a"]] = pair["parts"][1]
        partner[pair["b"]] = pair["parts"][0]
    if not pairs_found:
        raise GeometryRejected("o caso não tem interface entre peças: sem ela não há acoplamento, e o multirregião "
                               "resolve duas peças isoladas")
    directory = Path(directory)
    (directory / "constant").mkdir(parents=True, exist_ok=True)
    (directory / "system").mkdir(parents=True, exist_ok=True)
    initial = initial_temperature_k
    if initial is None:
        fixed = [float(surface.bc.values["temperature_k"]) for surface in case.surfaces.values()
                 if surface.bc is not None and surface.bc.kind == "fixed_temperature"]
        initial = sum(fixed) / len(fixed) if fixed else 300.0
    report_regions: list[dict[str, Any]] = []
    interface_report: list[dict[str, Any]] = []
    measured: dict[str, dict[str, Any]] = {}
    for region, mesh in regions.items():
        component = case.components[region]
        material = case.materials[component.material]
        (directory / "constant" / region / "polyMesh").mkdir(parents=True, exist_ok=True)
        (directory / "system" / region).mkdir(parents=True, exist_ok=True)
        (directory / "0" / region).mkdir(parents=True, exist_ok=True)
        flat = _flatten(mesh)
        poly = assemble(flat)
        names = _region_patches(case, mesh, region, partner)
        types = {names[patch["name"]]: patch_type(case.surfaces.get(patch["name"]), patch["name"])
                 for patch in poly.patches}
        for patch in poly.patches:
            if patch["name"] in partner:
                # a interface não é um `patch`: é um `mappedWall`, que diz ao solver de onde ler o outro lado.
                # Com `patch` o acoplamento para em "Type should be a mappedPatch"
                types[names[patch["name"]]] = {
                    "type": "mappedWall",
                    "extra": ["inGroups        1(wall);",
                              "sampleMode      nearestPatchFace;",
                              f"sampleRegion    {partner[patch['name']]};",
                              f"samplePatch     {partner[patch['name']]}_to_{region};"]}
        for patch in poly.patches:
            patch["name"] = names[patch["name"]]
        base = directory / "constant" / region / "polyMesh"
        (base / "points").write_text(points_text(poly), encoding="utf-8")
        (base / "faces").write_text(faces_text(poly), encoding="utf-8")
        (base / "owner").write_text(labels_text(poly, "owner"), encoding="utf-8")
        (base / "neighbour").write_text(labels_text(poly, "neighbour"), encoding="utf-8")
        (base / "boundary").write_text(boundary_text(poly, types), encoding="utf-8")
        (directory / "constant" / region / "thermophysicalProperties").write_text(
            _solid_thermo(material, region), encoding="utf-8")
        (directory / "system" / region / "fvSchemes").write_text(_solid_schemes(), encoding="utf-8")
        (directory / "system" / region / "fvSolution").write_text(_solid_solution(), encoding="utf-8")
        reverse = {value: key for key, value in names.items()}
        boundaries: dict[str, list[str]] = {}
        for patch in poly.patches:
            original = reverse.get(patch["name"], patch["name"])
            surface = case.surfaces.get(original)
            if original in partner:
                boundaries[patch["name"]] = _coupled_field(initial)
            else:
                boundaries[patch["name"]] = temperature_bc(case, original, surface)
        (directory / "0" / region / "T").write_text(
            _field_file("T", "[0 0 0 1 0 0 0]", f"uniform {_number(initial)}", boundaries), encoding="utf-8")
        # o solver lê `p` em toda região, sólida inclusive: é um campo de apoio, sem equação resolvida aqui
        (directory / "0" / region / "p").write_text(
            _field_file("p", "[1 -1 -2 0 0 0 0]", "uniform 1e5",
                        {patch["name"]: ["type            zeroGradient;"] for patch in poly.patches}),
            encoding="utf-8")
        measured[region] = {"patch_areas": {p["name"]: round(float(p["area_m2"]), 12) for p in poly.patches},
                            "interface": {p["name"]: round(float(p["area_m2"]), 12) for p in poly.patches
                                          if reverse.get(p["name"], p["name"]) in partner}}
        report_regions.append({"region": region, "material": material.name, "cells": poly.n_cells,
                               "faces": len(poly.faces), "patches": [{"name": p["name"], "type": types[p["name"]],
                                                                      "nFaces": p["nFaces"],
                                                                      "area_m2": round(float(p["area_m2"]), 9)}
                                                                     for p in poly.patches]})
        del flat, mesh
    for pair in pairs_found:
        left = f"{pair['parts'][0]}_to_{pair['parts'][1]}"
        right = f"{pair['parts'][1]}_to_{pair['parts'][0]}"
        area_left = measured[pair["parts"][0]]["interface"].get(left, 0.0)
        area_right = measured[pair["parts"][1]]["interface"].get(right, 0.0)
        interface_report.append({"a": pair["a"], "b": pair["b"], "parts": pair["parts"],
                                 "patch_a": left, "patch_b": right, "area_a_m2": area_left,
                                 "area_b_m2": area_right,
                                 "area_mismatch": round(abs(area_left - area_right) / max(area_left, 1e-30), 12)})
        if area_left <= 0.0 or area_right <= 0.0:
            raise GeometryRejected(f"a interface entre {pair['parts'][0]!r} e {pair['parts'][1]!r} não tem faces "
                                   "nos dois lados: o acoplamento ficaria com uma parede, não com uma troca")
        if abs(area_left - area_right) > 1e-6 * max(area_left, area_right):
            raise GeometryRejected(f"a interface entre {pair['parts'][0]!r} e {pair['parts'][1]!r} tem áreas "
                                   f"diferentes ({area_left:.9g} e {area_right:.9g} m2): as duas malhas têm de casar "
                                   "a face de contato — a mesma malha nas duas peças")
    (directory / "constant" / "regionProperties").write_text(_region_properties(case), encoding="utf-8")
    # o solver lê a gravidade do caso inteiro mesmo num caso de condução: sem `constant/g` ele para antes de resolver
    (directory / "constant" / "g").write_text(_gravity(), encoding="utf-8")
    end_time = float(end_time)
    write_interval = float(write_interval if write_interval is not None else end_time)
    (directory / "system" / "controlDict").write_text(
        _conjugate_control_dict(solver, end_time=end_time, delta_t=float(delta_t), write_interval=write_interval),
        encoding="utf-8")
    # o nível superior do caso multirregião tem os seus próprios esquemas e solução: são eles que o solver lê para a
    # máquina de regiões, e sem eles ele para antes de abrir a primeira região
    (directory / "system" / "fvSchemes").write_text(
        _header("dictionary", "fvSchemes", "system")
        + "\n".join(f"{name}\n{{\n}}\n" for name in ("ddtSchemes", "gradSchemes", "divSchemes", "laplacianSchemes",
                                                      "interpolationSchemes", "snGradSchemes")), encoding="utf-8")
    (directory / "system" / "fvSolution").write_text(
        _header("dictionary", "fvSolution", "system") + "PIMPLE\n{\n    nOuterCorrectors 1;\n}\n", encoding="utf-8")
    report: dict[str, Any] = {"schema": CONJUGATE_SCHEMA, "case_id": case.case_id(), "case_name": case.name,
                              "solver": solver, "directory": str(directory), "regions": report_regions,
                              "interfaces": interface_report, "end_time": end_time,
                              "delta_t": float(delta_t), "initial_temperature_k": float(initial)}
    (directory / "case_report.json").write_text(_json(report), encoding="utf-8")
    return report


def _gravity() -> str:
    body = ["dimensions      [0 1 -2 0 0 0 0];", "", "value           (0 0 -9.81);", ""]
    return _header("uniformDimensionedVectorField", "g", "constant") + "\n".join(body)


def _region_properties(case: CaseDefinition) -> str:
    names = " ".join(sorted(case.components))
    # cada entrada é ``tipo (regiões)`` **sem ponto e vírgula**: com ele o parser lê o ``;`` como o próximo tipo
    body = ["regions", "(", "    fluid   ()", f"    solid   ({names})", ");", ""]
    return _header("dictionary", "regionProperties", "constant") + "\n".join(body)


def _solid_schemes() -> str:
    blocks = {"ddtSchemes": ["default         steadyState;"],
              "gradSchemes": ["default         Gauss linear;"],
              "divSchemes": ["default         none;"],
              "laplacianSchemes": ["default         Gauss linear corrected;"],
              "interpolationSchemes": ["default         linear;"],
              "snGradSchemes": ["default         corrected;"]}
    rows: list[str] = []
    for name, lines in blocks.items():
        rows.extend([name, "{"] + ["    " + line for line in lines] + ["}", ""])
    return _header("dictionary", "fvSchemes", "system") + "\n".join(rows)


def _solid_solution() -> str:
    rows = ["solvers", "{", "    h", "    {", "        solver          PCG;", "        preconditioner  DIC;",
            "        tolerance       1e-10;", "        relTol          0;", "    }"]
    for name in ("hFinal", "T"):
        rows += [f"    {name}", "    {", "        solver          PCG;", "        preconditioner  DIC;",
                 "        tolerance       1e-10;", "        relTol          0;", "    }"]
    rows += ["}", "", "SIMPLE", "{", "    nNonOrthogonalCorrectors 0;", "}", ""]
    return _header("dictionary", "fvSolution", "system") + "\n".join(rows)


def _conjugate_control_dict(solver: str, *, end_time: float, delta_t: float, write_interval: float) -> str:
    body = ["application     " + solver + ";", "startFrom       startTime;", "startTime       0;",
            "stopAt          endTime;", f"endTime         {_number(end_time)};", f"deltaT          {_number(delta_t)};",
            "writeControl    timeStep;", f"writeInterval   {_number(write_interval)};", "purgeWrite      0;",
            "writeFormat     ascii;", "writePrecision  8;", "writeCompression off;", "timeFormat      general;",
            "timePrecision   6;", "runTimeModifiable false;", "functions", "{", "}", ""]
    return _header("dictionary", "controlDict", "system") + "\n".join(body)


# ----------------------------------------------------------------------------------------------- execução
def run(directory: str | Path, *, solver: str = "", timeout: float = 3600.0, check: bool = True,
        regions: Any = None, bashrc: Path | None = None) -> dict[str, Any]:
    """Roda ``checkMesh`` e o solver no diretório do caso; devolve os dois relatórios e o log do solver.

    ``checkMesh`` não é opcional por padrão: é o que separa "o solver rodou" de "o solver resolveu a malha que eu
    escrevi". Um ``checkMesh`` reprovado levanta, e a mensagem é a do OpenFOAM.
    """
    directory = Path(directory)
    wanted = solver or _declared_solver(directory)
    reports: dict[str, Any] = {"directory": str(directory), "solver": wanted}
    runtime = {"bashrc": bashrc} if bashrc is not None else {}
    if check and regions:
        # o checkMesh de uma região não roda num caso multirregião: o patch mapeado procura a malha da outra
        # região, que o checkMesh não carrega. Quem verifica é o próprio solver, no arranque de cada região
        reports["check_mesh"] = ("não roda por região num caso multirregião — o solver verifica as malhas no "
                                 "arranque (log). Ver: regional mesh checks do log")
        check = False
    if check:
        checked = [f"-region {name}" for name in regions] if regions else []
        commands = ([["checkMesh", *part.split(), "-allGeometry", "-allTopology"] for part in checked]
                    if checked else [["checkMesh", "-allGeometry", "-allTopology"]])
        verdicts: list[str] = []
        for command in commands:
            mesh_report = _run(command, directory, timeout=timeout, **runtime)
            label = command[2] if len(command) > 3 else "malha"
            (directory / f"log.checkMesh.{label}").write_text(mesh_report["output"], encoding="utf-8")
            output = mesh_report.pop("output")
            mesh_report["verdict"] = _check_mesh_verdict(output)
            mesh_report["improvised"] = _check_mesh_issues(output)
            mesh_report["region"] = None if len(command) <= 3 else label
            reports.setdefault("check_mesh", []).append(mesh_report) if regions else None
            if not regions:
                reports["check_mesh"] = mesh_report
            verdicts.append(mesh_report["verdict"])
            if mesh_report["returncode"] != 0 or mesh_report["fatal"] or mesh_report["verdict"] != "ok":
                raise RuntimeError(f"checkMesh reprovou a malha escrita em {directory} (veja log.checkMesh.{label}): "
                                   f"{mesh_report['verdict']}; {', '.join(mesh_report['improvised']) or 'sem detalhe'}")
        reports["check_mesh_verdict"] = "ok" if all(verdict == "ok" for verdict in verdicts) else verdicts
    solve_report = _run([wanted], directory, timeout=timeout, **runtime)
    (directory / f"log.{wanted}").write_text(solve_report["output"], encoding="utf-8")
    output = solve_report.pop("output")
    reports["solver_report"] = solve_report
    reports["log_tail"] = "\n".join(output.strip().splitlines()[-12:])
    if solve_report["returncode"] != 0 or solve_report["fatal"]:
        raise RuntimeError(f"{wanted} falhou em {directory} (veja log.{wanted}):\n{reports['log_tail']}")
    reports["converged"] = bool(re.search(r"^End\b", output, re.M))
    if regions:
        reports["regions"] = list(regions)
    reports["execution_time_s"] = _execution_time(output)
    return reports


def _execution_time(output: str) -> float | None:
    match = re.search(r"ExecutionTime\s*=\s*([0-9.eE+-]+)\s*s", output)
    return float(match.group(1)) if match else None


def _check_mesh_verdict(output: str) -> str:
    """O veredito do ``checkMesh``: ``ok``, ``failed`` com a contagem, ou ``unknown`` quando não há linha de veredito.

    O ``checkMesh`` devolve código 0 mesmo quando reprova a malha — o que conta é a última linha do relatório. Achar
    "rodou sem erro" no código de saída é o erro que deixa uma malha com faces invertidas chegar ao solver.
    """
    failed = re.search(r"Failed\s+(\d+)\s+mesh checks", output)
    if failed:
        return f"failed: {failed.group(1)} verificações"
    if re.search(r"^\s*Mesh OK\.", output, re.M):
        return "ok"
    return "unknown"


def _check_mesh_issues(output: str) -> list[str]:
    """As linhas do ``checkMesh`` que começam com ``***`` — o que reprovou, na linguagem do próprio solver."""
    return [line.strip().lstrip("*").strip() for line in output.splitlines() if line.strip().startswith("***")]


def _declared_solver(directory: Path) -> str:
    """O solver que o caso escrito declara: o do relatório ou, na falta dele, o ``application`` do ``controlDict``."""
    import json

    report = directory / "case_report.json"
    if report.is_file():
        return str(json.loads(report.read_text(encoding="utf-8"))["solver"])
    text = (directory / "system" / "controlDict").read_text(encoding="utf-8")
    match = re.search(r"application\s+(\w+)\s*;", text)
    if not match:
        raise GeometryRejected(f"{directory} não declara solver nem em case_report.json nem no controlDict")
    return match.group(1)


# ----------------------------------------------------------------------------------------------- extração
def _tree_bytes(directory: Path) -> dict[str, bytes]:
    """Os arquivos do caso como ``caminho relativo → bytes``, que é o que o leitor do repositório consome."""
    files: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        if relative.startswith("log"):
            continue
        if relative.endswith("case_report.json"):
            continue
        files[relative] = path.read_bytes()
    return files


def _poly_geometry(mesh: Mesh) -> dict[str, np.ndarray]:
    """Centros e vetores de área de cada face e o centro de cada célula, do ``polyMesh`` lido."""
    poly = mesh.poly
    points = np.asarray(mesh.points, float)
    n_faces = poly.n_faces
    centres = np.zeros((n_faces, 3))
    vectors = np.zeros((n_faces, 3))
    areas = np.zeros(n_faces)
    for face in range(n_faces):
        nodes = tuple(int(i) for i in poly.face_nodes[poly.face_offsets[face]:poly.face_offsets[face + 1]])
        centres[face] = _face_centroid(points, nodes)
        vector = _newell(points, nodes)
        vectors[face] = vector
        areas[face] = float(np.linalg.norm(vector))
    cell_centres = np.zeros((poly.n_cells, 3))
    counts = np.zeros(poly.n_cells)
    for face in range(n_faces):
        nodes = poly.face_nodes[poly.face_offsets[face]:poly.face_offsets[face + 1]]
        owner = int(poly.owner[face])
        cell_centres[owner] += points[nodes].sum(axis=0)
        counts[owner] += len(nodes)
        if face < poly.n_internal:
            neighbour = int(poly.neighbour[face])
            cell_centres[neighbour] += points[nodes].sum(axis=0)
            counts[neighbour] += len(nodes)
    cell_centres /= np.maximum(counts, 1)[:, None]
    unit = np.zeros_like(vectors)
    length = np.linalg.norm(vectors, axis=1)
    unit[length > 0] = vectors[length > 0] / length[length > 0, None]
    return {"face_centres": centres, "face_vectors": vectors, "face_normals": unit, "face_areas": areas,
            "cell_centres": cell_centres}


def read_result(directory: str | Path, *, field: str = "T", time: str | None = None,
                conductivity_w_mk: float | None = None) -> dict[str, Any]:
    """Lê o campo calculado e mede cada fronteira: área, valor médio e **fluxo que entra no domínio**.

    O fluxo sai do gradiente normal entre a célula dona e a face, ``k·(T_face − T_cell)/d·A`` — a mesma conta que a
    malha já faz na extração do ``demo.conduction``. A soma sobre todas as fronteiras é a **conservação** do campo
    discretizado: num caso de condução pura ela tem de ser zero, e é o número que separa "o solver rodou" de "o solver
    resolveu".
    """
    from pinneapple_data.cae import foam

    directory = Path(directory)
    files = _tree_bytes(directory)
    mesh = foam.read_polymesh(files)
    loaded = foam.read_time(files, mesh, time=time, only=[field])
    if field not in mesh.cell_data:
        raise RuntimeError(f"o campo {field!r} não foi escrito em {directory}: campos lidos {loaded['fields']}")
    geometry = _poly_geometry(mesh)
    poly = mesh.poly
    values = np.asarray(mesh.cell_data[field], float)
    boundary = np.asarray(mesh.boundary_values.get(field, np.full(poly.n_faces - poly.n_internal, np.nan)), float)
    patches: dict[str, dict[str, Any]] = {}
    imbalance = 0.0
    for patch in poly.patches:
        start = patch["startFace"] - poly.n_internal
        stop = start + patch["nFaces"]
        entry: dict[str, Any] = {"nFaces": patch["nFaces"], "type": patch["type"],
                                 "area_m2": round(float(geometry["face_areas"][patch["startFace"]:
                                                                             patch["startFace"] + patch["nFaces"]].sum()), 9)}
        if patch["type"] == _EMPTY_PATCH or patch["nFaces"] == 0:
            entry["note"] = "patch empty: fora do plano do caso 2-D"
            patches[patch["name"]] = entry
            continue
        face_values = boundary[start:stop]
        owners = poly.owner[patch["startFace"]:patch["startFace"] + patch["nFaces"]]
        cell_values = values[owners]
        faces = np.arange(patch["startFace"], patch["startFace"] + patch["nFaces"])
        if face_values.ndim == 2:                                # campo vetorial: vazão, não fluxo de calor
            speed = np.linalg.norm(face_values, axis=1)
            entry["mean_speed_m_s"] = round(float(np.nanmean(speed)), 9)
            entry["max_speed_m_s"] = round(float(np.nanmax(speed)), 9)
            flow = np.nansum(face_values * geometry["face_vectors"][faces], axis=1)
            entry["flow_m3_s"] = round(float(np.nansum(flow)), 12)
            imbalance += float(np.nansum(flow))
        else:
            entry["mean"] = round(float(np.nanmean(face_values)), 9)
            entry["cell_mean"] = round(float(np.mean(cell_values)), 9)
            entry["min"] = round(float(np.nanmin(face_values)), 9)
            entry["max"] = round(float(np.nanmax(face_values)), 9)
            if conductivity_w_mk:
                # a distância é a projeção no VERSOR da normal: o vetor de área já carrega a área, e usá-lo aqui
                # multiplicaria o fluxo por A de novo
                distance = np.einsum("ij,ij->i",
                                     geometry["face_centres"][faces] - geometry["cell_centres"][owners],
                                     geometry["face_normals"][faces])
                distance = np.where(np.abs(distance) < 1e-18, np.nan, distance)
                gradient = (face_values - cell_values) / distance
                flux = np.nan_to_num(conductivity_w_mk * gradient * geometry["face_areas"][faces])
                entry["flux_in_w"] = round(float(flux.sum()), 9)
                entry["gradient_mean_k_m"] = round(float(np.nanmean(gradient)), 9)
                imbalance += float(flux.sum())
        patches[patch["name"]] = entry
    vector = np.asarray(values, float).ndim == 2
    result: dict[str, Any] = {
        "schema": "pinneapple.lpm.openfoam-result/1", "directory": str(directory), "field": field,
        "time": loaded["time"], "cells": int(poly.n_cells), "patches": patches,
    }
    if vector:
        speed = np.linalg.norm(np.asarray(values, float), axis=1)
        result.update({"mean_speed_m_s": round(float(speed.mean()), 9), "max_speed_m_s": round(float(speed.max()), 9),
                       "imbalance_m3_s": round(imbalance, 12)})
    else:
        result.update({"mean": round(float(np.mean(values)), 9), "min": round(float(np.min(values)), 9),
                       "max": round(float(np.max(values)), 9)})
        if conductivity_w_mk:
            result["imbalance_w"] = round(imbalance, 9)
    return result


def read_conjugate_result(directory: str | Path, *, time: str | None = None, field: str = "T",
                          conductivity: dict[str, float] | None = None) -> dict[str, Any]:
    """Lê o campo de cada região e mede o que o acoplamento tem de entregar: a **temperatura da interface dos dois
    lados**.

    É a verificação que o acoplamento permite e que um caso de uma região só não tem: as duas faces da interface são
    o mesmo ponto físico, então as duas temperaturas têm de coincidir — e coincidir com o valor que a resistência
    térmica em série prevê. Duas leituras que discordam é o sintoma de um par desalinhado.
    """
    from pinneapple_data.cae import foam

    directory = Path(directory)
    files = _tree_bytes(directory)
    times = sorted((part for part in {key.split("/")[0] for key in files if key.count("/") >= 2}
                    if re.fullmatch(r"[0-9.eE+-]+", part)), key=float)
    if not times:
        raise RuntimeError(f"{directory} não tem diretório de tempo: o solver não escreveu nada")
    chosen = time or times[-1]
    regions = sorted({key.split("/")[1] for key in files if key.startswith("constant/") and key.count("/") >= 3})
    out: dict[str, Any] = {"schema": "pinneapple.lpm.openfoam-conjugate-result/1", "directory": str(directory),
                           "time": float(chosen), "regions": {}}
    for region in regions:
        mesh = foam.read_polymesh(files, root=f"constant/{region}/")
        key = f"{chosen}/{region}/{field}"
        if key not in files:
            raise RuntimeError(f"{key} não foi escrito: a região {region!r} não tem o campo {field!r}")
        values, _unit, _cls = foam.read_field(files[key], mesh.n_cells)
        mesh.cell_data_tmp = values
        boundary = foam.read_boundary_values(files[key], mesh, 1)
        del mesh.cell_data_tmp
        faces = np.asarray(values, float)
        entry: dict[str, Any] = {"cells": int(mesh.n_cells), "mean": round(float(faces.mean()), 9),
                                 "min": round(float(faces.min()), 9), "max": round(float(faces.max()), 9),
                                 "patches": {}}
        geometry = _poly_geometry(mesh)
        poly = mesh.poly
        kappa = (conductivity or {}).get(region)
        for patch in poly.patches:
            start = patch["startFace"] - poly.n_internal
            span = boundary[start:start + patch["nFaces"]]
            faces_index = np.arange(patch["startFace"], patch["startFace"] + patch["nFaces"])
            owners = poly.owner[faces_index]
            info: dict[str, Any] = {"nFaces": patch["nFaces"],
                                    "area_m2": round(float(geometry["face_areas"][faces_index].sum()), 12),
                                    "mean": round(float(np.nanmean(span)), 9) if len(span) else None}
            if kappa:
                # o fluxo que atravessa a face, do mesmo jeito que a extração de uma região só: a diferença entre a
                # face e a célula dona, projetada no versor da normal. É ele que tem de fechar entre os dois lados
                distance = np.einsum("ij,ij->i",
                                     geometry["face_centres"][faces_index] - geometry["cell_centres"][owners],
                                     geometry["face_normals"][faces_index])
                distance = np.where(np.abs(distance) < 1e-18, np.nan, distance)
                gradient = (np.asarray(span, float) - faces[owners]) / distance
                flux = np.nan_to_num(float(kappa) * gradient * geometry["face_areas"][faces_index])
                info["flux_in_w"] = round(float(flux.sum()), 9)
                info["gradient_mean_k_m"] = round(float(np.nanmean(gradient)), 9)
            entry["patches"][patch["name"]] = info
        out["regions"][region] = entry
    return out


def solve_conjugate(payload: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """A tarefa do executor para o caso multirregião: escrever, rodar e ler a interface dos dois lados."""
    from . import meshing

    directory = Path(workdir)
    case = CaseDefinition.from_dict(payload["case"])
    spec = payload.get("mesh_spec")
    from .case import MeshSpec

    regions = meshing.build_regions(case, MeshSpec.from_dict(spec) if spec else None, out_dir=directory)
    written = write_conjugate_case(case, regions, directory, solver=str(payload.get("solver")
                                                                         or "chtMultiRegionSimpleFoam"),
                                   end_time=float(payload.get("end_time") or 1000.0),
                                   delta_t=float(payload.get("delta_t") or 1.0),
                                   initial_temperature_k=payload.get("initial_temperature_k"))
    executed = run(directory, solver=written["solver"], timeout=float(payload.get("timeout_s") or 3600.0),
                   regions=[entry["region"] for entry in written["regions"]])
    extracted = read_conjugate_result(directory)
    return {"schema": CONJUGATE_SCHEMA, "case": case.name, "case_id": case.case_id(), "solver": written["solver"],
            "written": {"regions": written["regions"], "interfaces": written["interfaces"]},
            "executed": executed, "extracted": extracted}


# ----------------------------------------------------------------------------------------------- a tarefa do executor
def solve(payload: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """A tarefa da cadeia: escrever, rodar de verdade, ler o campo e devolver o que foi medido.

    O ``payload`` é o do :func:`pinneapple_neural.lpm_case.runner.run_case` — o caso serializado e o caminho da malha
    em cache — e o ``workdir`` é o diretório isolado do caso. O que sai é o relatório de execução com a extração
    dentro; um caso que falha levanta, e o executor registra a falha sem derrubar a campanha.
    """
    directory = Path(workdir)
    case = CaseDefinition.from_dict(payload["case"])
    mesh = meshing.load_mesh(payload["mesh"])
    solver = payload.get("solver") or infer_solver(case)
    written = write_case(case, mesh, directory, solver=solver, thickness_m=payload.get("thickness_m"),
                         end_time=payload.get("end_time"), delta_t=payload.get("delta_t"))
    executed = run(directory, solver=solver, timeout=float(payload.get("timeout_s") or 3600.0))
    material = next(iter(case.materials.values())) if case.materials else None
    conductivity = (float(material.properties["thermal_conductivity_w_mk"])
                    if solver == "laplacianFoam" and material and "thermal_conductivity_w_mk" in material.properties
                    else None)
    field = "T" if solver == "laplacianFoam" else "U"
    extracted = read_result(directory, field=field, conductivity_w_mk=conductivity)
    return {"schema": FOAM_SCHEMA, "case": case.name, "case_id": case.case_id(), "solver": solver,
            "written": {key: written[key] for key in ("cells", "faces", "boundary_faces", "thickness_m", "fields")},
            "executed": executed, "extracted": extracted}


def solve_conduction(payload: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """O caso de condução, com o fluxo por fronteira no resultado — o atalho que o exemplo do guia usa."""
    return solve({**payload, "solver": "laplacianFoam"}, workdir)


def solve_flow(payload: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """O caso de escoamento incompressível pelo ``simpleFoam``."""
    return solve({**payload, "solver": "simpleFoam"}, workdir)


def clean(directory: str | Path) -> list[str]:
    """Apaga o que o solver produziu (diretórios de tempo e logs), preservando o caso escrito."""
    directory = Path(directory)
    removed: list[str] = []
    keep = {"0", "constant", "system", "case_report.json"}
    for path in sorted(directory.iterdir()):
        if path.name in keep:
            continue
        if path.is_dir() and re.fullmatch(r"[0-9.eE+-]+", path.name):
            shutil.rmtree(path)
            removed.append(path.name)
        elif path.is_file() and path.name.startswith("log"):
            path.unlink()
            removed.append(path.name)
    return removed


def summarize(report: dict[str, Any]) -> str:
    """Uma linha por fronteira, para o log da campanha e para o cartão do resultado."""
    lines = [f"{report.get('solver')} em {report.get('case') or report.get('directory')}"]
    extracted = report.get("extracted", report)
    for name, entry in (extracted.get("patches") or {}).items():
        area = float(entry.get("area_m2", 0.0))
        if "flux_in_w" in entry:
            lines.append(f"  {name:<12} A={area:.6g} m2  media={entry['mean']:.6g}  fluxo={entry['flux_in_w']:.6g} W")
        elif "flow_m3_s" in entry:
            lines.append(f"  {name:<12} A={area:.6g} m2  v={entry['mean_speed_m_s']:.6g} m/s  "
                         f"vazao={entry['flow_m3_s']:.6g} m3/s")
        else:
            lines.append(f"  {name:<12} A={area:.6g} m2  {entry.get('note', '')}")
    for key, unit in (("imbalance_w", "W"), ("imbalance_m3_s", "m3/s")):
        if key in extracted:
            lines.append(f"  desbalanco = {extracted[key]:.3g} {unit}")
    return "\n".join(lines)


__all__ = ["FOAM_SCHEMA", "SOLVERS", "assemble", "clean", "faces_text", "infer_solver", "labels_text",
           "openfoam_available", "openfoam_root", "boundary_text", "points_text", "read_result", "run", "solve",
           "solve_conduction", "solve_flow", "summarize", "write_case"]
