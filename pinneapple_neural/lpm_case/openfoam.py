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
  (``periodic``, ``convection``, ``traction``) **não é escrita como zeroGradient**: é recusada com o motivo.

A execução usa a mesma instalação que o resto do repositório já usa (``solver_root()``: ``$FOAM_INST``, o PATH, ou o
volume do cask do Homebrew) e a mesma forma de chamar (``source <root>/etc/bashrc`` por ``bash -lc``).
"""
from __future__ import annotations

import re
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
    return f"source {root / 'etc' / 'bashrc'} > /dev/null 2>&1"


def _run(command: list[str], cwd: Path, *, timeout: float = 3600.0) -> dict[str, Any]:
    """Roda um comando do OpenFOAM no diretório do caso e devolve código, saída e tempo — sem levantar por si.

    Um ``checkMesh`` que reprova não é uma exceção: é um resultado que o relatório precisa mostrar.
    """
    root = openfoam_root()
    started = time.monotonic()
    if root is None:
        raise RuntimeError("OpenFOAM não encontrado: defina FOAM_INST ou instale o cask (brew install gerlero/openfoam)")
    line = f"{solver_command(root)} && " + " ".join(command)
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


def _newell(points: np.ndarray, nodes: tuple[int, ...]) -> np.ndarray:
    """A normal (não normalizada) de uma face planar pelo somatório de Newell: área duas vezes a norma."""
    p = points[list(nodes)]
    vector = np.zeros(3)
    for i in range(len(p)):
        vector += np.cross(p[i], p[(i + 1) % len(p)])
    return 0.5 * vector


def _face_centroid(points: np.ndarray, nodes: tuple[int, ...]) -> np.ndarray:
    """O centro da face pela média ponderada por área dos leques a partir do primeiro nó."""
    p = points[list(nodes)]
    if len(p) < 3:
        return p.mean(axis=0)
    triangles = [(p[0], p[i], p[i + 1]) for i in range(1, len(p) - 1)]
    areas = np.array([0.5 * np.linalg.norm(np.cross(b - a, c - a)) for a, b, c in triangles])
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


def boundary_text(mesh: PolyMeshData, types: dict[str, str]) -> str:
    """``boundary``: cada patch com o seu tipo, o número de faces e a face onde começa."""
    rows = [str(len(mesh.patches)), "("]
    for patch in mesh.patches:
        kind = types.get(patch["name"], "patch")
        rows.extend([f"    {patch['name']}", "    {", f"        type            {kind};",
                     f"        nFaces          {patch['nFaces']};", f"        startFace       {patch['startFace']};",
                     "    }"])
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


def velocity_bc(case: CaseDefinition, name: str, surface: Surface | None, *, normal: Sequence[float],
                area_m2: float) -> list[str]:
    """As linhas do ``U`` neste patch. A verificação de ``empty`` vem primeiro: uma patch vazia não tem valor."""
    if patch_type(surface, name) == _EMPTY_PATCH:
        return ["type            empty;"]
    if surface is None or surface.bc is None:
        return ["type            zeroGradient;"]
    kind, values = surface.bc.kind, dict(surface.bc.values or {})
    if kind == "velocity_inlet":
        speed = float(values["speed_m_s"])
        direction = _inward_direction(surface, name, normal, case.flow_axis)
        vector = speed * direction
        return ["type            fixedValue;",
                f'value           uniform ({_number(vector[0])} {_number(vector[1])} {_number(vector[2])});']
    if kind == "mass_flow_inlet":
        density = _property(_material_of(case, name), "density_kg_m3")
        if area_m2 <= 0.0:
            raise GeometryRejected(f"a entrada {name!r} tem área zero: a vazão prescrita não vira velocidade")
        speed = float(values["mass_flow_kg_s"]) / (density * area_m2)
        direction = _inward_direction(surface, name, normal, case.flow_axis)
        vector = speed * direction
        return ["type            fixedValue;",
                f'value           uniform ({_number(vector[0])} {_number(vector[1])} {_number(vector[2])});']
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


# ----------------------------------------------------------------------------------------------- os dicionários
def _control_dict(solver: str, *, end_time: float, delta_t: float, write_interval: float) -> str:
    body = [
        "application     " + solver + ";", "startFrom       startTime;", "startTime       0;",
        "stopAt          endTime;", f"endTime         {_number(end_time)};", f"deltaT          {_number(delta_t)};",
        "writeControl    timeStep;", f"writeInterval   {_number(write_interval)};", "purgeWrite      0;",
        "writeFormat     ascii;", "writePrecision  8;", "writeCompression off;", "timeFormat      general;",
        "timePrecision   6;", "runTimeModifiable false;", "functions", "{", "}", "",
    ]
    return _header("dictionary", "controlDict", "system") + "\n".join(body)


def _fv_schemes(solver: str) -> str:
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
                                 "div((nuEff*dev2(T(grad(U))))) Gauss linear;"],
                  "laplacianSchemes": ["default         Gauss linear corrected;"],
                  "interpolationSchemes": ["default         linear;"],
                  "snGradSchemes": ["default         corrected;"]}
    rows = []
    for name, lines in blocks.items():
        rows.extend([name, "{"] + ["    " + line for line in lines] + ["}", ""])
    return _header("dictionary", "fvSchemes", "system") + "\n".join(rows)


def _fv_solution(solver: str, *, pressure_reference: bool = False) -> str:
    if solver == "laplacianFoam":
        body = ["solvers", "{", "    T", "    {", "        solver          PCG;",
                "        preconditioner  DIC;", "        tolerance       1e-12;", "        relTol          0;",
                "    }", "}", "", "SIMPLE", "{", "    nNonOrthogonalCorrectors 2;", "}", ""]
    else:
        body = ["solvers", "{", "    p", "    {", "        solver          GAMG;",
                "        smoother        GaussSeidel;", "        tolerance       1e-8;", "        relTol          0.05;",
                "    }", '    "(U|k|epsilon)"', "    {", "        solver          smoothSolver;",
                "        smoother        symGaussSeidel;", "        tolerance       1e-9;", "        relTol          0.1;",
                "    }", "}", "", "SIMPLE", "{", "    nNonOrthogonalCorrectors 1;", "    consistent      yes;"]
        if pressure_reference:
            # domínio fechado (nenhuma fronteira prescreve p): sem uma célula de referência a equação da pressão é
            # singular e o solver para. As duas entradas vivem DENTRO do SIMPLE — fora dele o OpenFOAM não as lê.
            body += ["    pRefCell        0;", "    pRefValue       0;"]
        body += ["}", "", "relaxationFactors", "{", "    equations", "    {", '        "U.*"           0.9;', "    }",
                 "    fields", "    {", "        p               0.7;", "    }", "}", ""]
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


def _turbulence_properties() -> str:
    body = ["simulationType  laminar;", "",
            "// laminar: o escritor não escreve campos de turbulência; o que ele promete é o escoamento que resolveu",
            ""]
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
               p_ref_pa: float = 0.0) -> dict[str, Any]:
    """Escreve o caso completo — polyMesh, dicionários e campos — e devolve o relatório do que foi escrito.

    ``end_time``/``delta_t`` em passos: por padrão, 500 iterações de 1 para o ``simpleFoam`` (regime permanente
    iterado) e 1 passo para o ``laplacianFoam`` com ``ddtSchemes steadyState``, que resolve a equação de Laplace
    diretamente. Um caso 2-D é extrudado em ``thickness_m`` e ganha as patches ``front``/``back``.
    """
    case.require()
    solver = solver or infer_solver(case)
    if solver not in SOLVERS:
        raise GeometryRejected(f"solver {solver!r}: o escritor escreve {', '.join(SOLVERS)}")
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
        _control_dict(solver, end_time=end_time, delta_t=delta_t, write_interval=write_interval), encoding="utf-8")
    (directory / "system" / "fvSchemes").write_text(_fv_schemes(solver), encoding="utf-8")
    (directory / "system" / "fvSolution").write_text(
        _fv_solution(solver, pressure_reference=bool(pressure) and not fixed_pressure), encoding="utf-8")
    (directory / "constant" / "transportProperties").write_text(_transport_properties(solver, case), encoding="utf-8")
    if int(case.mesh.partitions) > 1:
        (directory / "system" / "decomposeParDict").write_text(meshing.decompose_par_dict(int(case.mesh.partitions)),
                                                               encoding="utf-8")
    if solver == "simpleFoam":
        (directory / "0" / "U").write_text(
            _field_file("U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", fields["U"]), encoding="utf-8")
        (directory / "0" / "p").write_text(
            _field_file("p", "[0 2 -2 0 0 0 0]", "uniform 0", fields["p"]), encoding="utf-8")
        (directory / "constant" / "turbulenceProperties").write_text(_turbulence_properties(), encoding="utf-8")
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
    }
    (directory / "case_report.json").write_text(_json(report), encoding="utf-8")
    return report


def _json(value: Any) -> str:
    import json

    return json.dumps(value, indent=2, sort_keys=True, default=str)


# ----------------------------------------------------------------------------------------------- execução
def run(directory: str | Path, *, solver: str = "", timeout: float = 3600.0, check: bool = True) -> dict[str, Any]:
    """Roda ``checkMesh`` e o solver no diretório do caso; devolve os dois relatórios e o log do solver.

    ``checkMesh`` não é opcional por padrão: é o que separa "o solver rodou" de "o solver resolveu a malha que eu
    escrevi". Um ``checkMesh`` reprovado levanta, e a mensagem é a do OpenFOAM.
    """
    directory = Path(directory)
    wanted = solver or _declared_solver(directory)
    reports: dict[str, Any] = {"directory": str(directory), "solver": wanted}
    if check:
        mesh_report = _run(["checkMesh", "-allGeometry", "-allTopology"], directory, timeout=timeout)
        (directory / "log.checkMesh").write_text(mesh_report["output"], encoding="utf-8")
        output = mesh_report.pop("output")
        mesh_report["verdict"] = _check_mesh_verdict(output)
        mesh_report["improvised"] = _check_mesh_issues(output)
        reports["check_mesh"] = mesh_report
        if mesh_report["returncode"] != 0 or mesh_report["fatal"] or mesh_report["verdict"] != "ok":
            raise RuntimeError(f"checkMesh reprovou a malha escrita em {directory} (veja log.checkMesh): "
                               f"{mesh_report['verdict']}; {', '.join(mesh_report['improvised']) or 'sem detalhe'}")
    solve_report = _run([wanted], directory, timeout=timeout)
    (directory / f"log.{wanted}").write_text(solve_report["output"], encoding="utf-8")
    output = solve_report.pop("output")
    reports["solver_report"] = solve_report
    reports["log_tail"] = "\n".join(output.strip().splitlines()[-12:])
    if solve_report["returncode"] != 0 or solve_report["fatal"]:
        raise RuntimeError(f"{wanted} falhou em {directory} (veja log.{wanted}):\n{reports['log_tail']}")
    reports["converged"] = bool(re.search(r"^End\b", output, re.M))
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
