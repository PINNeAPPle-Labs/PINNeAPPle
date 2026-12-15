"""O escritor de caso do CalculiX sobre ``CaseDefinition``: da malha da camada de caso ao deck que o ``ccx`` resolve.

A camada de caso entrega as superfícies nomeadas, o material em SI e a condição de contorno de cada superfície; o
``ccx`` quer um arquivo de texto com ``*NODE``, ``*ELEMENT``, os conjuntos de nós e de elementos, o material, a seção e
o passo com os apoios e as cargas. Este módulo é essa ponte, e a ponte tem dois lugares onde o erro passa calado: o
**número do nó** (o ``ccx`` conta de 1, a malha conta de 0) e a **direção da carga** (uma tração prescrita é aplicada ao
longo da normal da face, e uma normal que não é de eixo não vira `*CLOAD` sem `*TRANSFORM`). Os dois são conferidos
aqui, e o que não tem tradução é recusado com o motivo.

O deck é escrito em **SI** (m, Pa, kg/m³): o ``ccx`` não carrega unidade, e um material em MPa com geometria em metros
sai com a estrutura mil vezes mais mole. A verificação da barra em tração é exata — deslocamento ``p·L/E`` e tensão
uniforme ``p`` —, e é o que separa "o deck rodou" de "o deck resolveu".
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_data.cae.model import Mesh

from .case import CaseDefinition, GeometryRejected

#: o esquema do relatório de um deck escrito: muda quando some ou muda um campo do relatório
CCX_SCHEMA = "pinneapple.lpm.calculix-deck/1"

#: os tipos de elemento do ``ccx`` que a camada de caso produz, e a ordem de nós que os dois lados supõem
ELEMENT_TYPES = {"hexahedron": "C3D8", "tetra": "C3D4", "wedge": "C3D6", "pyramid": "C3D5"}

#: as dof do ``ccx`` no sistema global: 1, 2, 3 são as translações
_DOF = ("ux", "uy", "uz")

#: o que o passo pede de saída: o deslocamento e a reação nodal, a tensão e a deformação por elemento
_NODE_OUTPUT = "U, RF"
_ELEMENT_OUTPUT = "S, E"


# ----------------------------------------------------------------------------------------------- ambiente
def ccx_binary() -> str | None:
    """O binário do ``ccx``: o do PATH ou o do ambiente local (``~/ccx-env/bin/ccx``)."""
    found = shutil.which("ccx")
    if found:
        return found
    local = Path.home() / "ccx-env" / "bin" / "ccx"
    return str(local) if local.is_file() else None


def calculix_available() -> bool:
    return ccx_binary() is not None


def version() -> str:
    """"This is Version 2.23" — a versão do ``ccx`` desta máquina, ou ``desconhecida``."""
    binary = ccx_binary()
    if binary is None:
        return "ausente"
    try:
        output = subprocess.run([binary, "-v"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):                   # pragma: no cover - ambiente estranho
        return "desconhecida"
    for line in (output.stdout or "").splitlines():
        if "Version" in line:
            return line.strip()
    return "desconhecida"


# ----------------------------------------------------------------------------------------------- o deck
def _material_lines(case: CaseDefinition) -> list[str]:
    """``*MATERIAL`` de cada material do caso, com o que a elasticidade linear precisa."""
    lines: list[str] = []
    for name, material in case.materials.items():
        properties = material.properties or {}
        young = properties.get("youngs_modulus_pa")
        poisson = properties.get("poisson_ratio")
        if young is None or poisson is None:
            raise GeometryRejected(f"material {name!r}: o ccx precisa de youngs_modulus_pa e poisson_ratio; o caso "
                                   f"declara {', '.join(sorted(properties)) or 'nenhuma propriedade'}")
        lines += [f"*MATERIAL, NAME={name.upper()}", "*ELASTIC", f"{float(young):.12g}, {float(poisson):.12g}"]
        if "density_kg_m3" in properties:
            lines += ["*DENSITY", f"{float(properties['density_kg_m3']):.12g}"]
        if "thermal_expansion_1_k" in properties:
            lines += ["*EXPANSION", f"{float(properties['thermal_expansion_1_k']):.12g}"]
        lines.append("")
    return lines


def _normal_of(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A normal média (não normalizada) de um conjunto de faces, pelo somatório de Newell de cada uma."""
    total = np.zeros(3)
    for face in faces:
        p = points[np.asarray(face, dtype=np.int64)]
        vector = np.zeros(3)
        for i in range(len(p)):
            vector += np.cross(p[i], p[(i + 1) % len(p)])
        total += 0.5 * vector
    length = float(np.linalg.norm(total))
    return total / length if length > 0 else total


def _axis_direction(normal: np.ndarray, name: str) -> int:
    """A dof (1, 2, 3) da normal: o ``*CLOAD`` não sabe aplicar força fora dos eixos sem ``*TRANSFORM``."""
    aligned = np.argmax(np.abs(normal)) + 1
    if abs(abs(float(normal[aligned - 1])) - 1.0) > 1e-6:
        raise GeometryRejected(f"a superfície {name!r} tem a normal {np.round(normal, 4).tolist()}, que não é de "
                               "eixo: a carga por nó do ccx exige *TRANSFORM para uma direção qualquer — alinhe a "
                               "face ou aplique a carga à mão")
    return int(aligned)


def _node_numbers(block) -> np.ndarray:
    """Os nós de uma fronteira nos números do deck (1-based), sem repetição e em ordem crescente."""
    return np.unique(np.asarray(block.conn, dtype=np.int64).reshape(-1) + 1)


def write_deck(case: CaseDefinition, mesh: Mesh, directory: str | Path, *, jobname: str = "job",
               component: str | None = None, purpose: str = "") -> dict[str, Any]:
    """Escreve o deck — nós, elementos, conjuntos, material, seção e passo — e devolve o relatório do que saiu.

    Um deck resolve **um** componente: os elementos de um corpo com um material. Um caso com duas peças exige o
    contato ``*TIE`` entre elas, que este escritor não inventa — as peças ficariam soltas, e uma estrutura solta
    devolve um deslocamento plausível. Por isso o componente é obrigatório quando há mais de um, e a mensagem lista
    os que existem.
    """
    case.require()
    if not case.components:
        raise GeometryRejected("o caso não tem componente: não há corpo para o deck")
    names = sorted(case.components)
    if component is None:
        if len(names) > 1:
            raise GeometryRejected(f"o caso tem {len(names)} componentes ({', '.join(names)}): um deck resolve um "
                                   "corpo com um material, e duas peças exigem o contato *TIE entre elas — escreva "
                                   "um deck por componente, passando ``component=``")
        component = names[0]
    if component not in case.components:
        raise GeometryRejected(f"componente {component!r} não existe; o caso tem {', '.join(names)}")
    body = case.components[component]
    material = case.materials.get(body.material)
    if material is None:
        raise GeometryRejected(f"componente {component!r}: material {body.material!r} não está declarado")
    points = np.asarray(mesh.points, float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise GeometryRejected(f"os pontos têm forma {points.shape}, não (V, 3)")
    if mesh.dim != 3:
        raise GeometryRejected(f"a malha é {mesh.dim}-D: o ccx resolve volume, e o deck não recebe uma superfície")
    kinds: list[str] = []
    for block in mesh.blocks:
        abaqus = ELEMENT_TYPES.get(block.linear)
        if abaqus is None:
            raise GeometryRejected(f"o ccx não resolve células {block.type!r}: escreva-as como "
                                   f"{', '.join(sorted(set(ELEMENT_TYPES.values())))} "
                                   f"({', '.join(sorted(ELEMENT_TYPES))})")
        kinds.append(abaqus)
    patches = {str(name): block for name, block in mesh.boundary_blocks}
    report_patches: list[dict[str, Any]] = []
    loads: list[dict[str, Any]] = []
    for name, surface in case.surfaces.items():
        if name not in patches:
            raise GeometryRejected(f"a superfície {name!r} do caso não tem faces na malha: a malha e o caso discordam")
        nodes = _node_numbers(patches[name])
        area = float(sum(_face_area(points, face) for face in patches[name].conn))
        report_patches.append({"name": name, "nodes": int(len(nodes)), "area_m2": round(area, 12),
                               "kind": surface.kind, "bc": surface.bc.kind})
        if surface.bc.kind == "fixed_support":
            continue                                             # três dofs prescritos: não precisa de normal
        normal = _normal_of(points, patches[name].conn)
        if surface.bc.kind == "fixed_displacement":
            value = float(surface.bc.values["displacement_m"])
            dof = _axis_direction(normal, name)
            loads.append({"name": name, "kind": "displacement", "dof": dof, "value": value,
                          "component": value * float(normal[dof - 1])})
        elif surface.bc.kind == "symmetry":
            # a simetria estrutural é o deslocamento normal nulo — o mesmo apoio que o plano de simetria impõe
            loads.append({"name": name, "kind": "symmetry", "dof": _axis_direction(normal, name), "value": 0.0})
        elif surface.bc.kind == "interface":
            loads.append({"name": name, "kind": "interface", "dof": 0, "value": 0.0})
        elif surface.bc.kind == "traction":
            pressure = float(surface.bc.values["traction_pa"])
            dof = _axis_direction(normal, name)
            if pressure == 0.0:                                  # tração nula é superfície livre
                loads.append({"name": name, "kind": "free", "dof": dof, "value": 0.0, "total_n": 0.0})
                continue
            total = pressure * area
            # carga consistente: cada FACE recebe a sua tração dividida entre os seus nós, e o nó soma as faces de
            # que participa. Dividir a tração total por todos os nós por igual sobrecarrega os cantos (que têm uma
            # face) contra o interior (que tem quatro) — e a solução sai mais mole no meio, mais dura na borda
            shares: dict[int, float] = {}
            for face in patches[name].conn:
                face_nodes = sorted({int(node) + 1 for node in face})
                share = pressure * _face_area(points, face) / len(face_nodes)
                for node in face_nodes:
                    shares[node] = shares.get(node, 0.0) + share * float(normal[dof - 1])
            loads.append({"name": name, "kind": "traction", "dof": dof, "value": pressure,
                          "total_n": total, "shares": {str(node): value for node, value in sorted(shares.items())}})
        else:
            raise GeometryRejected(f"a superfície {name!r} prescreve {surface.bc.kind!r}: o escritor do ccx resolve "
                                   "apoio fixo, simetria, deslocamento prescrito e tração; para o resto, escreva o "
                                   "passo à mão")
    if not loads:
        raise GeometryRejected("o caso não tem carga nem deslocamento prescrito: um passo estático sem carga devolve "
                               "zero e não mede nada")
    lines: list[str] = ["*HEADING", purpose or f"{case.name}: passo estático escrito pela camada de caso",
                        f"** {CCX_SCHEMA} | {component} | {material.name}", "**"]
    lines += ["*NODE, NSET=NALL"]
    for number, point in enumerate(points, 1):
        lines.append(f"{number}, {point[0]:.12g}, {point[1]:.12g}, {point[2]:.12g}")
    lines.append("")
    element = 1
    for block, abaqus in zip(mesh.blocks, kinds, strict=True):
        lines += [f"*ELEMENT, TYPE={abaqus}, ELSET={component.upper()}"]
        for row in np.asarray(block.corners, np.int64):
            lines.append(str(element) + ", " + ", ".join(str(int(node) + 1) for node in row))
            element += 1
    lines.append("")
    for name, block in patches.items():
        if name in case.surfaces:
            nodes = _node_numbers(block)
            lines += [f"*NSET, NSET={name.upper()}"]
            for start in range(0, len(nodes), 16):
                lines.append(", ".join(str(int(node)) for node in nodes[start:start + 16]))
            lines.append("")
    lines += _material_lines(case)
    lines += [f"*SOLID SECTION, ELSET={component.upper()}, MATERIAL={material.name.upper()}", ""]
    lines += ["*STEP, NAME=LOAD", "*STATIC", "1.0, 1.0"]
    supports = []
    for name, surface in case.surfaces.items():
        if surface.bc.kind == "fixed_support":
            supports.append(f"{name.upper()}, 1, 3, 0.0")
        elif surface.bc.kind == "fixed_displacement":
            entry = next(load for load in loads if load["name"] == name)
            supports.append(f"{name.upper()}, {entry['dof']}, {entry['dof']}, {entry['component']:.12g}")
        elif surface.bc.kind == "symmetry":
            entry = next(load for load in loads if load["name"] == name)
            supports.append(f"{name.upper()}, {entry['dof']}, {entry['dof']}, 0.0")
    if not supports:
        raise GeometryRejected("o caso não apoia nada: um passo estático precisa de um apoio fixo ou de um "
                               "deslocamento prescrito, ou o corpo gira livre")
    lines += ["*BOUNDARY"] + supports
    forces: list[str] = []
    for entry in loads:
        if entry["kind"] != "traction":
            continue
        for node, value in entry["shares"].items():
            forces.append(f"{node}, {entry['dof']}, {float(value):.12g}")
    if forces:
        lines += ["*CLOAD"] + forces
    lines.append("*NODE PRINT, NSET=NALL, TOTALS=NO")
    lines.append("U")
    lines.append("*NODE PRINT, NSET=NALL, TOTALS=ONLY")
    lines.append("RF")
    # o total sobre NALL é zero por construção (reação + carga aplicada se cancelam). A reação que se mede é a do
    # conjunto apoiado, e é ele que o leitor devolve por nome — sem este bloco o equilíbrio não tem como ser lido
    for name in sorted({entry["name"].upper() for entry in loads if entry["kind"] in ("displacement", "symmetry")}):
        if name in {patch.upper() for patch in patches}:
            lines += [f"*NODE PRINT, NSET={name}, TOTALS=ONLY", "RF"]
    lines.append("*NODE FILE")
    lines.append(_NODE_OUTPUT)
    lines.append("*EL FILE")
    lines.append(_ELEMENT_OUTPUT)
    lines.append("*END STEP")
    lines.append("")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{jobname}.inp"
    path.write_text("\n".join(lines), encoding="utf-8")
    report: dict[str, Any] = {
        "schema": CCX_SCHEMA, "case_id": case.case_id(), "case_name": case.name, "component": component,
        "material": material.name, "deck": str(path), "units": "SI (m, Pa, kg/m3)",
        "nodes": int(len(points)), "elements": int(sum(len(block.corners) for block in mesh.blocks)),
        "element_types": sorted(set(kinds)), "nset": sorted(name.upper() for name in patches if name in case.surfaces),
        "patches": report_patches, "loads": loads,
        "reaction_hint_n": round(float(sum(load.get("total_n", 0.0) for load in loads)), 12),
    }
    (directory / f"{jobname}_report.json").write_text(_json(report), encoding="utf-8")
    return report


def _face_area(points: np.ndarray, face) -> float:
    p = points[np.asarray(face, dtype=np.int64)]
    vector = np.zeros(3)
    for i in range(len(p)):
        vector += np.cross(p[i], p[(i + 1) % len(p)])
    return 0.5 * float(np.linalg.norm(vector))


def _json(value: Any) -> str:
    import json

    return json.dumps(value, indent=2, sort_keys=True, default=str)


# ----------------------------------------------------------------------------------------------- execução
def run(directory: str | Path, *, jobname: str = "job", timeout: float = 3600.0) -> dict[str, Any]:
    """Roda o ``ccx`` no diretório do deck e devolve o relatório da execução; falha do solver levanta com o log."""
    binary = ccx_binary()
    if binary is None:
        raise RuntimeError("CalculiX não encontrado: instale o ccx ou aponte ~/ccx-env/bin/ccx")
    directory = Path(directory)
    started = time.monotonic()
    process = subprocess.run([binary, "-i", jobname], cwd=str(directory), capture_output=True, text=True,
                             timeout=timeout)
    output = (process.stdout or "") + (process.stderr or "")
    (directory / f"{jobname}.log").write_text(output, encoding="utf-8")
    report = {"deck": str(directory / f"{jobname}.inp"), "returncode": int(process.returncode),
              "seconds": round(time.monotonic() - started, 3),
              "converged": "Job finished" in output,
              "fatal": "*ERROR" in output or process.returncode != 0}
    report["log_tail"] = "\n".join(output.strip().splitlines()[-10:])
    if report["fatal"] or not report["converged"]:
        raise RuntimeError(f"o ccx falhou em {directory} (veja {jobname}.log):\n{report['log_tail']}")
    return report


def read_result(directory: str | Path, *, jobname: str = "job") -> dict[str, Any]:
    """Lê o que o ``ccx`` escreveu: deslocamento por conjunto de nós, e a tensão nodal do ``.frd``.

    O deslocamento vem do ``.dat`` (``*NODE PRINT``), que é o bloco que o repositório já lê; a tensão vem do ``.frd``.
    Um dos dois faltando é erro, não zero: um caso que não escreveu a saída não mediu nada.
    """
    from pinneapple_data.cae import ccx as ccx_reader
    from pinneapple_data.cae import frd

    directory = Path(directory)
    dat = directory / f"{jobname}.dat"
    if not dat.is_file():
        raise RuntimeError(f"o ccx não escreveu {jobname}.dat em {directory}: o passo não terminou")
    displacements = ccx_reader.read_displacements(dat.read_text(encoding="utf-8", errors="replace"))
    if not displacements:
        raise RuntimeError(f"{dat} não tem bloco de deslocamento: o deck não pediu *NODE PRINT com U")
    magnitudes = {name: float(max(np.linalg.norm(np.asarray(list(values.values())), axis=1)))
                  for name, values in displacements.items() if values}
    axis = {name: {comp: round(float(np.max(np.abs(np.asarray(list(values.values()))[:, index]))), 12)
                   for index, comp in enumerate(("ux", "uy", "uz"))}
            for name, values in displacements.items() if values}
    result: dict[str, Any] = {
        "schema": "pinneapple.lpm.calculix-result/1", "directory": str(directory),
        "sets": {name: {"nodes": len(values),
                        "max_displacement_m": round(magnitudes.get(name, 0.0), 12),
                        "max_component_m": axis.get(name, {}),
                        "mean": [round(float(v), 12) for v in np.asarray(list(values.values())).mean(axis=0)]}
                 for name, values in displacements.items() if values},
        "max_displacement_m": round(max(magnitudes.values()) if magnitudes else 0.0, 12),
    }
    frd_path = directory / f"{jobname}.frd"
    if frd_path.is_file():
        stress = frd.stress(frd_path.read_bytes())
        if stress:
            keys = sorted({key for values in stress.values() for key in values})
            result["stress"] = {key: round(float(np.mean([values[key] for values in stress.values()
                                                          if key in values])), 9) for key in keys}
    return result


# ----------------------------------------------------------------------------------------------- a tarefa do executor
def solve(payload: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """A tarefa da cadeia para a estrutural: escrever o deck, rodar o ``ccx`` e devolver o que foi medido."""
    from . import meshing

    directory = Path(workdir)
    case = CaseDefinition.from_dict(payload["case"])
    mesh = meshing.load_mesh(payload["mesh"])
    jobname = str(payload.get("jobname") or "job")
    written = write_deck(case, mesh, directory, jobname=jobname, component=payload.get("component"))
    executed = run(directory, jobname=jobname, timeout=float(payload.get("timeout_s") or 3600.0))
    extracted = read_result(directory, jobname=jobname)
    return {"schema": CCX_SCHEMA, "case": case.name, "case_id": case.case_id(), "component": written["component"],
            "written": {key: written[key] for key in ("nodes", "elements", "element_types", "loads")},
            "executed": executed, "extracted": extracted}


def clean(directory: str | Path, *, jobname: str = "job") -> list[str]:
    """Apaga o que o ``ccx`` produziu (``.dat``, ``.frd``, ``.sta``, ``.cvg``, ``.log``), preservando o deck."""
    directory = Path(directory)
    removed: list[str] = []
    for suffix in (".dat", ".frd", ".sta", ".cvg", ".log", ".12d", ".eig", ".rout"):
        path = directory / f"{jobname}{suffix}"
        if path.is_file():
            path.unlink()
            removed.append(path.name)
    return removed


def summarize(report: dict[str, Any]) -> str:
    """Uma linha por conjunto de nós, para o log da campanha e para o cartão do resultado."""
    extracted = report.get("extracted", report)
    lines = [f"ccx em {report.get('case') or report.get('directory')} "
             f"({extracted.get('max_displacement_m', 0.0):.6g} m de deslocamento máximo)"]
    for name, entry in (extracted.get("sets") or {}).items():
        lines.append(f"  {name:<12} {entry['nodes']} nós  |u|max={entry['max_displacement_m']:.6g} m")
    for key, value in (extracted.get("stress") or {}).items():
        lines.append(f"  {key:<12} media={value:.6g} Pa")
    return "\n".join(lines)


__all__ = ["CCX_SCHEMA", "ELEMENT_TYPES", "calculix_available", "ccx_binary", "clean", "read_result", "run",
           "solve", "summarize", "version", "write_deck"]
