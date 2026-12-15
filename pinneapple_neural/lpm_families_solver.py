"""Famílias de alta fidelidade: a referência é o solver, não uma fórmula.

As outras cinquenta e nove famílias do catálogo aprendem uma referência que este repositório **escreve** — uma forma
fechada, uma série, ou um solver pequeno em numpy. Isso é honesto e é rápido, mas não é o que a a commercial physics-AI platform faz: lá o
alvo de um modelo de CFD é um campo que saiu de um solver de CFD. A diferença não é de estilo, é de substância — um
modelo ajustado a uma fórmula aprendeu a fórmula, e o erro que ele tem é o erro da fórmula, que ninguém mediu.

Estas famílias fecham essa distância: cada projeto é **resolvido** pelo solver que a indústria usa, e o campo que o
modelo aprende é o que ele escreveu. A terceira fonte de campo resolvido é uma campanha nossa, lida do dataset que ela
escreveu (:mod:`pinneapple_neural.lpm_real_reservoir`).

| família | solver | caso | campo |
|---|---|---|---|
| ``pp_channelbump`` | OpenFOAM ``simpleFoam``, laminar | canal 2-D com um degrau na parede inferior | ``cp`` e ``|U|`` na parede |
| ``pp_contact2d`` | CalculiX ``ccx`` | bloco plano em contato com uma base rígida | pressão de contato na interface |

Três consequências, e todas mudam o pipeline:

* **o dataset custa segundos por projeto, não milissegundos.** É por isso que o ``break-even`` existe e por que ele
  passa a dar um número em vez de "nunca paga";
* **a referência tem o seu próprio erro.** Uma malha grossa não é a equação: :meth:`ChannelBump.mesh_convergence`
  resolve o mesmo projeto em duas resoluções e devolve a diferença, que é o piso de erro abaixo do qual um held-out
  não significa nada;
* **o resultado é cacheado em disco** por projeto, com a assinatura do caso na chave: a mesma chamada não resolve duas
  vezes, e a campanha pode ser retomada sem pagar de novo o que já foi pago.

Se o solver não está instalado, a família **recusa** — com a mensagem que diz o que instalar — em vez de cair em
silêncio para uma aproximação. Uma família que devolve um número quando o solver está ausente é pior do que uma
família que não roda.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["P5_FAMILIES", "AirfoilRans", "ChannelBump", "ContactBlock", "openfoam_available", "calculix_available",
           "solver_root"]

#: onde o cache de solves mora: um diretório por projeto, nomeado pela assinatura do caso
CACHE_ENV = "PINNEAPPLE_LPM_SOLVER_CACHE"
#: segundos que um caso pode levar antes de ser considerado travado
CASE_TIMEOUT_S = 900.0
#: versão do escritor de casos: entra na assinatura do cache, e mudá-la invalida o que já foi resolvido
CASE_VERSION = 11
#: teto de iterações do `simpleFoam` na cavidade: acima disto o resíduo não cai e o caso é reprovado
ITERATIONS_CAVITY = 20000


# ------------------------------------------------------------------------------------------- onde os solvers estão
def solver_root() -> Path | None:
    """A instalação do OpenFOAM: ``$FOAM_INST``, o PATH, ou o volume do cask do Homebrew.

    O cask ``gerlero`` monta a distribuição em ``/Volumes/OpenFOAM-<versão>``, que é um DMG: existe enquanto o volume
    estiver montado, e não existe depois de um reboot. Procurar nos três lugares é o que faz a família funcionar tanto
    numa instalação por `apt`/`brew` quanto no app do macOS, sem configuração.
    """
    environment = os.environ.get("FOAM_INST") or os.environ.get("WM_PROJECT_DIR")
    if environment and Path(environment).is_dir():
        return Path(environment)
    found = shutil.which("blockMesh")
    if found:
        # <root>/platforms/<arch>/bin/blockMesh -> <root>
        return Path(found).resolve().parents[3]
    for candidate in sorted(Path("/Volumes").glob("OpenFOAM-*"), reverse=True):
        if (candidate / "etc" / "bashrc").is_file():
            return candidate
    return None


def openfoam_available() -> bool:
    root = solver_root()
    return bool(root and (root / "etc" / "bashrc").is_file())


def calculix_available() -> bool:
    return shutil.which("ccx") is not None or (Path.home() / "ccx-env" / "bin" / "ccx").is_file()


#: a versão de cada solver, lida uma vez: entra na assinatura do cache de casos e no cartão
_SOLVERS: dict[str, str] | None = None


def _ccx_version(binary: str) -> str:
    """A versão que o ``ccx`` imprime com ``-v`` ("This is Version 2.23"), ou ``desconhecida``."""
    try:
        saida = subprocess.run([binary, "-v"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return "desconhecida"
    for linha in saida.splitlines():
        if "Version" in linha:
            return linha.strip()
    return "desconhecida"


def solver_versions() -> dict[str, str]:
    """A versão de cada solver que escreve os campos — a metade que faltava da reprodutibilidade.

    O `CASE_VERSION` guarda a versão do **escritor de casos**; ele nada diz sobre o solver instalado. Sem isto, duas
    instalações de OpenFOAM diferentes assinam o mesmo cache e o mesmo cartão, e uma rodada de 2027 que reproduza o
    acervo de 2026 não tem como saber que reproduziu outro solver. Lida uma vez por processo e nunca inventada: o
    que não se consegue ler entra como ``desconhecida``, que é diferente de um número.
    """
    global _SOLVERS
    if _SOLVERS is not None:
        return _SOLVERS
    versoes: dict[str, str] = {}
    raiz = solver_root()
    if raiz is not None:
        versao = None
        bashrc = raiz / "etc" / "bashrc"
        if bashrc.is_file():
            for linha in bashrc.read_text(encoding="utf-8", errors="replace").splitlines():
                if linha.strip().startswith("export WM_PROJECT_VERSION="):
                    versao = linha.split("=", 1)[1].strip().strip("\"'")
                    break
        versoes["openfoam"] = versao or raiz.name
    if calculix_available():
        try:
            versoes["calculix"] = _ccx_version(_ccx())
        except RuntimeError:
            versoes["calculix"] = "desconhecida"
    _SOLVERS = versoes
    return versoes


def _ccx() -> str:
    found = shutil.which("ccx")
    if found:
        return found
    local = Path.home() / "ccx-env" / "bin" / "ccx"
    if local.is_file():
        return str(local)
    raise RuntimeError("CalculiX não encontrado: instale o ccx (ou aponte ~/ccx-env/bin/ccx)")


class CaseNotConverged(RuntimeError):
    """O solver rodou e parou sem convergir: o campo existe, é finito, e não é referência de nada."""


def _cache_root() -> Path:
    return Path(os.environ.get(CACHE_ENV) or Path.home() / ".cache" / "pinneapple" / "lpm-solvers")


def _signature(payload: dict[str, Any]) -> str:
    """A chave do cache de um caso: o que ele é, **com que escritor e com que solver** ele foi resolvido.

    As versões dos solvers entram aqui, e não em cada chamada: são o que muda o campo sem mudar o caso, e um cache que
    as ignora serve um campo de outra instalação como se fosse o desta.
    """
    return hashlib.sha256(json.dumps({**payload, "solvers": solver_versions()},
                                     sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _run(command: list[str], cwd: Path, *, shell_prefix: str = "", timeout: float = CASE_TIMEOUT_S) -> str:
    """Roda um comando no diretório do caso e devolve a saída; erro fatal do solver vira exceção com o log."""
    if shell_prefix:
        line = f"{shell_prefix} && " + " ".join(command)
        process = subprocess.run(["bash", "-lc", line], cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    else:
        process = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    output = (process.stdout or "") + (process.stderr or "")
    if process.returncode != 0 or "FOAM FATAL" in output:
        raise RuntimeError(f"{' '.join(command)} falhou em {cwd}:\n{output[-2000:]}")
    return output


def _parse_cpe4(deck: str) -> tuple[np.ndarray, np.ndarray]:
    """Os nós e os elementos CPE4 lidos do texto do deck, na ordem — o que o ``ccx`` vai ler, não uma segunda cópia.

    Devolve ``(nodes (N,3), elements (E,4))`` com os ids do deck. Só as seções ``*NODE`` e ``*ELEMENT, TYPE=CPE4``
    contam: ``*NODE PRINT`` é saída, não malha, e um ``*ELEMENT`` de outro tipo não é o elemento que a família mede.
    """
    nodes: list[list[float]] = []
    elements: list[list[int]] = []
    mode = ""
    for line in deck.splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith("*"):
            upper = text.upper()
            if upper.startswith("*NODE") and "PRINT" not in upper and "FILE" not in upper:
                mode = "node"
            elif upper.startswith("*ELEMENT") and "CPE4" in upper:
                mode = "element"
            else:
                mode = ""
            continue
        tokens = text.split(",")
        if mode == "node" and len(tokens) >= 3:
            nodes.append([float(tokens[1]), float(tokens[2]), float(tokens[3]) if len(tokens) > 3 else 0.0])
        elif mode == "element" and len(tokens) >= 5:
            elements.append([int(float(t)) for t in tokens[1:5]])
    return np.asarray(nodes, dtype=float), np.asarray(elements, dtype=int)


# ==================================================================== pp_channelbump: CFD de verdade (OpenFOAM)
class ChannelBump(FieldFamily):
    """Canal 2-D com um degrau na parede inferior, resolvido por OpenFOAM: o campo é o que o solver escreveu.

    O caso é o de um escoamento laminar incompressível em um canal cuja parede inferior sobe e desce — um obstáculo
    retangular que o fluido tem de contornar. A pergunta é a que um projeto faz: **quanto a parede sente** — a pressão
    que o degrau carrega e a velocidade que o fluido tem junto dela. O campo que o modelo aprende é ``cp`` e ``|U|``
    nos pontos da parede, e os dois saem do ``simpleFoam``.

    O que esta família **não** contém: turbulência (o regime é laminar, Re abaixo de ~800), a terceira dimensão (a
    fatia é de 1 mm com patches ``empty``), a transferência de calor, e a esteira turbulenta que um degrau real tem. E
    não contém a malha: :meth:`mesh_convergence` mede a diferença entre duas resoluções, e esse número é o piso de
    erro da referência — sem ele, um held-out de 0,02 pode estar medindo a malha, não o modelo.
    """

    name = "pp_channelbump"
    title = "Canal com degrau (OpenFOAM simpleFoam): Cp e velocidade na parede"
    domain = "fluids / CFD laminar incompressível, OpenFOAM simpleFoam"
    dim = 2
    field_names = ("cp", "speed_m_s")
    field_units = ("-", "m/s")
    field_scale = (1.0, 0.1)
    characteristic_length_m = 0.05
    n_points = 48
    tolerance = 0.05
    equations = EQUATIONS["pp_channelbump"]
    #: o canal tem tamanho fixo; o que varia é o obstáculo e o escoamento
    geometry_params = {"blockage": (0.10, 0.40), "bump_length_ratio": (0.5, 2.0)}
    operating_params = {"inlet_velocity_m_s": (0.02, 0.15), "reynolds": (60.0, 300.0)}
    reference = Reference(
        name="steady 2-D laminar incompressible Navier-Stokes solved by OpenFOAM simpleFoam",
        citation=("OpenFOAM v2606 (openfoam.com), simpleFoam with the SIMPLE algorithm; Patankar (1980), Numerical "
                  "Heat Transfer and Fluid Flow, ch. 6; Ferziger & Perić, Computational Methods for Fluid Dynamics "
                  "(4th ed., 2020) ch. 5 and 7"),
        assumptions=("regime laminar e estacionário: sem modelo de turbulência, Re até 800",
                     "bidimensional: a fatia tem 1 mm de espessura e os patches são ``empty``",
                     "fluido newtoniano e incompressível, com viscosidade constante",
                     "sem transferência de calor e sem efeitos de parede além do no-slip"),
        implements="solver",
    )

    # -- geometria -----------------------------------------------------------------------------------------------
    def channel_height(self) -> float:
        """A altura do canal, em metros: o comprimento de referência é este, e o bloqueio é relativo a ele."""
        return 0.02

    def _shape(self, spec: DesignSpec) -> dict[str, float]:
        height = self.channel_height()
        blockage = float(spec.geometry["blockage"])
        return {"H": height, "b": blockage * height, "lb": float(spec.geometry["bump_length_ratio"]) * height,
                "x0": 3.0 * height, "L": 10.0 * height}

    def _kinematics(self, spec: DesignSpec) -> dict[str, float]:
        """A viscosidade vem do Reynolds que o projeto pede: ``nu = U H / Re``."""
        speed = float(spec.operating["inlet_velocity_m_s"])
        reynolds = float(spec.operating["reynolds"])
        return {"U0": speed, "nu": speed * self.channel_height() / reynolds}

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        return {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}

    def validate(self, spec: DesignSpec) -> str:
        shape, flow = self._shape(spec), self._kinematics(spec)
        if shape["b"] <= 0.0 or shape["lb"] <= 0.0:
            return "o degrau não tem altura ou comprimento"
        if shape["x0"] + shape["lb"] >= 9.0 * shape["H"]:
            return "o degrau encosta na saída: não há esteira a medir"
        if not 10.0 <= float(spec.operating["reynolds"]) <= 350.0:
            return (f"Re = {spec.operating['reynolds']:.0f} fora da faixa desta família: acima de ~300 o escoamento "
                    f"atrás do degrau desprende vórtices e um solve estacionário não é o escoamento")
        if flow["nu"] <= 0.0:
            return "viscosidade não positiva"
        if not openfoam_available():
            return ("OpenFOAM não encontrado: instale o OpenFOAM (cask gerlero no macOS, apt no Linux) ou aponte "
                    "FOAM_INST para a instalação")
        return ""

    # -- o caso OpenFOAM -----------------------------------------------------------------------------------------
    def _case_files(self, spec: DesignSpec, *, cells: tuple[int, int, int, int] | None = None) -> dict[str, str]:
        """Os dicionários do caso, escritos a partir do projeto. ``cells`` permite refinar sem mudar a geometria."""
        shape, flow = self._shape(spec), self._kinematics(spec)
        height, bump, length_bump = shape["H"], shape["b"], shape["lb"]
        x0, length = shape["x0"], shape["L"]
        thickness = 0.001
        nx1, nx2, nx3, ny = cells or (56, 40, 100, 32)
        ny1 = max(4, round(ny * bump / height))

        xs = [0.0, x0, x0 + length_bump, length]
        ys = [0.0, bump, height]
        blocks = [
            (xs[0], xs[1], ys[0], ys[1], nx1, ny1),
            (xs[0], xs[1], ys[1], ys[2], nx1, ny - ny1),
            (xs[1], xs[2], ys[1], ys[2], nx2, ny - ny1),
            (xs[2], xs[3], ys[0], ys[1], nx3, ny1),
            (xs[2], xs[3], ys[1], ys[2], nx3, ny - ny1),
        ]
        corners = sorted({(a, c) for (a, _, c, _, _, _) in blocks} | {(b_, c) for (_, b_, c, _, _, _) in blocks}
                         | {(a, d) for (a, _, _, d, _, _) in blocks} | {(b_, d) for (_, b_, _, d, _, _) in blocks})
        index = {point: i for i, point in enumerate(corners)}
        count = len(corners)
        vertices = [f"({x} {y} 0)" for (x, y) in corners] + [f"({x} {y} {thickness})" for (x, y) in corners]
        hexes = []
        for (xa, xb, ya, yb, nxb, nyb) in blocks:
            a, c, d, e = index[(xa, ya)], index[(xb, ya)], index[(xb, yb)], index[(xa, yb)]
            # a grade de cada bloco empurra as células para o lado de onde o campo é lido: no piso, para baixo; nas
            # faixas de cima, para a face do degrau. Sem isso a diferença entre duas malhas fica em 5 %, que é maior
            # que qualquer held-out que se queira medir
            grade = 0.45 if ya == 0.0 else 2.2
            hexes.append(f"hex ({a} {c} {d} {e} {a + count} {c + count} {d + count} {e + count}) "
                         f"({nxb} {nyb} 1) simpleGrading (1 {grade} 1)")

        def covered(xa: float, xb: float, ya: float, yb: float, side: str) -> bool:
            if side in ("left", "right"):
                edge = xa if side == "left" else xb
                return any((b_[0] == edge if side == "right" else b_[1] == edge)
                           and b_[2] <= ya + 1e-12 and b_[3] >= yb - 1e-12 for b_ in blocks)
            edge = ya if side == "bottom" else yb
            return any((b_[3] == edge if side == "bottom" else b_[2] == edge)
                       and b_[0] <= xa + 1e-12 and b_[1] >= xb - 1e-12 for b_ in blocks)

        inlet, outlet, walls = [], [], []
        for (xa, xb, ya, yb, _, _) in blocks:
            for side in ("left", "right", "bottom", "top"):
                if covered(xa, xb, ya, yb, side):
                    continue
                if side == "left":
                    face = [index[(xa, ya)], index[(xa, yb)], index[(xa, yb)] + count, index[(xa, ya)] + count]
                    (inlet if abs(xa) < 1e-12 else walls).append(face)
                elif side == "right":
                    face = [index[(xb, ya)], index[(xb, yb)], index[(xb, yb)] + count, index[(xb, ya)] + count]
                    (outlet if abs(xb - length) < 1e-12 else walls).append(face)
                elif side == "bottom":
                    walls.append([index[(xa, ya)], index[(xb, ya)], index[(xb, ya)] + count, index[(xa, ya)] + count])
                else:
                    walls.append([index[(xa, yb)], index[(xb, yb)], index[(xb, yb)] + count, index[(xa, yb)] + count])

        sensors = np.concatenate([self._sensor_points(spec), self._reference_points(spec)])
        probe_text = " ".join(f"({x:.6f} {y:.6f} {thickness / 2:.6f})" for x, y in sensors)
        header = ("FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {obj};\n}}\n")
        block_mesh = (header.format(cls="dictionary", obj="blockMeshDict") +
                      "scale 1;\nvertices\n(\n" + "\n".join(vertices) + "\n);\nblocks\n(\n" + "\n".join(hexes) +
                      "\n);\ndefaultPatch\n{\n    name frontAndBack;\n    type empty;\n}\nboundary\n(\n" +
                      self._patch("inlet", "patch", inlet) + self._patch("outlet", "patch", outlet) +
                      self._patch("walls", "wall", walls) + ");\n")
        velocity = (header.format(cls="volVectorField", obj="U") +
                    "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n" +
                    f"    inlet {{ type fixedValue; value uniform ({flow['U0']} 0 0); }}\n"
                    "    outlet { type zeroGradient; }\n    walls { type noSlip; }\n"
                    "    frontAndBack { type empty; }\n}\n")
        pressure = (header.format(cls="volScalarField", obj="p") +
                    "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
                    "    inlet { type zeroGradient; }\n    outlet { type fixedValue; value uniform 0; }\n"
                    "    walls { type zeroGradient; }\n    frontAndBack { type empty; }\n}\n")
        transport = (header.format(cls="dictionary", obj="transportProperties") +
                     f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {flow['nu']};\n")
        turbulence = header.format(cls="dictionary", obj="turbulenceProperties") + "simulationType laminar;\n"
        control = (header.format(cls="dictionary", obj="controlDict") + """
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         2000;
deltaT          1;
writeControl    timeStep;
writeInterval   1000;
writeFormat     ascii;
writePrecision  8;
runTimeModifiable true;

functions
{
    probes
    {
        type            probes;
        libs            ("libsampling.so");
        writeControl    writeTime;
        fields          (p U);
        probeLocations  ( __PROBES__ );
    }
}
""".replace("__PROBES__", probe_text))
        schemes = header.format(cls="dictionary", obj="fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss limitedLinearV 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""
        solution = header.format(cls="dictionary", obj="fvSolution") + """
solvers
{
    p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-10; relTol 0.01; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.01; }
}
SIMPLE { nNonOrthogonalCorrectors 1; residualControl { p 1e-4; U 1e-5; } }
relaxationFactors { fields { p 0.2; } equations { U 0.5; } }
"""
        return {"system/blockMeshDict": block_mesh, "0/U": velocity, "0/p": pressure,
                "constant/transportProperties": transport, "constant/turbulenceProperties": turbulence,
                "system/controlDict": control, "system/fvSchemes": schemes, "system/fvSolution": solution}

    @staticmethod
    def _patch(name: str, kind: str, faces: list[list[int]]) -> str:
        body = "\n".join("            (" + " ".join(str(v) for v in face) + ")" for face in faces)
        return f"    {name}\n    {{\n        type {kind};\n        faces\n        (\n{body}\n        );\n    }}\n"

    def _sensor_points(self, spec: DesignSpec) -> np.ndarray:
        """O contorno do degrau — face de barlavento, topo e face de sotavento —, em ordem.

        É o corpo, não a parede do canal: três segmentos, e as normais dizem qual é qual. O arrasto de forma do
        obstáculo é a integral de pressão nas duas faces verticais, e para isso as duas têm de estar no campo. Os
        pontos ficam 10 µm **dentro** do fluido: a sonda do OpenFOAM interpola na célula que contém o ponto, e um ponto
        exatamente sobre a face não pertence a célula nenhuma.
        """
        shape = self._shape(spec)
        shallow = self.n_points // 4
        broad = self.n_points - 2 * shallow
        # o recuo é uma fração da menor célula da região: um ponto a 10 µm da face cai numa célula cuja espessura é
        # décimos de milímetro, e um ponto exatamente no canto não pertence a célula nenhuma — a sonda devolve lixo
        cells_x = shape["lb"] / 28.0
        cells_y = shape["b"] / max(4.0, round(24 * shape["b"] / shape["H"]))
        inset = 0.25 * min(cells_x, cells_y)
        start, stop = 0.02 * shape["b"], 0.98 * shape["b"]
        upstream = np.stack([np.full(shallow, shape["x0"] - inset),
                             np.linspace(start, stop, shallow)], axis=1)
        top = np.stack([np.linspace(shape["x0"] + 0.02 * shape["lb"], shape["x0"] + 0.98 * shape["lb"], broad),
                        np.full(broad, shape["b"] + inset)], axis=1)
        downstream = np.stack([np.full(shallow, shape["x0"] + shape["lb"] + inset),
                               np.linspace(stop, start, shallow)], axis=1)
        return np.concatenate([upstream, top, downstream])

    def _reference_points(self, spec: DesignSpec) -> np.ndarray:
        """Dois pontos longe do degrau, no piso: a pressão deles é a referência local do coeficiente."""
        shape = self._shape(spec)
        return np.asarray([[1.0 * shape["H"], 0.25 * shape["b"]],
                           [9.0 * shape["H"], 0.25 * shape["b"]]])

    def _segment_masks(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Quais pontos são de qual face: é o que dá sentido à integral de pressão."""
        count = len(points)
        shallow = count // 4
        masks = np.zeros((count, 3), dtype=bool)
        masks[:shallow, 0] = True                    # barlavento
        masks[shallow:count - shallow, 1] = True     # topo
        masks[count - shallow:, 2] = True            # sotavento
        return {"upstream": masks[:, 0], "top": masks[:, 1], "downstream": masks[:, 2]}

    # -- resolver e ler ------------------------------------------------------------------------------------------
    def _solve(self, spec: DesignSpec, *, cells: tuple[int, int, int, int] | None = None) -> tuple[float, np.ndarray]:
        """Resolve o caso (ou lê do cache) e devolve ``(segundos, campo (P, 2))``."""
        root = solver_root()
        if root is None:
            raise RuntimeError("OpenFOAM não encontrado: a família pp_channelbump não pode inventar o campo")
        signature = _signature({"family": self.name, "geometry": spec.geometry, "operating": spec.operating,
                                "case": CASE_VERSION, "cells": list(cells or ())})
        directory = _cache_root() / self.name / signature
        field_path = directory / "field.npy"
        seconds_path = directory / "seconds.json"
        if field_path.is_file():
            recorded = json.loads(seconds_path.read_text())
            if not recorded.get("converged", True):
                # um caso que parou no limite de iterações devolve um campo finito e sem significado. Ele não vira
                # referência, e nem o cache o serve: 16 de 743 casos do canal não convergiram e estavam entrando no
                # dataset como se fossem solução
                raise CaseNotConverged(f"{spec.label or self.name}: o caso não convergiu em {recorded.get('seconds')}s")
            return float(recorded["seconds"]), np.load(field_path)

        directory.mkdir(parents=True, exist_ok=True)
        case = Path(tempfile.mkdtemp(prefix="case-", dir=directory))
        try:
            for name, text in self._case_files(spec, cells=cells).items():
                target = case / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
            prefix = f"source {root / 'etc' / 'bashrc'} > /dev/null 2>&1"
            started = time.monotonic()
            _run(["blockMesh"], case, shell_prefix=prefix)
            output = _run(["simpleFoam"], case, shell_prefix=prefix)
            seconds = time.monotonic() - started
            converged = "SIMPLE solution converged" in output
            if not converged:
                seconds_path.write_text(json.dumps({"seconds": seconds, "cells": cells or "default",
                                                    "converged": False}), encoding="utf-8")
                raise CaseNotConverged(f"{spec.label or self.name}: o simpleFoam parou sem convergir em {seconds:.1f}s")
            field = self._read_probes(case, spec)
            if not np.all(np.isfinite(field)) or float(np.max(np.abs(field))) > 1e6:
                # uma sonda fora da malha devolve lixo, e lixo num dataset é pior que um caso que falha
                raise RuntimeError(f"o campo de {spec.label or self.name} não é finito: as sondas saíram da malha "
                                   f"(máx {float(np.max(np.abs(field))):.3g})")
            np.save(field_path, field)
            seconds_path.write_text(json.dumps({"seconds": seconds, "cells": cells or "default",
                                                "converged": converged}), encoding="utf-8")
            return seconds, field
        finally:
            shutil.rmtree(case, ignore_errors=True)

    def _read_probes(self, case: Path, spec: DesignSpec) -> np.ndarray:
        """Lê a última linha de ``postProcessing/probes``: uma coluna por sonda em ``p``, três por sonda em ``U``."""
        directory = case / "postProcessing" / "probes"
        pressure_files = sorted(directory.glob("*/p"))
        velocity_files = sorted(directory.glob("*/U"))
        if not pressure_files or not velocity_files:
            raise RuntimeError(f"as sondas não escreveram em {case}: o caso não convergiu")

        def last_row(path: Path) -> np.ndarray:
            """A última linha de dados. O arquivo de ``U`` escreve vetores como ``(x y z)``, o de ``p`` escalares."""
            rows = [line for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
            if not rows:
                raise RuntimeError(f"{path} está vazio: o solver não chegou a escrever")
            tokens = rows[-1].replace("(", " ").replace(")", " ").split()
            return np.asarray([float(value) for value in tokens])

        pressure = last_row(pressure_files[-1])[1:]                 # a primeira coluna é o tempo
        velocity = last_row(velocity_files[-1])[1:].reshape(-1, 3)
        speed = np.linalg.norm(velocity, axis=1)
        speed_inlet = float(spec.operating["inlet_velocity_m_s"])
        # os dois últimos pontos são as referências: o coeficiente é local, e o nível absoluto (a perda de carga do
        # canal inteiro, que depende da malha em toda a extensão) sai da conta
        reference = float(np.mean(pressure[self.n_points:]))
        body = pressure[: self.n_points] - reference
        cp = body / (0.5 * speed_inlet ** 2)
        return np.stack([cp, speed[: self.n_points]], axis=1)

    # -- a família -----------------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        points = self._sensor_points(spec)
        masks = self._segment_masks(points)
        normals = np.zeros((len(points), 2))
        normals[masks["upstream"]] = (-1.0, 0.0)      # a face olha para montante
        normals[masks["top"]] = (0.0, 1.0)
        normals[masks["downstream"]] = (1.0, 0.0)     # e esta para jusante
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        return self._solve(spec)[1]

    def solve_report(self, spec: DesignSpec) -> dict[str, Any]:
        """O que o solve custou e se ele **convergiu** — um caso que parou no limite de iterações não é referência.

        É o que separa "o solver rodou" de "o solver resolveu": um escoamento que não fecha em regime estacionário
        produz um campo finito e sem significado, e o cartão tem de poder dizer qual dos dois foi.
        """
        _, _ = self._solve(spec)
        signature = _signature({"family": self.name, "case": CASE_VERSION, "geometry": spec.geometry,
                                "operating": spec.operating, "cells": []})
        path = _cache_root() / self.name / signature / "seconds.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def mesh_convergence(self, spec: DesignSpec) -> dict[str, float]:
        """A diferença entre duas malhas — o erro da própria referência, que o held-out do modelo não pode superar.

        Um held-out de 0,01 contra uma referência que muda 0,03 quando a malha refina está medindo a malha. Este é o
        número que nenhuma forma fechada precisa ter e todo solver precisa declarar.
        """
        coarse, _ = self._solve(spec)
        fine = self._solve(spec, cells=(80, 56, 150, 48))[1]
        reference = self._solve(spec)[1]
        difference = float(np.linalg.norm(fine[:, 0] - reference[:, 0])
                            / max(float(np.linalg.norm(reference[:, 0])), 1e-12))
        return {"coarse_seconds": coarse, "refined_relative_l2_on_cp": difference}

    def mesh_quality(self, spec: DesignSpec, *, cells: tuple[int, int, int, int] | None = None) -> dict[str, Any]:
        """O ``checkMesh`` do OpenFOAM sobre a malha que **este** projeto gera, não sobre uma malha de exemplo.

        O portão de geometria do pipeline confere a nuvem de sondas; ele não vê a malha de blocos que o ``blockMesh``
        constrói a partir do degrau. Aqui ela é construída e medida pelo próprio preprocessador (aspecto, não
        ortogonalidade, assimetria) e o veredito é o do OpenFOAM: reprovada a malha, o campo que sairia dela não entra
        no dataset. Custa ~2 s (blockMesh mais checkMesh) contra os ~5 s do caso inteiro, e o veredito fica no cache
        junto do caso.
        """
        root = solver_root()
        if root is None:                                  # sem OpenFOAM a família não resolve de qualquer forma
            return {"ok": True, "reasons": [], "metrics": {"check_mesh": "not run (no OpenFOAM)"}}
        signature = _signature({"family": self.name, "mesh": CASE_VERSION, "geometry": spec.geometry,
                                "operating": spec.operating, "cells": list(cells or ())})
        directory = _cache_root() / self.name / "mesh" / signature
        cached = directory / "quality.json"
        if cached.is_file():
            return json.loads(cached.read_text(encoding="utf-8"))
        directory.mkdir(parents=True, exist_ok=True)
        case = Path(tempfile.mkdtemp(prefix="mesh-", dir=directory))
        try:
            for name, text in self._case_files(spec, cells=cells).items():
                target = case / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
            prefix = f"source {root / 'etc' / 'bashrc'} > /dev/null 2>&1"
            _run(["blockMesh"], case, shell_prefix=prefix)
            output = _run(["checkMesh"], case, shell_prefix=prefix)
        finally:
            shutil.rmtree(case, ignore_errors=True)
        ok = "Mesh OK" in output
        metrics: dict[str, Any] = {"check_mesh": "Mesh OK" if ok else "failed"}
        for line in output.splitlines():
            text = line.strip()
            for key, label in (("Max aspect ratio", "aspect_ratio"), ("Max skewness", "skewness")):
                if text.startswith(key):
                    value = text.split("=")[-1].split()[0].strip(".")
                    try:
                        metrics[label] = float(value)
                    except ValueError:
                        pass
            if text.startswith("Mesh non-orthogonality Max"):
                try:
                    metrics["non_orthogonality"] = float(text.split("Max:")[1].split()[0])
                except (IndexError, ValueError):
                    pass
        reasons = [] if ok else ["o checkMesh do OpenFOAM reprovou a malha deste projeto: "
                                 + "; ".join(line.strip() for line in output.splitlines()
                                             if "Failed" in line or "***" in line)[:300]]
        verdict = {"ok": ok, "reasons": reasons, "metrics": metrics}
        cached.write_text(json.dumps(verdict), encoding="utf-8")
        return verdict

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O arrasto de forma do degrau e o pico de sucção no seu topo.

        ``C_D = (1/H) [∫_{barlavento} C_p dy − ∫_{sotavento} C_p dy]`` é a integral que um engenheiro lê: a força que
        o obstáculo custa por unidade de largura, com o sinal certo em cada face. Ela depende do campo inteiro, então
        um modelo que acerta a forma do Cp e erra a integral aparece aqui.
        """
        shape, values = self._shape(spec), np.asarray(field, dtype=np.float64).reshape(-1, 2)
        masks = self._segment_masks(np.asarray(points))
        pressure = values[:, 0]
        # a integral de Cp em cada face vertical: a média sobre os pontos da face vezes a altura do degrau
        upstream = float(np.mean(pressure[masks["upstream"]])) * shape["b"] if masks["upstream"].any() else 0.0
        downstream = float(np.mean(pressure[masks["downstream"]])) * shape["b"] if masks["downstream"].any() else 0.0
        return {"cd_bump": (upstream - downstream) / self.channel_height(),
                "cp_suction_peak": float(pressure[masks["top"]].min()) if masks["top"].any() else float("nan"),
                "cp_gap": float(pressure.max() - pressure.min())}


# ================================================================== pp_contact2d: contato de verdade (CalculiX)
class ContactBlock(FieldFamily):
    """Bloco pressionado contra uma base rígida por uma face levemente inclinada, resolvido por CalculiX.

    O caso é de elasticidade plana com contato unilateral: o bloco tem a face inferior com uma cunha de ângulo
    pequeno, de modo que o fechamento do contato começa por um lado e caminha para o outro à medida que a carga sobe.
    O campo que o modelo aprende é a **pressão de contato ao longo da interface** — a distribuição que um projeto de
    assentamento, de vedação ou de apoio precisa, e que não é uniforme quando a face não é paralela.

    O que esta família **não** contém: plasticidade (o material é elástico linear), o atrito dependente da velocidade,
    o desgaste, a deformação da base (ela é rígida) e a terceira dimensão. O erro da referência é o da malha e o da
    tolerância do solve, e as duas têm medida própria: :meth:`equilibrium_error` cobra que a força devolvida pelo
    contato seja a aplicada — ela tem de fechar por estática, não por otimismo — e a convergência de malha segue o
    mesmo caminho do CFD.
    """

    name = "pp_contact2d"
    title = "Contato com cunha (CalculiX ccx): pressão de contato ao longo da interface"
    domain = "structures / contato unilateral e fricção, CalculiX ccx"
    dim = 2
    # o campo é adimensional, e não a pressão em MPa: a pressão de contato escala com E·δ/h, então entre um projeto de
    # 4 GPa e outro de 200 GPa o alvo varia duas ordens de grandeza, e um MSE sobre a pressão crua simplesmente ignora
    # os projetos de baixa pressão (foi o que aconteceu: mediana 0,33 e oito de sessenta piores que prever a média).
    # Dividir pela tensão elástica de referência é o mesmo que o canal faz ao aprender Cp em vez de p
    field_names = ("contact_stress_ratio",)
    field_units = ("-",)
    field_scale = (0.6,)
    characteristic_length_m = 0.10              # largura nominal da interface, o comprimento que o modelo vê
    n_points = 41                               # um ponto por nó escravo: a interpolação é a do solver, sem suavizar
    tolerance = 0.06
    equations = EQUATIONS["pp_contact2d"]
    geometry_params = {"height_mm": (20.0, 80.0), "width_ratio": (0.5, 3.0), "tilt_um": (0.2, 10.0)}
    operating_params = {"indentation_um": (0.5, 40.0), "friction": (0.1, 0.6), "youngs_gpa": (1.0, 210.0)}
    reference = Reference(
        name="2-D plane strain unilateral contact with Coulomb friction, solved by CalculiX ccx",
        citation=("CalculiX CrunchiX 2.23 (Dhondt), *CONTACT PAIR with the augmented Lagrangian method; Johnson, "
                  "Contact Mechanics (1985) ch. 4 and 5; Wriggers, Computational Contact Mechanics (2nd ed., 2006)"),
        assumptions=("elasticidade linear plana: sem plasticidade, dano ou fluência",
                     "atrito de Coulomb com coeficiente constante",
                     "base rígida: a deformação dela não entra no campo",
                     "carregamento estático e monotônico, aplicado como deslocamento prescrito no topo"),
        implements="solver",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        return {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}

    def validate(self, spec: DesignSpec) -> str:
        if not calculix_available():
            return "CalculiX não encontrado: instale o ccx (ou aponte ~/ccx-env/bin/ccx)"
        if (float(spec.geometry["height_mm"]) <= 0.0 or float(spec.geometry["tilt_um"]) < 0.0
                or float(spec.operating["indentation_um"]) <= 0.0):
            return "geometria ou carga não positiva"
        if not 0.0 <= float(spec.operating["friction"]) <= 1.0:
            return "coeficiente de atrito fora de [0, 1]"
        # a interface fecha onde a indentação vence a folga. Com a cunha quase toda aberta sobram poucos nós em
        # contato e a integral da pressão nesses nós erra até 8% contra a reação — a referência deixa de ser
        # referência antes do modelo errar. O corte é na razão entre as duas, e é barato de conferir sem resolver
        if float(spec.geometry["tilt_um"]) > 1.6 * float(spec.operating["indentation_um"]):
            return "interface aberta demais: a indentação não fecha nem 60% da cunha"
        return ""

    def _block(self, spec: DesignSpec) -> dict[str, float]:
        height = float(spec.geometry["height_mm"])
        width = float(spec.geometry["width_ratio"]) * height
        # a folga da cunha é um desalinhamento em micrômetros, não um ângulo: o ângulo seria da ordem de 0,01° para a
        # face fechar dentro de uma indentação de 10 µm, e um número desses não se lê nem se sorteia num espaço de
        # projeto. Com ``height·width·tan(θ)`` a folga saía em milímetros e o bloco nunca encostava
        return {"height": height, "width": width, "gap": float(spec.geometry["tilt_um"]) * 1e-3}

    def _along_mm(self, spec: DesignSpec) -> np.ndarray:
        """A posição dos pontos na interface, em mm — a unidade em que o deck do ccx é escrito."""
        return np.linspace(0.0, self._block(spec)["width"], self.n_points)

    def _sensor_points(self, spec: DesignSpec) -> np.ndarray:
        along = self._along_mm(spec) * 1e-3                     # o contrato do catálogo é em metros
        return np.stack([along, np.zeros_like(along)], axis=1)

    def _deck(self, spec: DesignSpec, *, cells: tuple[int, int] | None = None) -> str:
        """O deck do ccx: dois corpos com malhas próprias (nós não compartilhados), contato e carga no topo."""
        block = self._block(spec)
        width, height, gap = block["width"], block["height"], block["gap"]
        nx, ny = cells or (40, 16)
        modulus = float(spec.operating["youngs_gpa"]) * 1000.0          # GPa -> MPa
        indentation = float(spec.operating["indentation_um"]) * 1e-3     # µm -> mm
        friction = float(spec.operating["friction"])

        nodes: list[str] = []
        index: dict[tuple[str, int, int], int] = {}

        def add(x: float, y: float) -> int:
            nodes.append(f"{len(nodes) + 1}, {x:.8f}, {y:.8f}, 0.0")
            return len(nodes)

        for j in range(ny + 1):                                        # base: y de -h a 0
            for i in range(nx + 1):
                index[("b", i, j)] = add(width * i / nx, -height + height * j / ny)
        for j in range(ny + 1):                                        # bloco: fundo inclinado, topo plano
            for i in range(nx + 1):
                x = width * i / nx
                index[("t", i, j)] = add(x, gap * (1.0 - x / width) + height * j / ny)

        bottom_elements, top_elements = [], []
        for j in range(ny):
            for i in range(nx):
                for part, target in (("b", bottom_elements), ("t", top_elements)):
                    n1, n2 = index[(part, i, j)], index[(part, i + 1, j)]
                    n3, n4 = index[(part, i + 1, j + 1)], index[(part, i, j + 1)]
                    target.append((n1, n2, n3, n4))
        bottom_ids = list(range(1, len(bottom_elements) + 1))
        top_ids = [k + len(bottom_elements) for k in range(1, len(top_elements) + 1)]
        slave = [index[("t", i, 0)] for i in range(nx + 1)]
        # a superfície mestra é a **fileira de cima** dos elementos da base (S3 é a aresta superior do CPE4)
        master = [bottom_ids[k] for k in range((ny - 1) * nx, len(bottom_elements))]
        top_nodes = [index[("t", i, ny)] for i in range(nx + 1)]
        fixed = [index[("b", i, 0)] for i in range(nx + 1)]

        lines = ["*NODE, NSET=NALL", *nodes]
        lines += ["*ELEMENT, TYPE=CPE4, ELSET=EBOT"]
        lines += [f"{bottom_ids[k]}, {a}, {b}, {c}, {d}" for k, (a, b, c, d) in enumerate(bottom_elements)]
        lines += ["*ELEMENT, TYPE=CPE4, ELSET=ETOP"]
        lines += [f"{top_ids[k]}, {a}, {b}, {c}, {d}" for k, (a, b, c, d) in enumerate(top_elements)]
        lines += ["*SOLID SECTION, ELSET=EBOT, MATERIAL=M", "1.0,",
                  "*SOLID SECTION, ELSET=ETOP, MATERIAL=M", "1.0,",
                  "*MATERIAL, NAME=M", "*ELASTIC", f"{modulus:.6f}, 0.3"]
        lines += ["*NSET, NSET=FIX"] + [", ".join(str(n) for n in fixed[i:i + 16]) for i in range(0, len(fixed), 16)]
        lines += ["*NSET, NSET=TOP"] + [", ".join(str(n) for n in top_nodes[i:i + 16])
                                        for i in range(0, len(top_nodes), 16)]
        # apoios: a base não se move; o bloco não escapa pela esquerda nem gira
        lines += ["*BOUNDARY", "FIX, 1, 2", f"{slave[0]}, 1, 1", f"{top_nodes[0]}, 1, 1"]
        lines += ["*SURFACE, NAME=SLAVE, TYPE=NODE"] + [str(n) for n in slave]
        lines += ["*SURFACE, NAME=MASTER, TYPE=ELEMENT"] + [f"{k}, S3" for k in master]
        lines += ["*SURFACE INTERACTION, NAME=SI", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",
                  f"{modulus / 10.0:.6g}, 0.0"]
        if friction > 0.0:                                   # o ccx recusa coeficiente nulo: sem atrito, sem cartão
            # o segundo parâmetro é a inclinação de aderência (a rigidez tangencial do contato), *não* um limite de
            # tensão: com 1e12 o nó fica preso por uma mola praticamente rígida em x e o solve oscila entre dois
            # estados com correção de 0,39 µm — nunca converge. A mesma ordem da rigidez normal resolve
            lines += ["*FRICTION", f"{friction:.4f}, {modulus / 10.0:.6g}"]
        lines += ["*STEP, NAME=PRESS, NLGEOM=NO, INC=200", "*STATIC", "0.05, 1.0, 1.0E-4, 0.2"]
        lines += ["*CONTACT PAIR, INTERACTION=SI, TYPE=NODE TO SURFACE", "SLAVE, MASTER"]
        # carga por deslocamento: o topo desce uma indentação prescrita, e o contato devolve a força. Com carga por
        # força o bloco flutua em y enquanto o vão está aberto — rigidez singular, e o solve vai a cutback atrás de
        # cutback. Com deslocamento o corpo está sempre posicionado, e a força é o resultado que se lê
        lines += ["*BOUNDARY"]                     # o ccx rampa linearmente uma condição prescrita dentro do passo
        lines += [f"{node}, 2, 2, {-indentation:.8f}" for node in top_nodes]
        lines += ["*NODE PRINT, NSET=TOP", "RF", "*CONTACT PRINT", "CDIS, CSTR", "*NODE FILE", "U, RF",
                  "*END STEP"]
        return "\n".join(lines) + "\n"

    def _solve_raw(self, spec: DesignSpec, *, cells: tuple[int, int] | None = None) -> dict[str, Any]:
        """Resolve (ou lê do cache) e devolve o dicionário de contato por nó mais o relatório do solve."""
        nx, ny = cells or (40, 16)
        signature = _signature({"family": self.name, "case": CASE_VERSION, "geometry": spec.geometry,
                                "operating": spec.operating, "cells": [nx, ny]})
        directory = _cache_root() / self.name / signature
        result_path = directory / "contact.json"
        if result_path.is_file():
            return json.loads(result_path.read_text(encoding="utf-8"))
        directory.mkdir(parents=True, exist_ok=True)
        case = Path(tempfile.mkdtemp(prefix="case-", dir=directory))
        try:
            (case / "job.inp").write_text(self._deck(spec, cells=cells), encoding="utf-8")
            started = time.monotonic()
            output = _run([_ccx(), "-i", "job"], case)
            seconds = time.monotonic() - started
            contact, reaction = self._read_contact(case / "job.dat")
            result = {"seconds": seconds, "converged": "Job finished" in output, "nodes": contact,
                      "reaction_n": reaction, "width": self._block(spec)["width"],
                      # a base ocupa os primeiros (nx+1)(ny+1) nós; o escravo em x = 0 é o primeiro do bloco de cima
                      "slave0": (nx + 1) * (ny + 1) + 1, "nx": nx}
            result_path.write_text(json.dumps(result), encoding="utf-8")
            return result
        finally:
            shutil.rmtree(case, ignore_errors=True)

    @staticmethod
    def _read_contact(dat: Path) -> tuple[dict[int, float], float]:
        """A pressão de contato e a reação vertical do **último** instante. Sem os dois blocos é erro, não zero.

        A reação vem do ``*NODE PRINT`` do topo: é a força que o apoio prescrito devolveu, medida pelo solver. Ela é
        a checagem independente do campo — a integral da pressão tem de dar a mesma força, e uma leitura torta do
        bloco de contato não sobrevive a essa comparação.
        """
        if not dat.is_file():
            raise RuntimeError("o ccx não escreveu o .dat: o caso não terminou")
        pressures: list[dict[int, float]] = []
        forces: list[float] = []
        current: dict[int, float] | None = None
        tally: float | None = None
        for line in dat.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("contact stress"):
                current, tally = {}, None
                pressures.append(current)
                continue
            if stripped.startswith("forces (fx,fy,fz) for set TOP"):
                current, tally = None, 0.0
                forces.append(0.0)
                continue
            if not stripped:
                continue
            parts = stripped.replace(",", " ").split()
            head = parts[0].lstrip("-").replace(".", "").replace("E", "").replace("+", "")
            if not head.isdigit():                     # cabeçalhos e o "total"/"max"/"min" que fecham um bloco
                if stripped.startswith(("relative contact", "total", "max", "min", "1PSTEP")):
                    current = None
                continue
            try:
                if current is not None:
                    current[int(float(parts[0]))] = float(parts[1])
                elif tally is not None:
                    tally += float(parts[2])
                    forces[-1] = tally
            except (IndexError, ValueError):
                continue
        if not pressures or not pressures[-1]:
            raise RuntimeError("o .dat do ccx não trouxe bloco de pressão de contato")
        if not forces:
            raise RuntimeError("o .dat do ccx não trouxe a reação do topo (*NODE PRINT, RF)")
        return pressures[-1], abs(forces[-1])

    def _reference_stress(self, spec: DesignSpec) -> float:
        """A tensão elástica do caso, em MPa: ``E·δ/h`` — o que a pressão de contato acompanha em todo o espaço."""
        block = self._block(spec)
        return float(spec.operating["youngs_gpa"]) * 1000.0 * (
            float(spec.operating["indentation_um"]) * 1e-3) / block["height"]

    def _profile(self, spec: DesignSpec, result: dict[str, Any]) -> np.ndarray:
        """A pressão de contato na grade de pontos, a partir do bloco do ccx.

        O ccx lista só os nós escravos que entraram na superfície de contato. Ancorar a grade no menor id e preencher
        os ausentes com zero parecia natural e estava errado: o nó da ponta direita, com os vizinhos a 48 MPa, saía
        com 0 MPa e o campo ganhava um degrau que não existe. A interpolação é feita **sobre os nós que existem**, e
        um trecho realmente aberto continua zero, porque ali os nós existem e vêm com pressão nula
        """
        nodes = {int(k): float(v) for k, v in result["nodes"].items()}
        nx, first = int(result["nx"]), int(result["slave0"])
        present = np.asarray(sorted(nodes), dtype=float)
        if present.size < 2:
            return np.zeros(self.n_points)
        positions = float(result["width"]) * (present - first) / nx
        values = np.asarray([nodes[int(k)] for k in present], dtype=float)
        return np.interp(self._along_mm(spec), positions, values)

    def field(self, spec: DesignSpec) -> np.ndarray:
        """A pressão de contato dividida pela tensão elástica de referência, nos pontos da interface."""
        ratio = self._profile(spec, self._solve_raw(spec)) / max(self._reference_stress(spec), 1e-12)
        return ratio[:, None]

    def solve_report(self, spec: DesignSpec) -> dict[str, Any]:
        result = self._solve_raw(spec)
        return {"seconds": result["seconds"], "converged": result["converged"]}

    def mesh_convergence(self, spec: DesignSpec) -> dict[str, float]:
        """A diferença da pressão de contato entre duas malhas — o erro da própria referência."""
        coarse = self.field(spec)[:, 0]
        fine = self._profile(spec, self._solve_raw(spec, cells=(64, 24))) / max(self._reference_stress(spec), 1e-12)
        difference = float(np.linalg.norm(fine - coarse) / max(float(np.linalg.norm(coarse)), 1e-12))
        return {"coarse_seconds": self._solve_raw(spec)["seconds"], "refined_relative_l2_on_pressure": difference}

    def equilibrium_error(self, spec: DesignSpec) -> float:
        """O desequilíbrio: a força que a pressão de contato soma contra a reação que o solver mediu, relativa."""
        field = self._profile(spec, self._solve_raw(spec))       # MPa, direto do solver
        along = self._along_mm(spec)
        reacted = float(np.trapezoid(field, along))              # MPa·mm = N na espessura de 1 mm
        applied = float(self._solve_raw(spec)["reaction_n"])     # N, do *NODE PRINT do topo
        return abs(reacted - applied) / max(applied, 1e-12)

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return self._sensor_points(spec), np.tile(np.array([0.0, -1.0]), (self.n_points, 1))

    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """A força total de contato por unidade de largura, em N/m — ela tem de fechar com a reação do apoio."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        # o campo é a razão adimensional: a força sai ao multiplicar pela tensão de referência do caso
        stress = values * self._reference_stress(spec)
        return float(1e3 * np.trapezoid(stress, self._along_mm(spec)))      # MPa·mm -> N/m

    def mesh_quality(self, spec: DesignSpec, *, cells: tuple[int, int] | None = None) -> dict[str, Any]:
        """A qualidade dos CPE4 do deck que vai para o ``ccx``: área com sinal, proporção de lados, elemento invertido.

        O ``ccx`` não tem um ``checkMesh``: ele aceita o deck e o que acontece com um elemento invertido é um corte no
        incremento, que aparece depois como "não convergiu" — sem dizer que a causa é a malha. Aqui a malha é lida do
        **próprio texto do deck** (não de uma segunda construção que poderia divergir dele) e medida em Python, o que
        custa milissegundos.
        """
        nx, ny = cells or (40, 16)
        nodes, elements = _parse_cpe4(self._deck(spec, cells=cells))
        if elements.size == 0:
            return {"ok": False, "reasons": ["o deck não tem elementos CPE4 para conferir"], "metrics": {}}
        corners = nodes[elements - 1]                                  # (E, 4, 3) na ordem do elemento
        x, y = corners[:, :, 0], corners[:, :, 1]
        rolled_x, rolled_y = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        area = 0.5 * np.sum(x * rolled_y - rolled_x * y, axis=1)      # área com sinal, regra do laço
        edges = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
        ratio = edges.max(axis=1) / np.maximum(edges.min(axis=1), 1e-12)
        metrics = {"elements": int(len(elements)), "nodes": int(len(nodes)),
                   "min_area_mm2": float(area.min()), "area_ratio": float(area.min() / max(area.max(), 1e-30)),
                   "max_edge_ratio": float(ratio.max()), "cells": [nx, ny]}
        reasons: list[str] = []
        if float(area.min()) <= 0.0:
            reasons.append(f"{int((area <= 0.0).sum())} elemento(s) invertido(s): área com sinal {float(area.min()):.3g}")
        elif float(area.min() / max(area.max(), 1e-30)) < 1e-4:
            reasons.append(f"o menor elemento tem {float(area.min() / area.max()):.3g} da área do maior: a malha é "
                           f"quase degenerada naquele canto")
        if float(ratio.max()) > 50.0:
            reasons.append(f"um elemento tem lados na razão {float(ratio.max()):.3g}: o CPE4 fica mal condicionado")
        return {"ok": not reasons, "reasons": reasons, "metrics": metrics}

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A pressão de pico, onde ela está e quanto da interface fechou — os números de um assentamento."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        along = self._along_mm(spec)
        threshold = 1e-3 * max(float(values.max()), 1e-12)
        closed = along[values > threshold]
        stress = self._reference_stress(spec)                    # razão -> MPa, para o número de engenharia
        return {"peak_pressure_mpa": float(values.max()) * stress,
                "mean_pressure_mpa": float(values.mean()) * stress,
                "peak_position_mm": float(along[int(np.argmax(values))]),
                "closed_fraction": float(closed.size) / max(len(values), 1)}


# ================================================================ pp_cavity_ghia: CFD com verdade experimental
class CavityGhia(FieldFamily):
    """Cavidade de tampa deslizante, resolvida pelo OpenFOAM e **verificada contra a tabela de Ghia (1982)**.

    É o caso com que todo código de CFD se apresenta: um quadrado, sem escorregamento em três paredes e a tampa em
    ``y = 1`` andando a ``U = 1``, com ``Re = UL/ν`` e ``L`` a altura. O que separa esta família das outras duas de
    solver é o que está do outro lado da verificação: não é só "o solver convergiu", é que o perfil que ele devolve
    reproduz o que Ghia, Ghia e Shin mediram num tanque e publicaram em 1982 — a tabela está em
    :mod:`pinneapple_simulation.cfd_validation.reference` e :meth:`ghia_error` a usa em três malhas.

    O espaço de projeto é a **razão de aspecto** da cavidade (largura sobre altura) e o número de Reynolds: a razão de
    aspecto muda a nuvem de pontos, e é por isso que ela existe aqui. Em ``aspect = 1`` a cavidade é exatamente a de
    Ghia, e é nela que a verificação é feita — fora dela o campo continua sendo o do solver, mas a tabela não se
    aplica, e o cartão diz que a verificação é do caso, não do espaço inteiro.

    O campo são as duas componentes da velocidade medidas em 64 estações de cada linha central: ``u`` na vertical (o
    perfil que Ghia publica) e ``v`` na horizontal. As estações são 64 centros de célula, então não há interpolação
    entre o solver e a medida — e nenhuma estação cai na parede, onde a resposta é a condição de contorno e não uma
    solução.

    Acima de ``Re = 1000`` o solver estacionário não tem solução para encontrar nestas malhas (é o que o estudo de
    malha do pacote de validação mede e relata), então :meth:`validate` recusa o projeto em vez de devolver um campo
    que parece convergido.
    """

    name = "pp_cavity_ghia"
    title = "Cavidade de Ghia (1982): u e v nas linhas centrais, do OpenFOAM e contra a tabela medida"
    domain = "fluids / CFD laminar incompressível, verificado contra Ghia, Ghia & Shin (1982)"
    dim = 2
    field_names = ("u", "v")
    field_units = ("-", "-")
    field_scale = (0.5, 0.2)                     # u vai de −0,4 a 1; v de −0,25 a 0,25
    characteristic_length_m = 1.0                # a altura da cavidade, e L de Re
    n_points = 128                               # 64 estações na linha central vertical e 64 na horizontal
    tolerance = 0.10
    equations = EQUATIONS["pp_cavity_ghia"]
    #: a razão de aspecto é o que faz a nuvem mudar; em 1 a cavidade é a de Ghia
    geometry_params = {"aspect": (0.7, 1.4)}
    operating_params = {"reynolds": (100.0, 1000.0)}
    #: células por altura; a largura acompanha a razão de aspecto
    cells_per_side = 64
    #: acima disto o escoamento estacionário deixa de existir nestas malhas (o `simpleFoam` não acha solução)
    max_reynolds = 1000.0
    reference = Reference(
        name="steady 2-D incompressible Navier-Stokes, OpenFOAM simpleFoam, verified against Ghia et al. (1982)",
        citation=("Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3) 387-411, tabelas I e II (perfis u e v nas linhas "
                  "centrais, Re 100 a 10000); OpenFOAM v2606, simpleFoam laminar, malha uniforme de 64 células por "
                  "altura, resíduo 1e-6"),
        assumptions=("laminar, incompressível, 2-D (a fatia é de uma célula com patches empty) e estacionário: a "
                     "cavidade real de Ghia é um tanque 3-D e as tabelas são as do regime que já estabilizou",
                     "o perfil é comparado em 64 centros de célula, sem as duas paredes: lá o valor é a condição de "
                     "contorno, e incluí-la premiaria o caso por ler o próprio dado de entrada",
                     "a verificação contra Ghia vale na razão de aspecto 1, que é a cavidade do experimento; com "
                     "outra razão de aspecto o campo é do solver e a tabela não se aplica",
                     "acima de Re 1000 o solver estacionário não tem solução para achar nessas malhas, e o caso é "
                     "recusado em vez de entregar um campo que parece convergido"),
        implements="solver",
        licence="a tabela de Ghia é dado publicado; o campo é gerado aqui, a cada projeto",
    )

    # -- o caso ---------------------------------------------------------------------------------------------------
    def _shape(self, spec: DesignSpec) -> dict[str, float]:
        aspect = float(spec.geometry["aspect"])
        reynolds = float(spec.operating["reynolds"])
        return {"aspect": aspect, "width": aspect, "height": 1.0, "reynolds": reynolds, "nu": 1.0 / reynolds,
                "nx": int(round(self.cells_per_side * aspect)), "ny": int(self.cells_per_side)}

    def validate(self, spec: DesignSpec) -> str:
        """A referência tem um regime: acima de Re 1000 o estacionário não existe nestas malhas."""
        reynolds = float(spec.operating.get("reynolds", 0.0))
        aspect = float(spec.geometry.get("aspect", 0.0))
        if reynolds <= 0.0:
            return "o número de Reynolds tem de ser positivo"
        if reynolds > self.max_reynolds:
            return (f"Re {reynolds:.0f} está acima do regime estacionário destas malhas ({self.max_reynolds:.0f}): o "
                    f"simpleFoam não acha solução e o campo que sai parece convergido sem ser")
        lo, hi = self.geometry_params["aspect"]
        if not lo <= aspect <= hi:
            return f"razão de aspecto {aspect:.3g} fora de [{lo:g}, {hi:g}]"
        return ""

    def _stations(self, spec: DesignSpec) -> np.ndarray:
        """As 128 estações: 64 na linha central vertical e 64 na horizontal, nos centros das células."""
        shape = self._shape(spec)
        n = int(self._shape(spec)["ny"])
        half = 1.0 / (2.0 * n)
        vertical = np.stack([np.full(n, shape["width"] / 2.0), np.linspace(half, 1.0 - half, n)], axis=1)
        horizontal = np.stack([np.linspace(half * shape["aspect"], shape["width"] - half * shape["aspect"], n),
                               np.full(n, 0.5 * shape["height"])], axis=1)
        return np.concatenate([vertical, horizontal])

    def _case_files(self, spec: DesignSpec) -> dict[str, str]:
        shape = self._shape(spec)
        width, height, nx, ny, nu = shape["width"], shape["height"], shape["nx"], shape["ny"], shape["nu"]
        thickness = 0.01
        stations = self._stations(spec)
        probes = " ".join(f"({x:.8f} {y:.8f} {thickness / 2:.8f})" for x, y in stations)
        header = ("FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {obj};\n}}\n")
        block_mesh = (header.format(cls="dictionary", obj="blockMeshDict") +
                      f"""convertToMeters 1;
vertices
(
    (0 0 0) ({width:.8f} 0 0) ({width:.8f} {height:.8f} 0) (0 {height:.8f} 0)
    (0 0 {thickness:.8f}) ({width:.8f} 0 {thickness:.8f}) ({width:.8f} {height:.8f} {thickness:.8f}) (0 {height:.8f} {thickness:.8f})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1) );
boundary
(
    movingWall {{ type wall; faces ((3 7 6 2)); }}
    fixedWalls {{ type wall; faces ((0 4 7 3) (0 1 5 4) (1 2 6 5)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""")
        velocity = (header.format(cls="volVectorField", obj="U") +
                    "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n"
                    "    movingWall { type fixedValue; value uniform (1 0 0); }\n"
                    "    fixedWalls { type noSlip; }\n    frontAndBack { type empty; }\n}\n")
        pressure = (header.format(cls="volScalarField", obj="p") +
                    "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
                    "    movingWall { type zeroGradient; }\n    fixedWalls { type zeroGradient; }\n"
                    "    frontAndBack { type empty; }\n}\n")
        transport = (header.format(cls="dictionary", obj="transportProperties") +
                     f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.8g};\n")
        turbulence = header.format(cls="dictionary", obj="turbulenceProperties") + "simulationType laminar;\n"
        control = (header.format(cls="dictionary", obj="controlDict") + f"""
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {ITERATIONS_CAVITY};
deltaT          1;
writeControl    timeStep;
writeInterval   {ITERATIONS_CAVITY};
writeFormat     ascii;
writePrecision  10;
runTimeModifiable true;

functions
{{
    probes
    {{
        type            probes;
        libs            ("libsampling.so");
        writeControl    writeTime;
        fields          (U p);
        probeLocations  ( {probes} );
    }}
}}
""")
        schemes = header.format(cls="dictionary", obj="fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""
        solution = header.format(cls="dictionary", obj="fvSolution") + """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0.01; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; residualControl { p 1e-6; U 1e-6; } }
relaxationFactors { fields { p 0.3; } equations { U 0.7; } }
"""
        return {"system/blockMeshDict": block_mesh, "0/U": velocity, "0/p": pressure,
                "constant/transportProperties": transport, "constant/turbulenceProperties": turbulence,
                "system/controlDict": control, "system/fvSchemes": schemes, "system/fvSolution": solution}

    def _solve(self, spec: DesignSpec) -> tuple[float, np.ndarray]:
        """Resolve (ou lê do cache) e devolve ``(segundos, campo (P, 2))`` — u e v nas 128 estações."""
        root = solver_root()
        if root is None:
            raise RuntimeError("OpenFOAM não encontrado: a família pp_cavity_ghia não pode inventar o campo")
        reason = self.validate(spec)
        if reason:
            raise ValueError(f"{spec.label or self.name}: {reason}")
        signature = _signature({"family": self.name, "geometry": spec.geometry, "operating": spec.operating,
                                "case": CASE_VERSION, "cells": self.cells_per_side})
        directory = _cache_root() / self.name / signature
        field_path = directory / "field.npy"
        seconds_path = directory / "seconds.json"
        if field_path.is_file():
            recorded = json.loads(seconds_path.read_text())
            if not recorded.get("converged", True):
                raise CaseNotConverged(f"{spec.label or self.name}: o caso não convergiu em {recorded.get('seconds')}s")
            return float(recorded["seconds"]), np.load(field_path)

        directory.mkdir(parents=True, exist_ok=True)
        case = Path(tempfile.mkdtemp(prefix="case-", dir=directory))
        try:
            for name, text in self._case_files(spec).items():
                target = case / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
            prefix = f"source {root / 'etc' / 'bashrc'} > /dev/null 2>&1"
            started = time.monotonic()
            _run(["blockMesh"], case, shell_prefix=prefix)
            output = _run(["simpleFoam"], case, shell_prefix=prefix)
            seconds = time.monotonic() - started
            converged = "SIMPLE solution converged" in output
            if not converged:
                seconds_path.write_text(json.dumps({"seconds": seconds, "converged": False}), encoding="utf-8")
                raise CaseNotConverged(f"{spec.label or self.name}: o simpleFoam parou sem convergir em {seconds:.1f}s")
            field = self._read_probes(case, spec)
            np.save(field_path, field)
            seconds_path.write_text(json.dumps({"seconds": seconds, "converged": True}), encoding="utf-8")
            return seconds, field
        finally:
            shutil.rmtree(case, ignore_errors=True)

    def _read_probes(self, case: Path, spec: DesignSpec) -> np.ndarray:
        """A última linha do arquivo de ``U``: uma linha por sonda, ``(x y z)`` por sonda."""
        files = sorted((case / "postProcessing" / "probes").glob("*/U"))
        if not files:
            raise RuntimeError(f"as sondas não escreveram em {case}: o caso não chegou a convergir")
        rows = [line for line in files[-1].read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
        if not rows:
            raise RuntimeError(f"{files[-1]} está vazio: o solver não chegou a escrever")
        tokens = rows[-1].replace("(", " ").replace(")", " ").split()
        values = np.asarray([float(value) for value in tokens[1:]], dtype=float)   # a primeira coluna é o tempo
        field = values.reshape(-1, 3)[:, :2]
        if field.shape != (2 * self.cells_per_side, 2) or not np.all(np.isfinite(field)):
            raise RuntimeError(f"o campo de {spec.label or self.name} tem forma {field.shape} ou valor não finito")
        return field

    # -- a família -----------------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        points = self._stations(spec)
        normals = np.zeros_like(points)
        normals[: self.cells_per_side] = (1.0, 0.0)      # a linha vertical é atravessada na horizontal
        normals[self.cells_per_side:] = (0.0, 1.0)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        return self._solve(spec)[1]

    def solve_report(self, spec: DesignSpec) -> dict[str, Any]:
        _, _ = self._solve(spec)
        signature = _signature({"family": self.name, "geometry": spec.geometry, "operating": spec.operating,
                                "case": CASE_VERSION, "cells": self.cells_per_side})
        path = _cache_root() / self.name / signature / "seconds.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    # -- a verificação: o perfil contra o que Ghia mediu ----------------------------------------------------------
    def ghia_error(self, spec: DesignSpec) -> dict[str, Any]:
        """O erro do perfil contra a tabela de Ghia, nas mesmas estações — a verificação que faz desta referência uma
        referência.

        Roda o caso do projeto (na razão de aspecto 1, a do experimento) e compara ``u(y)`` e ``v(x)`` com a tabela
        interpolada nas nossas 64 estações. O número é relativo à norma da tabela, não ponto a ponto: um ponto isolado
        ruim num perfil suave não é o que se está medindo. Devolve ``None`` para os dois erros quando a razão de
        aspecto não é a de Ghia — a tabela vale para a cavidade quadrada.
        """
        from pinneapple_simulation.cfd_validation.reference import GHIA_U, GHIA_V

        if abs(float(spec.geometry["aspect"]) - 1.0) > 1e-9:
            return {"reynolds": float(spec.operating["reynolds"]), "u_l2_relative": None, "v_l2_relative": None,
                    "note": "a tabela de Ghia é da cavidade quadrada; este projeto tem outra razão de aspecto"}
        reynolds = float(spec.operating["reynolds"])
        table_u, table_v = GHIA_U.get(int(round(reynolds))), GHIA_V.get(int(round(reynolds)))
        if table_u is None or table_v is None:
            return {"reynolds": reynolds, "u_l2_relative": None, "v_l2_relative": None,
                    "note": "Ghia não publicou perfil para este Reynolds (100, 400, 1000 e 10000)"}
        field = self.field(spec)
        n = self.cells_per_side
        y = self._stations(spec)[:n, 1]
        x = self._stations(spec)[n:, 0]
        reference_u = np.interp(y, table_u.points, table_u.values)
        reference_v = np.interp(x, table_v.points, table_v.values)
        measured_u, measured_v = field[:n, 0], field[n:, 1]
        u_error = float(np.linalg.norm(measured_u - reference_u) / max(np.linalg.norm(reference_u), 1e-12))
        v_error = float(np.linalg.norm(measured_v - reference_v) / max(np.linalg.norm(reference_v), 1e-12))
        return {"reynolds": reynolds, "u_l2_relative": u_error, "v_l2_relative": v_error,
                "n_stations": int(n), "converged": bool(self.solve_report(spec).get("converged", False))}

    def mesh_convergence(self, spec: DesignSpec) -> dict[str, float]:
        """O erro da própria referência: o mesmo projeto numa malha de 96 células por altura.

        As duas malhas amostram estações diferentes (as estações são centros de célula), então a comparação é feita
        **no perfil**: a malha fina é interpolada nas 64 alturas e nas 64 abscissas da grossa, e o que se mede é a
        diferença entre as duas curvas. Comparar os vetores crus seria comparar tamanhos.
        """
        coarse = self.field(spec)
        refined = self._solve_cells(spec, 96)
        n = int(coarse.shape[0] // 2)
        points = self._stations(spec)
        y, x = points[:n, 1], points[n:, 0]
        half = 1.0 / (2.0 * 96)
        y_refined = np.linspace(half, 1.0 - half, 96)
        aspect = float(spec.geometry["aspect"])
        x_refined = np.linspace(half * aspect, aspect - half * aspect, 96)
        u_refined = np.interp(y, y_refined, refined[:96, 0])
        v_refined = np.interp(x, x_refined, refined[96:, 1])
        reference = np.concatenate([coarse[:n, 0], coarse[n:, 1]])
        measured = np.concatenate([u_refined, v_refined])
        difference = float(np.linalg.norm(measured - reference) / max(float(np.linalg.norm(reference)), 1e-12))
        return {"coarse_seconds": self._solve(spec)[0], "refined_relative_l2_on_velocity": difference}

    def _solve_cells(self, spec: DesignSpec, cells: int) -> np.ndarray:
        """``field`` com outra resolução de malha, para o estudo de convergência (sem cache: é outro caso)."""
        root = solver_root()
        if root is None:
            raise RuntimeError("OpenFOAM não encontrado: a família pp_cavity_ghia não pode inventar o campo")
        original, self.cells_per_side = self.cells_per_side, int(cells)
        try:
            directory = Path(tempfile.mkdtemp(prefix="refined-", dir=_cache_root() / self.name))
            case = directory / "case"
            case.mkdir(parents=True)
            try:
                for name, text in self._case_files(spec).items():
                    target = case / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding="utf-8")
                prefix = f"source {root / 'etc' / 'bashrc'} > /dev/null 2>&1"
                _run(["blockMesh"], case, shell_prefix=prefix)
                _run(["simpleFoam"], case, shell_prefix=prefix)
                return self._read_probes(case, spec)
            finally:
                shutil.rmtree(directory, ignore_errors=True)
        finally:
            self.cells_per_side = original

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O que se lê de uma cavidade: a recirculação no fundo, a altura do centro do vórtice e o pico do perfil."""
        values = np.asarray(field, dtype=np.float64).reshape(-1, 2)[: len(points)]
        n = self.cells_per_side
        u_vertical, v_horizontal = values[:n, 0], values[n:, 1]
        y = np.asarray(points)[:n, 1]
        x = np.asarray(points)[n:, 0]
        i_u = int(np.argmin(u_vertical))
        i_v = int(np.argmax(np.abs(v_horizontal)))
        return {"u_min": float(u_vertical[i_u]),                      # a recirculação junto ao fundo
                "u_min_height": float(y[i_u]),
                "v_peak": float(np.max(np.abs(v_horizontal))),
                "v_peak_x": float(x[i_v])}


# ============================================================== pp_airfoil_cfd: aerofólio 2-D com RANS de verdade
def _naca_shape(thickness_pct: float, camber_pct: float, camber_pos: float) -> np.ndarray:
    """As seis ordenadas CST de um NACA de quatro dígitos, com os dígitos podendo ser fracionários.

    É a mesma construção de :func:`pinneapple_design.aero.geometry.naca4`, sem o passo pelo código de quatro dígitos:
    o cliente informa a espessura em %, a curvatura em % e onde ela está, e o que sai é a geometria que o escritor de
    casos do O-grid espera. Em ``(12, 0, 0.4)`` isto devolve exatamente ``REFERENCE["NACA 0012"]`` da campanha, que
    é o que o teste da família confere — a parametrização nova tem de conter as formas verificadas, não parecer-se
    com elas.
    """
    from pinneapple_design.aero.geometry import fit_cst

    m, p, t = camber_pct / 100.0, camber_pos, thickness_pct / 100.0
    if not 0.0 < p < 1.0:
        raise ValueError(f"a posição da curvatura tem de estar entre 0 e 1 do bordo de ataque, não {p:g}")
    b = np.linspace(0, np.pi, 200)
    x = 0.5 * (1 - np.cos(b))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0:
        fore = x < p
        yc = np.where(fore, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dy = np.where(fore, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = dy = np.zeros_like(x)
    theta = np.arctan(dy)
    return fit_cst(x - yt * np.sin(theta), yc + yt * np.cos(theta), x + yt * np.sin(theta), yc - yt * np.cos(theta))


def _campaign_dir() -> Path | None:
    """Onde a campanha publicada de aerofólios escreveu as corridas NACA — a régua da verificação."""
    from pinneapple_hub.zoo import cache_dir

    base = cache_dir() / "datasets" / "airfoil_rans_cst_re4e6_fields"
    versions = sorted((p for p in base.glob("*") if (p / "naca_reference.npz").is_file()), reverse=True)
    return versions[0] if versions else None


class AirfoilRans(FieldFamily):
    """Aerofólio NACA de quatro dígitos resolvido pelo **OpenFOAM** — a forma reduzida do ``pp_airfoil`` com a física.

    O ``pp_airfoil`` devolve o ``Cp`` do potencial exato de Joukowski: correto para o problema dele, e um problema que
    **não é** o de um aerofólio real, porque não tem camada limite, não separa e não tem arrasto de atrito. Esta
    família é a conversão que o catálogo devia a esse caso de uso: a malha em O de 228 painéis por 88 níveis, a
    primeira célula a ``4e-6`` de corda (``y+ ~ 1`` a ``Re 4e6``), o ``simpleFoam`` com ``kOmegaSST`` e o ``Cp`` lido
    das células junto à parede — o mesmo construtor de caso da campanha publicada de aerofólios do repositório
    (:mod:`pinneapple_design.aero`), com a geometria vindo dos parâmetros do cliente em vez de um sorteio.

    **A verificação não é a convergência.** O ``Cl`` e o ``Cd`` que o caso devolve são comparados, quando o projeto cai
    numa das quatro formas NACA que a campanha rodou, com a corrida que a campanha escreveu para a mesma forma e o
    mesmo ângulo (:meth:`campaign_error`): é solver contra solver no mesmo caso, e o número que sai é a distância entre
    a resposta de agora e a que está publicada.

    O espaço de projeto é o do NACA de quatro dígitos — espessura, curvatura e onde ela está — e a condição: ângulo de
    ataque e Reynolds. A verificação vale em ``Re 4e6``, que é o Reynolds da campanha e o da malha; em outro Reynolds a
    malha continua resolvendo, mas a régua publicada não é daquele ponto, e o cartão diz isso.
    """

    name = "pp_airfoil_cfd"
    title = "Aerofólio NACA de quatro dígitos: Cp na superfície, do RANS 2-D do OpenFOAM"
    domain = "aerodynamics / CFD turbulento 2-D, verificado contra a campanha publicada de aerofólios do PINNeAPPle"
    dim = 2
    field_names = ("cp",)
    field_units = ("-",)
    field_scale = (4.0,)
    characteristic_length_m = 1.0                        # corda 1: é o comprimento que a malha e o Re usam
    n_points = 228                                       # os painéis da parede do O-grid (112 + 4 + 112)
    tolerance = 0.10
    equations = EQUATIONS["pp_airfoil_cfd"]
    #: os três dígitos, contínuos: espessura em %, curvatura em %, e a posição da curvatura em fração da corda
    geometry_params = {"thickness_pct": (9.0, 18.0), "camber_pct": (0.0, 6.0), "camber_pos": (0.2, 0.6)}
    operating_params = {"alpha_deg": (-4.0, 14.0), "reynolds_million": (2.0, 6.0)}
    #: níveis do O-grid na direção da parede; o resto da malha é o da campanha (112 por superfície, 4 no bordo)
    nj = 88
    #: iterações do `simpleFoam`; o caso da campanha converge bem antes disto (resíduo 1e-6 em p e 1e-7 em U)
    iterations = 1200
    #: os veredictos do solver que ainda são um campo de referência. O caso que oscila mais que isto é recusado: um
    #: `Cl` que anda 2 % entre uma iteração e a seguinte não é o campo de nenhum projeto, é uma média a escolher
    USABLE = ("converged", "steady-ish", "nearly-steady")
    #: o Reynolds da campanha: é nele que a régua publicada vale
    verification_reynolds = 4.0e6
    reference = Reference(
        name="steady 2-D incompressible RANS, OpenFOAM simpleFoam kOmegaSST, verified against the PINNeAPPle campaign",
        citation=("PINNeAPPle airfoil campaign, dataset airfoil_rans_cst_re4e6_fields (cc-by-4.0): 436 runs on a "
                  "20064-cell O-grid, simpleFoam kOmegaSST, chord 1, U = 1, Cp = 2p; OpenFOAM v2606 aqui, mesma "
                  "malha e mesmo solver, um caso por projeto"),
        assumptions=("turbulento, incompressível, 2-D (uma célula de espessura com patches empty) e estacionário: um "
                     "aerofólio real em ângulo alto separa e a resposta estacionária deixa de existir",
                     "a fronteira externa fica a 200 cordas: mais perto, a sustentação falsifica o arrasto (a 25 "
                     "cordas o Cd sai 48 % alto a 10 graus)",
                     "a malha tem 228 painéis de parede por 88 níveis, com a primeira célula em y+ ~ 1; um projeto "
                     "cujo Cp mude entre duas resoluções não é uma resposta, é uma malha (mesh_convergence mede)",
                     "a verificação contra a campanha vale em Re 4e6 e nas quatro formas NACA que ela rodou; fora "
                     "disso o campo é do solver e a régua publicada não é daquele ponto",
                     "a transição não é modelada: o kOmegaSST é totalmente turbulento, e a este Reynolds isso é "
                     "comparável com o que a campanha fez, não com um ensaio de túnel de baixa turbulência"),
        implements="solver",
        licence="o caso é escrito e resolvido aqui, a cada projeto; a régua de verificação é a campanha cc-by-4.0",
    )

    # -- o caso ---------------------------------------------------------------------------------------------------
    def _shape(self, spec: DesignSpec) -> np.ndarray:
        return _naca_shape(float(spec.geometry["thickness_pct"]), float(spec.geometry["camber_pct"]),
                           float(spec.geometry["camber_pos"]))

    def _grid(self, nj: int | None = None):
        from pinneapple_design.aero.mesh import GridSpec

        return GridSpec(nj=int(nj if nj is not None else self.nj))

    def _reynolds(self, spec: DesignSpec) -> float:
        return float(spec.operating.get("reynolds_million", 4.0)) * 1.0e6

    def validate(self, spec: DesignSpec) -> str:
        """A faixa dos parâmetros, e a única coisa que a geometria não pode ser: uma superfície que se cruza."""
        for key, bounds in self.geometry_params.items():
            value = float(spec.geometry.get(key, np.nan))
            if not np.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                return f"{key} = {value:g} fora de [{bounds[0]:g}, {bounds[1]:g}]"
        for key, bounds in self.operating_params.items():
            value = float(spec.operating.get(key, np.nan))
            if not np.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                return f"{key} = {value:g} fora de [{bounds[0]:g}, {bounds[1]:g}]"
        from pinneapple_design.aero.geometry import valid

        ok, why = valid(self._shape(spec))
        return "" if ok else f"a geometria não é um aerofólio: {why}"

    def _wall_geometry(self, spec: DesignSpec, nj: int | None = None) -> dict[str, np.ndarray]:
        """A geometria da parede do O-grid: centros de face, comprimentos e a normal (``n_body``, para dentro)."""
        from pinneapple_design.aero.case import wall_geometry
        from pinneapple_design.aero.mesh import grid_points

        return wall_geometry(grid_points(self._shape(spec), self._grid(nj)))

    def _wall(self, spec: DesignSpec, nj: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Os 228 centros de face da parede e a normal **para fora** do corpo, na ordem fechada do O-grid."""
        geometry = self._wall_geometry(spec, nj)
        return geometry["centre"], -geometry["n_body"]      # ``n_body`` aponta para dentro do corpo

    def _signature(self, spec: DesignSpec) -> str:
        return _signature({"family": self.name, "geometry": {k: round(float(v), 6) for k, v in spec.geometry.items()},
                           "operating": {k: round(float(v), 6) for k, v in spec.operating.items()},
                           "case": CASE_VERSION, "nj": self.nj, "iterations": self.iterations})

    def _run_case(self, case: Path, spec: DesignSpec, nj: int) -> dict[str, Any]:
        """Escreve, roda e lê um caso: devolve o relatório do solver e o ``Cp`` da parede."""
        from pinneapple_design.aero.case import read_coefficients, write_case
        from pinneapple_design.aero.mesh import grid_points

        shape, grid = self._shape(spec), self._grid(nj)
        reynolds, alpha = self._reynolds(spec), float(spec.operating["alpha_deg"])
        write_case(str(case), shape, alpha, reynolds=reynolds, iterations=self.iterations, grid=grid)
        root = solver_root()
        if root is None:
            raise RuntimeError("OpenFOAM não encontrado: a família pp_airfoil_cfd não pode inventar o campo")
        prefix = f"source {root / 'etc' / 'bashrc'} > /dev/null 2>&1"
        started = time.monotonic()
        output = _run(["simpleFoam"], case, shell_prefix=prefix)
        seconds = time.monotonic() - started
        coefficients = read_coefficients(str(case), grid_points(shape, grid), 1.0 / reynolds, alpha, grid.ni)
        if "Cl" not in coefficients:
            raise RuntimeError(f"o caso de {spec.label or self.name} não escreveu nenhum campo: veja {case}/log")
        report = {"seconds": round(seconds, 2), "backend": "openfoam simpleFoam kOmegaSST", "reynolds": reynolds,
                  "nj": int(nj), "cp": np.asarray(coefficients["wall"]["Cp"], dtype=float),
                  **{key: coefficients[key] for key in ("Cl", "Cd", "Cm", "Cd_pressure", "iterations", "Cl_osc",
                                                        "Cd_osc", "Cm_osc")}}
        # o mesmo veredicto do construtor de casos da campanha: convergiu, quase parado, ou oscilando
        if "SIMPLE solution converged" in output:
            status = "converged"
        elif coefficients["Cl_osc"] < 2e-3 and coefficients["Cd_osc"] < 5e-5:
            status = "steady-ish"
        elif coefficients["Cl_osc"] < 0.02 and coefficients["Cd_osc"] < 1e-3:
            status = "nearly-steady"
        else:
            status = "unsteady"
        report["status"] = status
        report["converged"] = status in self.USABLE
        return report

    def _solve(self, spec: DesignSpec) -> tuple[float, np.ndarray]:
        """Resolve (ou lê do cache) e devolve ``(segundos, Cp (228, 1))`` — o par que a família assina."""
        reason = self.validate(spec)
        if reason:
            raise ValueError(f"{spec.label or self.name}: {reason}")
        signature = self._signature(spec)
        directory = _cache_root() / self.name / signature
        field_path, report_path = directory / "field.npy", directory / "report.json"
        if field_path.is_file() and report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not report.get("converged", True):
                raise CaseNotConverged(f"{spec.label or self.name}: o caso saiu {report.get('status')} "
                                       f"(Cl oscilando {report.get('Cl_osc'):.2%}) em {report.get('seconds')}s; "
                                       f"cache em {directory}")
            return float(report["seconds"]), np.load(field_path)

        directory.mkdir(parents=True, exist_ok=True)
        case = Path(tempfile.mkdtemp(prefix="case-", dir=directory))
        try:
            report = self._run_case(case, spec, self.nj)
            field = report.pop("cp")[:, None]
            if not np.all(np.isfinite(field)):
                raise RuntimeError(f"o Cp de {spec.label or self.name} saiu não finito")
            np.save(field_path, field)
            report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
            if not report.get("converged", False):
                raise CaseNotConverged(f"{spec.label or self.name}: o caso saiu {report.get('status')} "
                                       f"(Cl oscilando {report.get('Cl_osc'):.2%}) em {report['seconds']}s: este "
                                       f"campo não é referência de nada, e o projeto é recusado em vez de médio")
            return float(report["seconds"]), field
        finally:
            shutil.rmtree(case, ignore_errors=True)

    def _report(self, spec: DesignSpec) -> dict[str, Any]:
        self._solve(spec)
        path = _cache_root() / self.name / self._signature(spec) / "report.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    # -- a família -----------------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return self._wall(spec)

    def field(self, spec: DesignSpec) -> np.ndarray:
        return self._solve(spec)[1]

    def solve_report(self, spec: DesignSpec) -> dict[str, Any]:
        return self._report(spec)

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O que se lê de um aerofólio: sustentação, arrasto, momento, a razão entre eles e o pico de sucção.

        O campo que chega aqui já passou pelo ``build``, que o dividiu por ``field_scale``; os números de engenharia
        são do ``Cp`` de verdade, então a escala volta antes de qualquer conta — um ``cp_min`` normalizado seria um
        número que ninguém confere contra a literatura.
        """
        report = self._report(spec)
        cp = np.asarray(field, dtype=np.float64).reshape(-1) * float(self.field_scale[0])
        out = {"cl": float(report.get("Cl", np.nan)), "cd": float(report.get("Cd", np.nan)),
               "cm_quarter_chord": float(report.get("Cm", np.nan)),
               "cd_pressure": float(report.get("Cd_pressure", np.nan)), "cp_min": float(cp.min()),
               "cp_max": float(cp.max()), "cl_pressure": self.field_integral(spec, points, field)}
        out["lift_to_drag"] = out["cl"] / out["cd"] if out["cd"] else float("nan")
        return out

    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float:
        """A **sustentação de pressão** do projeto, integrada do campo que a família devolve.

        É a conta que o próprio solver faz por dentro — ``Σ Cp · n · L`` na parede, girada para a direção da
        sustentação — e é por isso que ela é a métrica e não o L2 do campo: um modelo pode acertar o ``Cp`` ponto a
        ponto e errar a área sob ele. O número tem de sair a menos do atrito do ``Cl`` que o caso reporta; quando não
        sai, um dos dois está errado, e é essa a conferência. O campo normalizado volta à escala física antes de
        integrar, e ``n_body`` aponta para dentro do corpo porque é para dentro que a pressão empurra.
        """
        geometry = self._wall_geometry(spec)
        length = np.asarray(geometry["length"], dtype=float)
        inward = np.asarray(geometry["n_body"], dtype=float)
        cp = np.asarray(field, dtype=np.float64).reshape(-1) * float(self.field_scale[0])
        alpha = math.radians(float(spec.operating["alpha_deg"]))
        lift = np.array([-math.sin(alpha), math.cos(alpha)])
        return float(((cp[:, None] * inward) * length[:, None]).sum(0) @ lift)

    # -- a verificação: solver contra solver, no mesmo caso ------------------------------------------------------
    def campaign_error(self, spec: DesignSpec) -> dict[str, Any]:
        """A distância entre este campo e a corrida que a campanha publicou para a mesma forma e o mesmo ângulo.

        Só há o que comparar quando o projeto cai numa das quatro formas que a campanha rodou e num dos ângulos que ela
        rodou; fora disso devolve ``None`` nos números e a nota de por quê, em vez de comparar com o vizinho mais
        próximo — que é como se fabrica um erro que parece bom. A comparação é ponto a ponto no ``Cp`` da parede (228
        painéis, a mesma ordem de malha) e relativa à norma do campo publicado.
        """
        directory = _campaign_dir()
        if directory is None:
            return {"available": False, "note": "a campanha de aerofólios não está no cache do zoo"}
        data = np.load(directory / "naca_reference.npz")
        thickness = float(spec.geometry["thickness_pct"])
        camber, position = float(spec.geometry["camber_pct"]), float(spec.geometry["camber_pos"])
        alpha = float(spec.operating["alpha_deg"])
        # o projeto só é uma das quatro formas da campanha se os três parâmetros forem os dígitos dela
        code = {(0.0, 12.0): "NACA 0012", (2.0, 12.0): "NACA 2412", (4.0, 12.0): "NACA 4412",
                (4.0, 15.0): "NACA 4415"}.get((round(camber, 6), round(thickness, 6)))
        if code is None or abs(position - 0.4) > 1e-9:
            return {"available": False, "note": "só as quatro formas NACA da campanha (0012, 2412, 4412, 4415, todas "
                                                "com a curvatura em 0.4) têm régua publicada; este projeto não é uma"}
        alpha_deg = np.asarray(data["naca_reference__alpha_deg"], dtype=float)
        shape_id = [str(value) for value in data["naca_reference__shape_id"]]
        rows = [i for i, name in enumerate(shape_id) if name == code and abs(float(alpha_deg[i]) - alpha) <= 1e-9]
        if not rows:
            angles = sorted({float(alpha_deg[i]) for i, name in enumerate(shape_id) if name == code})
            return {"available": False,
                    "note": f"a campanha não rodou {code} em {alpha:g} graus (ela rodou {angles[0]:g} a "
                            f"{angles[-1]:g} de 2 em 2)"}
        closest = rows[0]
        ids = [str(value) for value in data["naca_reference__run_id"]]
        # o p da campanha é a pressão cinemática da célula junto à parede, e lá Cp = 2p (q = 1/2): é a mesma conta
        reference_cp = 2.0 * np.asarray(data["naca_reference__p"][closest][: self.n_points], dtype=float)
        reference_cl = float(data["naca_reference__Cl"][closest])
        reference_cd = float(data["naca_reference__Cd"][closest])
        ours = self.field(spec).reshape(-1)
        if ours.shape != reference_cp.shape:
            return {"available": False, "note": f"o campo tem {ours.shape[0]} painéis e a campanha "
                                                f"{reference_cp.shape[0]}: são malhas diferentes"}
        report = self._report(spec)
        return {"available": True, "run": ids[closest], "status": str(data["naca_reference__status"][closest]),
                "cp_l2_relative": float(np.linalg.norm(ours - reference_cp) / max(np.linalg.norm(reference_cp), 1e-12)),
                "cl_relative": float((report.get("Cl", np.nan) - reference_cl) / reference_cl) if reference_cl
                else float("nan"),
                "cd_relative": float((report.get("Cd", np.nan) - reference_cd) / reference_cd) if reference_cd
                else float("nan"),
                "cl_reference": reference_cl, "cd_reference": reference_cd,
                "note": "solver contra solver: o caso é reescrito e resolvido aqui, e a régua é a corrida publicada"}

    def mesh_convergence(self, spec: DesignSpec) -> dict[str, float]:
        """O erro da própria malha: o mesmo projeto com 30 e com 198 níveis, contra os 88 do campo.

        Os três níveis têm os mesmos 228 painéis de parede (a discretização ao redor vem de ``n_surf``, que não muda),
        então a comparação é no mesmo ponto, sem interpolar: o que se mede é exatamente a dependência que a malha tem
        na direção normal à parede, que é a que decide o atrito. A malha fina roda sem cache, porque é outro caso.
        """
        coarse = self._solve_many(spec, 30)
        reference = self.field(spec).reshape(-1)
        refined = self._solve_many(spec, 198)
        out = {}
        for label, values in (("30", coarse), ("198", refined)):
            out[f"relative_l2_nj{label}"] = float(np.linalg.norm(values - reference)
                                                  / max(float(np.linalg.norm(reference)), 1e-12))
        out["seconds_nj30"] = self._last_seconds
        return out

    #: segundos do último caso resolvido por ``_solve_many`` (o estudo de malha roda dois seguidos)
    _last_seconds: float = 0.0

    def _solve_many(self, spec: DesignSpec, nj: int) -> np.ndarray:
        """``Cp`` na parede com outra resolução normal, para o estudo de convergência (sem cache: é outro caso)."""
        directory = Path(tempfile.mkdtemp(prefix="refined-", dir=_cache_root() / self.name))
        case = directory / "case"
        case.mkdir(parents=True, exist_ok=True)
        try:
            report = self._run_case(case, spec, nj)
            self._last_seconds = float(report["seconds"])
            return np.asarray(report["cp"], dtype=float).reshape(-1)
        finally:
            shutil.rmtree(directory, ignore_errors=True)


P5_FAMILIES = (ChannelBump, ContactBlock, CavityGhia, AirfoilRans)

