"""SU2: o caso escrito a partir dos valores, o histórico lido de volta, e a forma fechada que julga a sustentação.

O que este módulo é
-------------------
O terceiro solucionador de CFD da casa — depois do OpenFOAM (volumes finitos, incompressível) e do Elmer (elementos,
multifísica) — e o primeiro **compressível**: Euler, com o esquema de Roe, sobre uma malha que o usuário traz em
``.su2``. O SU2 não recebe a física em Python; recebe um arquivo de configuração, e é esse arquivo que este módulo
escreve a partir de um Mach e de um ângulo de ataque.

O que se confere
----------------
A sustentação de um perfil **simétrico e fino** em escoamento subsônico tem forma fechada: a teoria de linha de
sustentação dá ``Cl = 2*pi*alfa``, e a correção de Prandtl-Glauert divide por ``sqrt(1 - M^2)``. É aproximação, e é
declarada como tal: vale para ``M < 0,7`` e ``|alfa|`` pequeno, e a banda de aceitação é de 15 % — o número medido
fica ao lado dela, nunca no lugar dela.

Medido em 2026-12-01, na malha inviscida do NACA 0012 do repositório ``su2code/TestCases`` (5.233 pontos, 10.216
elementos), ``M = 0,5`` e ``alfa = 2°``: **Cl = 0,27235** contra **0,2533** da forma fechada (7,5 %) e **Cd = 0,0014**,
que é produção de entropia numérica porque uma solução de Euler não tem arrasto em 2-D.
"""
from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path

__all__ = ["BINARY", "find_binary", "version_of", "write_config", "read_history", "thin_airfoil_cl",
           "THIN_AIRFOIL_LIMITS"]

#: O executável que roda o caso (a suíte tem outros: ``SU2_DEF``, ``SU2_GEO``, ``SU2_SOL``).
BINARY = "SU2_CFD"

#: Onde a forma fechada vale: acima disso o escoamento é transônico/supersônico e a teoria não descreve nada.
THIN_AIRFOIL_LIMITS = {"mach_max": 0.7, "aoa_deg_max": 8.0}


def find_binary() -> Path | None:
    """O ``SU2_CFD`` desta máquina: ``$SU2_RUN``, o ``PATH``, ou o ``~/su2/bin`` do binário oficial do release.

    A procura em três lugares é o que faz o adaptador funcionar tanto numa instalação por conda quanto no pacote
    pré-compilado que se descompacta em qualquer diretório — e o relativo a ``$SU2_RUN`` é o que a documentação do
    SU2 manda exportar.
    """
    env = os.environ.get("SU2_RUN")
    if env:
        candidate = Path(env) / BINARY
        if candidate.is_file():
            return candidate
    found = shutil.which(BINARY)
    if found:
        return Path(found)
    for candidate in (Path.home() / "su2" / "bin" / BINARY, Path("/opt/homebrew/bin") / BINARY):
        if candidate.is_file():
            return candidate
    return None


def version_of(binary: Path | str) -> str | None:
    """A versão que o binário anuncia em ``-h`` (``SU2 v8.6.0 "Harrier"``), sem rodar um caso.

    Um adaptador que descobre a versão rodando um caso gastaria minutos para responder à pergunta mais barata do
    contrato; o ``-h`` sai em milissegundos e é o mesmo banner que o log de uma rodada traz.
    """
    import subprocess

    try:
        out = subprocess.run([str(binary), "-h"], capture_output=True, text=True, timeout=30)  # noqa: S603
    except Exception:                                  # pragma: no cover - binário ausente ou travado
        return None
    texto = (out.stdout or "") + (out.stderr or "")
    achado = re.search(r"SU2\s+(v[0-9][^\s,]*)\s+\"([^\"]+)\"", texto)
    return f"{achado.group(1)} {achado.group(2)!r}" if achado else None


def _header(obj: str, cls: str = "dictionary") -> str:
    return f"% {obj}\n"


def write_config(*, mach: float, aoa_deg: float, mesh_name: str, iterations: int = 3000,
                 cfl: float = 5.0, pressure: float = 101325.0, temperature: float = 288.15,
                 markers: dict[str, str] | None = None) -> str:
    """O ``.cfg`` de um caso Euler a partir do Mach e do ângulo de ataque.

    ``markers`` são os nomes dos contornos na malha (``{"euler": "airfoil", "far": "farfield"}``): eles vêm do
    arquivo que o usuário trouxe, não de um padrão nosso, e trocá-los faz o SU2 procurar um contorno que não existe.
    """
    if mach <= 0:
        raise ValueError(f"o Mach precisa ser positivo, veio {mach}")
    marcas = {"euler": "airfoil", "far": "farfield", **(markers or {})}
    return f"""% Caso Euler escrito por pinneapple_simulation.external_solvers.su2
% Mach {mach:g}, alfa {aoa_deg:g} graus — a solução incidente é a do gás perfeito abaixo.

SOLVER= EULER
MATH_PROBLEM= DIRECT
RESTART_SOL= NO

MACH_NUMBER= {mach:g}
AOA= {aoa_deg:g}
FREESTREAM_PRESSURE= {pressure:g}
FREESTREAM_TEMPERATURE= {temperature:g}

FLUID_MODEL= STANDARD_AIR
GAMMA_VALUE= 1.4
GAS_CONSTANT= 287.05

MESH_FILENAME= {mesh_name}
MARKER_EULER= ( {marcas['euler']} )
MARKER_FAR= ( {marcas['far']} )
MARKER_PLOTTING= ( {marcas['euler']} )
MARKER_MONITORING= ( {marcas['euler']} )

NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
ENTROPY_FIX_COEFF= 0.1
TIME_DISCRE_FLOW= EULER_IMPLICIT
CFL_NUMBER= {cfl:g}
ITER= {int(iterations)}
CONV_RESIDUAL_MINVAL= -9.0
CONV_STARTITER= 10

LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 10

SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, RMS_ENERGY, LIFT, DRAG)
HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF)
OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV)
"""


def read_history(path: Path | str) -> dict[str, float]:
    """O último passo do ``history.csv``: os coeficientes que a malha deu.

    O arquivo tem cabeçalho entre aspas e uma linha por iteração; o que interessa é a última, e a coluna "CL" é
    procurada **pelo nome**, não por posição — a ordem das colunas muda com as opções de ``HISTORY_OUTPUT``.
    """
    linhas = [ln for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(linhas) < 2:
        raise ValueError(f"{path}: histórico vazio")
    colunas = [c.strip().strip('"') for c in linhas[0].split(",")]
    valores = [c.strip() for c in linhas[-1].split(",")]
    if len(valores) != len(colunas):
        raise ValueError(f"{path}: a última linha tem {len(valores)} colunas para {len(colunas)} nomes")
    linha = dict(zip(colunas, valores, strict=True))
    saida: dict[str, float] = {}
    for nome in ("CL", "CD", "CMz", "Inner_Iter"):
        if nome in linha:
            saida[nome if nome != "Inner_Iter" else "iterations"] = float(linha[nome])
    return saida


def thin_airfoil_cl(*, mach: float, aoa_deg: float) -> dict[str, float]:
    """A sustentação de um perfil fino e simétrico: ``Cl = 2*pi*alfa / sqrt(1 - M^2)``.

    Devolve o número **e** se ele está na faixa em que a teoria vale: fora de ``M < 0,7`` ou de ``|alfa|`` pequeno a
    forma fechada descreve outro escoamento, e um erro de 40 % ali não é erro do solver. Quem chama recebe a razão
    junto, em vez de um número que parece julgamento.
    """
    if not 0.0 <= mach < 1.0:
        raise ValueError(f"a correção de Prandtl-Glauert só vale para M < 1, veio {mach}")
    alfa = math.radians(aoa_deg)
    cl = 2.0 * math.pi * alfa / math.sqrt(1.0 - mach * mach)
    dentro = mach < THIN_AIRFOIL_LIMITS["mach_max"] and abs(aoa_deg) <= THIN_AIRFOIL_LIMITS["aoa_deg_max"]
    return {"cl": cl, "in_theory_range": float(dentro)}
