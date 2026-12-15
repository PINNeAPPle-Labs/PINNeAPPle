"""Elmer: o caso escrito a partir dos valores, a malha no formato do próprio Elmer e o perfil lido de volta.

O que este módulo é
-------------------
O Elmer FEM é o solucionador multifísico da casa — elementos finitos, GPL, com calor, elasticidade, escoamento e
eletromagnetismo no mesmo binário. Este módulo não é o backend (esse é :class:`~.backends.ElmerBackend`): é o que o
backend precisa para existir sem o binário na mão — o ``.sif`` escrito a partir dos valores do caso, a malha escrita no
formato do próprio Elmer, e o leitor do dump que o Elmer devolve.

O que se confere aqui, e o que **não** se confere
--------------------------------------------------
Conferido por teste: o ``.sif`` sai com os valores do caso em cada bloco (a condutividade, a fonte, as duas temperaturas
de contorno, os pontos da linha amostrada), a malha sai com a numeração de corpos e fronteiras que o ``.sif`` cita, e o
leitor do ``.dat`` devolve colunas nomeadas e recusa um arquivo em que a coluna de coordenada não é a esperada.

**Não** conferido: nada disto rodou nesta máquina. O ``ElmerSolver`` não está instalado aqui e não há daemon de Docker
(medido em 10/12/2026: ``docker info`` não alcança o socket, e a VM Lima que roda o OPM Flow não tem Docker). A sintaxe
do ``.sif`` vem de uma fonte declarada, e não de memória:

* o caso ``fem/tests/mgdyn2D_steady_wire`` do próprio Elmer (a estrutura ``Header`` / ``Simulation`` / ``Body`` /
  ``Equation`` / ``Solver`` / ``Boundary Condition``), herdada por ``app/gemeo/elmer.py`` do repositório
  ``pinneapple-studio``, que **rodou** o Elmer 26.2 na imagem ``openeuler/elmer`` em 30/11/2026: de lá vêm também a
  linha ``ALL DONE`` como marcador de fim, o formato da malha (``mesh.header``, ``mesh.nodes``, ``mesh.elements``,
  ``mesh.boundary``, ``mesh.names``, com 404 = quadrilátero e 202 = linha), a ordem das colunas do ``SaveLine`` (três
  inteiros, depois ``x y z``, depois os campos) e o nome das palavras-chave ``Procedure = "SaveData" "SaveLine"`` e
  ``FileName``.

O que **não** vem de uma rodada é o resto: as palavras-chave do calor (``HeatSolve``/``HeatSolver``,
``Heat Conductivity``, ``Heat Source``, ``Temperature``) e as da elasticidade (``StressSolve``/``StressSolver``,
``Youngs the reference operator framework``, ``Poisson Ratio``, ``Stress Bodyforce 1``, ``Displacement 1``) são as do Elmer tal como a
documentação do projeto as nomeia, e é o primeiro a rodar que as confirma ou as corrige. Um ``.sif`` errado não falha
com erro de sintaxe: ele roda e devolve um campo plausível e errado, então quem rodar primeiro confira o resultado
contra a forma fechada antes de acreditar nele — é para isso que o perfil amostrado sai no ``SolverResults``.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
from collections.abc import Sequence
from pathlib import Path

__all__ = ["BINARY", "MESH_BINARY", "COMMAND_ENV", "IMAGE", "IMAGE_BIN", "MESH_DIR", "SIF", "LINE_DUMP",
           "WORKDIR_TOKEN", "SIDES", "find_binary", "command", "version_from_log", "write_mesh", "write_heat_sif",
           "write_elasticity_sif", "read_line_dump"]

#: O executável que resolve o caso (a suíte tem o ``ElmerGrid`` para ler malhas de outros formatos, que aqui não é
#: usado: a malha é escrita no formato do próprio Elmer, ``write_mesh``).
BINARY = "ElmerSolver"
MESH_BINARY = "ElmerGrid"

#: Onde apontar um Elmer que não está no ``PATH`` do host. Como no MBDyn a variável é a **linha de comando inteira**,
#: porque a rota normal do Elmer é um contentor e um contentor não tem caminho para apontar. ``{workdir}`` é trocado
#: pelo diretório do caso na hora de rodar, que é o que deixa o ``-v`` do Docker receber o caminho absoluto::
#:
#:     export PINNEAPPLE_ELMER='docker run --rm -v {workdir}:/caso -w /caso openeuler/elmer \\
#:         /opt/elmer/bin/ElmerSolver'
COMMAND_ENV = "PINNEAPPLE_ELMER"
WORKDIR_TOKEN = "{workdir}"

#: A imagem em que este projeto já viu o Elmer rodar, e a pasta do binário dentro dela (medido em 30/11/2026:
#: ``ElmerSolver`` e ``ElmerGrid`` em ``/opt/elmer/bin``, e **nenhum ``.sif`` de exemplo**).
IMAGE = "openeuler/elmer"
IMAGE_BIN = "/opt/elmer/bin"

#: A pasta da malha, como o Elmer espera: um diretório com ``mesh.header``, ``mesh.nodes``, ``mesh.elements``,
#: ``mesh.boundary`` e ``mesh.names``.
MESH_DIR = "mesh"
#: O arquivo do caso.
SIF = "case.sif"
#: O dump do ``SaveLine``: o perfil ao longo da linha amostrada, em texto.
LINE_DUMP = "profile.dat"

#: As fronteiras que :func:`write_mesh` numera, na ordem em que ela as escreve. O ``.sif`` cita estes números, então a
#: correspondência fica aqui e não em cada escritor: 1 = x mínimo, 2 = x máximo, 3 = y mínimo, 4 = y máximo.
SIDES = ("left", "right", "bottom", "top")

#: O banner que o ElmerSolver imprime ao começar (``ELMER SOLVER (v 26.2) STARTED AT: ...``): a fonte da versão que vai
#: para a procedência. Não é sondado com ``-v``: a versão que importa é a do binário que rodou o caso.
_VERSION_RE = re.compile(r"ELMER\s+SOLVER\s*\(v\s*([0-9][^)]*)\)", re.IGNORECASE)


def find_binary(name: str = BINARY) -> Path | None:
    """O binário desta máquina: ``$ELMER_HOME/bin``, o ``PATH``, ou ``/opt/elmer/bin`` da imagem do projeto.

    A procura em três lugares é o que faz o adaptador funcionar tanto numa instalação nativa (``ELMER_HOME`` é o que a
    documentação do Elmer manda exportar) quanto dentro do contentor, onde o binário está em ``/opt/elmer/bin``.
    """
    home = os.environ.get("ELMER_HOME")
    if home:
        candidate = Path(home) / "bin" / name
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    for candidate in (Path(IMAGE_BIN) / name, Path("/usr/bin") / name, Path("/usr/local/bin") / name,
                      Path("/opt/homebrew/bin") / name):
        if candidate.is_file():
            return candidate
    return None


def command(*, workdir: Path | str | None = None, name: str = BINARY) -> list[str]:
    """A linha de comando que roda o caso, do ambiente ou do ``PATH``; lista vazia quando não há nenhuma das duas.

    ``workdir`` substitui :data:`WORKDIR_TOKEN` na linha do ambiente — é o que permite montar o diretório do caso no
    contentor com o caminho absoluto que o Docker exige, sem que quem chama tenha de montar a linha à mão.
    """
    override = os.environ.get(COMMAND_ENV, "").strip()
    if override:
        argv = shlex.split(override)
        return [a.replace(WORKDIR_TOKEN, str(workdir)) for a in argv] if workdir is not None else argv
    found = find_binary(name)
    return [str(found)] if found else []


def version_from_log(text: str) -> str | None:
    """A versão que o log do próprio caso anuncia no banner de abertura, ou None se o banner não estiver lá."""
    m = _VERSION_RE.search(text or "")
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------------------------- a malha
def _num(value: float) -> str:
    """Um número como o Elmer o lê: ``repr`` de um ``float`` (``0.0625``, ``1e-05``), nunca um inteiro disfarçado."""
    return repr(float(value))


def write_mesh(*, bounds: Sequence[float] = (0.0, 0.0, 1.0, 1.0), nx: int = 16,
               ny: int = 16) -> dict[str, str]:
    """A malha retangular ``nx`` x ``ny`` no formato do próprio Elmer, um corpo e quatro fronteiras numeradas.

    É escrita aqui em vez de delegada ao ``ElmerGrid`` por um motivo medido: o ``ElmerGrid`` numera os corpos pela
    ordem em que os encontra na etiqueta física, e um ``.sif`` que cita o corpo errado roda e devolve um campo
    plausível e errado. Escrevendo os arquivos, a numeração é a daqui: corpo 1 = o domínio, fronteira 1 = ``x`` mínimo,
    2 = ``x`` máximo, 3 = ``y`` mínimo, 4 = ``y`` máximo (:data:`SIDES`).

    Devolve os cinco arquivos por nome, prontos para serem escritos em ``<caso>/mesh``.
    """
    x0, y0, x1, y1 = (float(v) for v in bounds)
    if not x1 > x0 or not y1 > y0:
        raise ValueError(f"a caixa {tuple(bounds)} não tem área: x1 > x0 e y1 > y0 são necessários")
    nx, ny = int(nx), int(ny)
    if nx < 1 or ny < 1:
        raise ValueError(f"uma malha {nx}x{ny} não tem elemento nenhum")

    xs = [x0 + (x1 - x0) * i / nx for i in range(nx + 1)]
    ys = [y0 + (y1 - y0) * j / ny for j in range(ny + 1)]

    def node(i: int, j: int) -> int:
        return i * (ny + 1) + j + 1

    def cell(i: int, j: int) -> int:
        return i * ny + j + 1

    nodes = [f"{node(i, j)} -1 {_num(xs[i])} {_num(ys[j])} 0.0"
             for i in range(nx + 1) for j in range(ny + 1)]

    # 404 = quadrilátero de 4 nós, 202 = linha de 2 nós: são os códigos de elemento que o Elmer usa nos arquivos dele.
    bulk = "\n".join(f"{cell(i, j)} 1 404 {node(i, j)} {node(i + 1, j)} {node(i + 1, j + 1)} {node(i, j + 1)}"
                     for i in range(nx) for j in range(ny))

    sides: list[tuple[int, int, int, int]] = []            # (fronteira, nó 1, nó 2, elemento pai)
    for j in range(ny):                                     # fronteiras 1 e 2: x mínimo e x máximo
        sides.append((1, node(0, j), node(0, j + 1), cell(0, j)))
        sides.append((2, node(nx, j), node(nx, j + 1), cell(nx - 1, j)))
    for i in range(nx):                                     # fronteiras 3 e 4: y mínimo e y máximo
        sides.append((3, node(i, 0), node(i + 1, 0), cell(i, 0)))
        sides.append((4, node(i, ny), node(i + 1, ny), cell(i, ny - 1)))

    first = nx * ny + 1
    elements = bulk + "\n" + "\n".join(f"{first + k} {side} 202 {n1} {n2}"
                                       for k, (side, n1, n2, _) in enumerate(sides))
    boundary = "\n".join(f"{k} {side} {parent} 0 202 {n1} {n2}"
                         for k, (side, n1, n2, parent) in enumerate(sides, start=1))
    names = ("! ----- names for bodies -----\n$ domain = 1\n"
             "! ----- names for boundaries -----\n"
             + "".join(f"$ {name} = {k}\n" for k, name in enumerate(SIDES, start=1)))
    header = (f"{len(nodes)} {nx * ny + len(sides)} {len(sides)}\n"
              "2\n"
              f"404 {nx * ny}\n"
              f"202 {len(sides)}\n")
    return {"mesh.header": header, "mesh.nodes": "\n".join(nodes) + "\n",
            "mesh.elements": elements + "\n", "mesh.boundary": boundary + "\n", "mesh.names": names}


# ---------------------------------------------------------------------------------------------- o caso
def _line_block(line: Sequence[Sequence[float]], divisions: int, dump_name: str) -> str:
    """O ``Solver 2`` do ``SaveLine``: a linha amostrada e o arquivo de texto em que ele a escreve."""
    (xa, ya), (xb, yb) = (tuple(float(v) for v in point) for point in line)
    return f"""Solver 2
  Equation = "Profil"
  Exec Solver = After All
  Procedure = "SaveData" "SaveLine"
  FileName = "{dump_name}"
  Polyline Coordinates(2,3) = {_num(xa)} {_num(ya)} 0.0 {_num(xb)} {_num(yb)} 0.0
  Polyline Divisions(1) = {int(divisions)}
End
"""


_HEADER = """! {name}
! Escrito por pinneapple_simulation/external_solvers/elmer.py a partir dos valores do caso: cada número abaixo vem de
! um argumento, e nenhum bloco traz palavra que o caso não use.
Check Keywords "Warn"

Header
  Mesh DB "." "{mesh_dir}"
End

Simulation
  Coordinate System = Cartesian 2D
  Simulation Type = Steady
  Steady State Max Iterations = 1
  Output Intervals(1) = 1
End
"""

_LINEAR_SOLVER = """  Linear System Solver = Iterative
  Linear System Iterative Method = BiCGStabl
  Linear System Preconditioning = ILU0
  Linear System Max Iterations = 500
  Linear System Convergence Tolerance = 1.0e-10
  Linear System Abort Not Converged = True
  Linear System Residual Output = 0
"""


def _boundary_conditions(conditions: Sequence[tuple[str, dict[str, float]]], *, keyword: str) -> str:
    """Um ``Boundary Condition`` por contorno, com o nome da fronteira da malha e uma linha por grau de liberdade."""
    out = []
    for k, (name, values) in enumerate(conditions, start=1):
        target = SIDES.index(name) + 1
        lines = "\n".join(f"  {keyword} {dof} = Real {_num(value)}" if len(values) > 1 else
                          f"  {keyword} = Real {_num(value)}"
                          for dof, value in enumerate(values, start=1))
        out.append(f"""Boundary Condition {k}
  Name = "{name}"
  Target Boundaries(1) = {target}
{lines}
End
""")
    return "\n".join(out)


def write_heat_sif(*, k: float = 1.0, source: float = 0.0, dirichlet: Sequence[tuple[str, float]] = (("left", 0.0),
                                                                                                    ("right", 1.0)),
                   line: Sequence[Sequence[float]] = ((0.0, 0.5), (1.0, 0.5)), divisions: int = 16,
                   mesh_dir: str = MESH_DIR, dump_name: str = LINE_DUMP, name: str = "Conducao de calor 2-D") -> str:
    """O ``.sif`` da condução de calor 2-D estacionária: ``-div(k grad T) = source``, com as temperaturas prescritas.

    ``dirichlet`` são ``(fronteira, valor)`` com a fronteira em :data:`SIDES` (``"left"``, ``"right"``, ``"bottom"``,
    ``"top"``) — os mesmos nomes que :func:`write_mesh` numera. ``line`` são os dois extremos da linha em que o
    ``SaveLine`` amostra o campo resolvido; ``divisions`` é quantos pontos ele amostra nela.

    A comparação com forma fechada não está aqui, e sim em :func:`~.contract.conduction_profile`: ``-k T'' = source``
    com só duas temperaturas prescritas tem solução 1-D, e o perfil amostrado é o que a mede.
    """
    return (_HEADER.format(name=name, mesh_dir=mesh_dir) + f"""
Body 1
  Name = "domain"
  Equation = 1
  Material = 1
  Body Force = 1
End

Material 1
  Name = "material"
  Heat Conductivity = {_num(k)}
End

Body Force 1
  Name = "source"
  Heat Source = {_num(source)}
End

Equation 1
  Name = "Heat"
  Active Solvers(1) = 1
End

Solver 1
  Equation = "Heat Equation"
  Variable = "Temperature"
  Procedure = "HeatSolve" "HeatSolver"
  Exec Solver = Always
  Steady State Convergence Tolerance = 1.0e-10
""" + _LINEAR_SOLVER + """End

""" + _line_block(line, divisions, dump_name) + "\n"
            + _boundary_conditions([(side, (value,)) for side, value in dirichlet], keyword="Temperature"))


def write_elasticity_sif(*, E: float, nu: float, clamp: Sequence[str] = ("left",),
                         body_force: Sequence[float] = (0.0, 0.0), line: Sequence[Sequence[float]] = ((0.0, 0.05),
                                                                                              (1.0, 0.05)),
                         divisions: int = 16, mesh_dir: str = MESH_DIR, dump_name: str = LINE_DUMP,
                         name: str = "Elasticidade 2-D") -> str:
    """O ``.sif`` da elasticidade linear 2-D: módulo de Young, coeficiente de Poisson, contorno engastado e corpo.

    O carregamento entra como **força de corpo** (``Stress Bodyforce 1`` / ``2``), e não como tração: é o que um caso
    2-D expresso por :meth:`~.contract.SolverCase.plane_cantilever` traz — a carga distribuída ``q`` (N/m) sobre a
    profundidade ``h`` vira ``q / h`` — e é a mesma convenção do backend FEniCS desta casa.

    A hipótese de estado plano que o Elmer toma em ``Cartesian 2D`` não está escrita aqui porque o backend não a
    mediu: quem rodar este caso primeiro mede a flecha contra a viga e diz qual das duas saiu (as duas diferem por
    ``1 - nu^2``), antes de o número virar referência.
    """
    clamped = ", ".join(f'"{side}"' for side in clamp)
    return (_HEADER.format(name=name, mesh_dir=mesh_dir) + f"""
Body 1
  Name = "domain"
  Equation = 1
  Material = 1
  Body Force = 1
End

Material 1
  Name = "material"
  Youngs Modulus = {_num(E)}
  Poisson Ratio = {_num(nu)}
End

Body Force 1
  Name = "load"
  Stress Bodyforce 1 = {_num(float(body_force[0]))}
  Stress Bodyforce 2 = {_num(float(body_force[1]))}
End

Equation 1
  Name = "Elasticity"
  Active Solvers(1) = 1
End

Solver 1
  Equation = "Elasticity"
  Variable = -dofs 2 Displacement
  Procedure = "StressSolve" "StressSolver"
  Exec Solver = Always
  Steady State Convergence Tolerance = 1.0e-10
""" + _LINEAR_SOLVER + """End

""" + _line_block(line, divisions, dump_name) + "\n"
            + _boundary_conditions([(side, (0.0, 0.0)) for side in clamp], keyword="Displacement")
            + f"\n! engastado em: {clamped}\n")


# ---------------------------------------------------------------------------------------------- o que sai
def read_line_dump(path: Path | str, *, names: Sequence[str] = ("Temperature",),
                   expect: dict[str, float] | None = None) -> dict[str, list[float]]:
    """O ``.dat`` do ``SaveLine`` como colunas nomeadas: ``x``, ``y``, ``z`` e um campo por nome pedido.

    O formato, medido em 30/11/2026 no Elmer 26.2 da imagem ``openeuler/elmer`` (``app/gemeo/elmer.py`` do
    ``pinneapple-studio``): **três colunas inteiras** (índice da linha, índice do ponto, partição), depois ``x y z``,
    depois um valor por campo. O leitor **confere** que o número de colunas de campo é o pedido e que as coordenadas
    dadas em ``expect`` valem em todos os pontos — a coluna errada lida em silêncio daria um resultado errado com cara
    de medido, que é o que este leitor não faz.

    ``expect`` é ``{"y": 0.5, "z": 0.0}`` para uma amostragem em linha reta: se o Elmer passar a escrever outra coisa,
    é aqui que aparece, com o nome da coluna e o valor que não bate.
    """
    linhas = [ln for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not linhas:
        raise ValueError(f"{path}: o dump do SaveLine está vazio")
    n_cols = 3 + 3 + len(names)
    colunas: dict[str, list[float]] = {"x": [], "y": [], "z": [], **{n: [] for n in names}}
    for numero, linha in enumerate(linhas, start=1):
        campos = linha.split()
        if len(campos) != n_cols:
            raise ValueError(f"{path}: linha {numero} tem {len(campos)} colunas, e {n_cols} são esperadas "
                             f"(3 de índice, 3 de coordenada e {len(names)} de campo: {', '.join(names)}) — o formato "
                             f"do SaveLine mudou e a leitura por posição já não vale")
        try:
            x, y, z = (float(campos[3 + i]) for i in range(3))
            valores = [float(campos[6 + i]) for i in range(len(names))]
        except ValueError as exc:
            raise ValueError(f"{path}: linha {numero} não é numérica ({exc}); o dump do SaveLine é só número") from exc
        colunas["x"].append(x)
        colunas["y"].append(y)
        colunas["z"].append(z)
        for nome, valor in zip(names, valores, strict=True):
            colunas[nome].append(valor)
    for coordenada, esperado in (expect or {}).items():
        fora = [v for v in colunas[coordenada] if abs(v - float(esperado)) > 1e-6 * max(abs(float(esperado)), 1.0)]
        if fora:
            raise ValueError(f"{path}: a coluna {coordenada} devia valer {esperado!r} na linha amostrada e vale "
                             f"{fora[0]!r} num dos pontos — o formato do SaveLine mudou de ordem")
    return colunas
