"""MOOSE: o caso escrito na sintaxe de blocos, o CSV lido de volta e os extremos julgados pela forma fechada.

O que este módulo é
-------------------
O MOOSE (Idaho National Laboratory, LGPL-2.1) não é um solucionador: é uma plataforma de elementos finitos em que cada
termo da equação é um objeto nomeado no arquivo de entrada — um *Kernel* para o operador, um *BC* para o contorno, um
*Postprocessor* para o número que se quer ler. Um caso do MOOSE é, portanto, um ``.i`` na sintaxe de blocos, e é esse
arquivo que este módulo escreve a partir dos valores do caso neutro.

O que se confere aqui, e o que **não** se confere
--------------------------------------------------
Conferido por teste: o ``.i`` sai com os valores do caso nos blocos que os usam (malha, condutividade, fonte, as duas
temperaturas prescritas, os pós-processadores), o leitor do CSV devolve as colunas por nome e recusa um arquivo cujo
cabeçalho não bate com os dados, e o veredito de ambiente nunca levanta.

**Não** conferido: nada disto rodou nesta máquina, e o ``moose-opt`` não está instalado nela (medido em 10/12/2026:
nem no ``PATH`` nem em ``/opt``, e MOOSE não é distribuído como binário — é compilado do fonte com o libMesh e o PETSc
junto). O que é declarado como documentação do MOOSE e não como medição:

* os objetos usados são **do framework**, e não do módulo ``heat_conduction``: ``Diffusion`` com a propriedade de
  material ``coef`` é a condução ``-div(k grad T)``, e ``BodyForce`` é o termo de fonte — escolhidos assim para que um
  build só do framework (que é o que a maioria das instalações tem) rode o caso;
* ``NodalExtremeValue`` com ``value_type = max`` e ``min`` são os pós-processadores que publicam os extremos, e o
  ``CSV`` com ``file_base`` explícito é o que escreve ``results.csv`` — o nome é declarado no caso justamente para não
  depender do nome que o app daria sozinho;
* o sinal da fonte segue a convenção do caso neutro, ``-div(k grad T) = source``. É a primeira coisa a conferir numa
  rodada com fonte diferente de zero: um sinal trocado dá um perfil plausível e errado, e é por isso que
  :func:`conduction_extremes` publica o mínimo e o máximo da forma fechada junto.

Sem marcador de fim: o MOOSE não tem uma linha que este projeto tenha medido como "acabou". O veredito de uma rodada é
o do backend a numerical-computing environment — código de saída 0 **e** o CSV escrito —, e não um marcador inventado.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
from collections.abc import Sequence
from pathlib import Path

__all__ = ["BINARY", "COMMAND_ENV", "INPUT", "CSV", "WORKDIR_TOKEN", "find_binary", "command", "write_input",
           "read_csv", "conduction_extremes"]

#: O executável de um app MOOSE otimizado. ``moose-opt`` é o nome do app de exemplo que o próprio MOOSE compila
#: (``moose/test``); um app real é ``<app>-opt`` e se aponta com :data:`COMMAND_ENV`.
BINARY = "moose-opt"

#: Onde apontar o app que não está no ``PATH`` — a linha de comando inteira, como no MBDyn e no Elmer, porque um app
#: compilado costuma viver dentro de um contentor ou de uma árvore de build::
#:
#:     export PINNEAPPLE_MOOSE='/caminho/para/minha-app-opt'
COMMAND_ENV = "PINNEAPPLE_MOOSE"
WORKDIR_TOKEN = "{workdir}"

#: O arquivo do caso e o CSV que ele declara (``file_base`` no bloco ``Outputs``).
INPUT = "case.i"
CSV = "results.csv"

#: O banner de abertura, quando o app o imprime (``MOOSE Version: ...``). A expressão é permissiva de propósito: uma
#: versão que não for lida não vira procedência, e o relatório a marca como não verificada em vez de a inventar.
_VERSION_RE = re.compile(r"MOOSE\s+Version\s*:?\s*(\S.*)", re.IGNORECASE)


def find_binary(name: str = BINARY) -> Path | None:
    """O app desta máquina no ``PATH``; ``None`` quando não há nenhum (o MOOSE não tem pacote de binário)."""
    found = shutil.which(name)
    return Path(found) if found else None


def command(*, workdir: Path | str | None = None, name: str = BINARY) -> list[str]:
    """A linha de comando que roda o caso, do ambiente ou do ``PATH``; lista vazia quando não há nenhuma das duas.

    ``workdir`` substitui :data:`WORKDIR_TOKEN` na linha do ambiente, para a mesma rota de contentor que o Elmer usa.
    """
    override = os.environ.get(COMMAND_ENV, "").strip()
    if override:
        argv = shlex.split(override)
        return [a.replace(WORKDIR_TOKEN, str(workdir)) for a in argv] if workdir is not None else argv
    found = find_binary(name)
    return [str(found)] if found else []


def version_from_log(text: str) -> str | None:
    """A versão que o log do app anuncia, ou None quando ele não a imprime (aí a procedência fica sem versão)."""
    m = _VERSION_RE.search(text or "")
    return m.group(1).strip().splitlines()[0][:120] if m else None


def _num(value: float) -> str:
    return repr(float(value))


def write_input(*, k: float = 1.0, source: float = 0.0, bounds: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
                nx: int = 16, ny: int = 16, dirichlet: Sequence[tuple[str, float]] = (("left", 0.0), ("right", 1.0)),
                file_base: str = "results", name: str = "Conducao de calor 2-D") -> str:
    """O ``.i`` da condução de calor 2-D estacionária: ``-div(k grad T) = source`` neste retângulo.

    ``bounds`` é ``(x0, y0, x1, y1)`` e vira o ``GeneratedMesh``; ``dirichlet`` são ``(contorno, valor)`` com o nome do
    contorno como o ``GeneratedMesh`` o nomeia (``"left"``, ``"right"``, ``"bottom"``, ``"top"``). A condutividade vai
    para o material como ``coef``, que é o nome que o kernel ``Diffusion`` lê.

    O que este arquivo **não** promete é o campo: o MOOSE escreve campos em Exodus, e o que se lê de volta aqui são os
    pós-processadores do CSV. Um campo deste caso sai pelo Exodus, que este módulo não lê — e não finge ler.
    """
    x0, y0, x1, y1 = (float(v) for v in bounds)
    if not x1 > x0 or not y1 > y0:
        raise ValueError(f"a caixa {tuple(bounds)} não tem área: x1 > x0 e y1 > y0 são necessários")
    nx, ny = int(nx), int(ny)
    if nx < 1 or ny < 1:
        raise ValueError(f"uma malha {nx}x{ny} não tem elemento nenhum")
    bcs = "\n".join(f"""  [{side}]
    type = DirichletBC
    variable = T
    boundary = {side}
    value = {_num(value)}
  []""" for side, value in dirichlet)
    return f"""# {name} — escrito por pinneapple_simulation/external_solvers/moose.py a partir dos valores do caso.
# -div(k grad T) = source, com as temperaturas prescritas nos contornos nomeados abaixo.
# Objetos do framework (Diffusion, BodyForce, DirichletBC, NodalExtremeValue, CSV): um build sem o módulo
# heat_conduction roda este caso.

[Mesh]
  type = GeneratedMesh
  dim = 2
  nx = {nx}
  ny = {ny}
  xmin = {_num(x0)}
  xmax = {_num(x1)}
  ymin = {_num(y0)}
  ymax = {_num(y1)}
[]

[Variables]
  [T]
  []
[]

[Kernels]
  [conduction]
    type = Diffusion
    variable = T
  []
  [source]
    type = BodyForce
    variable = T
    value = {_num(source)}
  []
[]

[BCs]
{bcs}
[]

[Materials]
  [conductivity]
    type = GenericConstantMaterial
    prop_names = 'coef'
    prop_values = '{_num(k)}'
  []
[]

[Postprocessors]
  [T_max]
    type = NodalExtremeValue
    variable = T
    value_type = max
  []
  [T_min]
    type = NodalExtremeValue
    variable = T
    value_type = min
  []
[]

[Executioner]
  type = Steady
  solve_type = NEWTON
  nl_abs_tol = 1e-12
  nl_rel_tol = 1e-12
[]

[Outputs]
  [csv]
    type = CSV
    file_base = {file_base}
  []
[]
"""


def read_csv(path: Path | str, *, required: Sequence[str] = ("time",)) -> dict[str, list[float]]:
    """O CSV que o objeto ``CSV`` do MOOSE escreve: um cabeçalho com os nomes e uma linha por passo.

    Devolve ``{coluna: [valores]}``. Recusa um arquivo em que uma linha tem colunas a menos que o cabeçalho, ou em que
    falta uma coluna de ``required``: ler por posição um cabeçalho que mudou daria o número errado com o nome certo.
    """
    linhas = [ln.strip() for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(linhas) < 2:
        raise ValueError(f"{path}: o CSV do MOOSE precisa de cabeçalho e de pelo menos uma linha")
    nomes = [n.strip() for n in linhas[0].split(",")]
    faltando = [n for n in required if n not in nomes]
    if faltando:
        raise ValueError(f"{path}: o cabeçalho {nomes} não tem {', '.join(faltando)}")
    colunas: dict[str, list[float]] = {n: [] for n in nomes}
    for numero, linha in enumerate(linhas[1:], start=2):
        campos = [c.strip() for c in linha.split(",")]
        if len(campos) != len(nomes):
            raise ValueError(f"{path}: linha {numero} tem {len(campos)} colunas e o cabeçalho {len(nomes)}")
        try:
            valores = [float(c) for c in campos]
        except ValueError as exc:
            raise ValueError(f"{path}: linha {numero} não é numérica ({exc}); o CSV do MOOSE é só número") from exc
        for nome, valor in zip(nomes, valores, strict=True):
            colunas[nome].append(valor)
    return colunas


def conduction_extremes(*, L: float, k: float, source: float, left: float, right: float) -> tuple[float, float]:
    """``(T_min, T_max)`` da solução fechada de ``-k T'' = source`` com ``T(0) = left`` e ``T(L) = right``.

    Serve para julgar os dois números que o MOOSE publica como pós-processador: a parábola
    ``T = T0 + (T1 - T0) x / L + source x (L - x) / (2k)`` tem o extremo em ``x = L/2 + (T1 - T0) k / (source L)``
    quando ele cai dentro do domínio, e nos contornos quando não cai. É a mesma conta de
    :func:`~.contract.conduction_profile`, resolvida para o extremo em vez de amostrada.
    """
    t0, t1 = float(left), float(right)
    length, kk, s = float(L), float(k), float(source)
    ends = sorted((t0, t1))
    if s == 0.0:
        return ends[0], ends[1]
    slope = (t1 - t0) / length
    curvature = s / (2.0 * kk)
    x = 0.5 * length + slope / (2.0 * curvature)
    if not 0.0 < x < length:
        return ends[0], ends[1]
    middle = t0 + slope * x + curvature * x * (length - x)
    return min(t0, t1, middle), max(t0, t1, middle)
