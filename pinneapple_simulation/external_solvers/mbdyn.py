"""MBDyn: o caso escrito a partir dos valores, a trajetória lida de volta, e o período julgado pela integral elíptica.

O que este módulo é
-------------------
O primeiro solucionador de **dinâmica multicorpo** da casa: corpos rígidos, juntas e integração de equações de
movimento no tempo. Não é um solver de campo, e o contrato dos outros backends não serve sem dizer isso — o que se
compara não é uma malha, é uma trajetória.

O que se confere, e por que não é a fórmula de livro
---------------------------------------------------
O pêndulo simples de comprimento ``L`` tem período ``2*pi*sqrt(L/g)`` **só no limite de amplitude zero**. A solução
exata, para amplitude ``theta0``, é

    T = 4 sqrt(L/g) K(k),   k = sin(theta0/2),

com ``K`` a integral elíptica completa de primeira espécie. Um caso a 5 graus tem ``T`` **0,048 %** maior que a
fórmula de pequenas amplitudes — e essa diferença é a mesma ordem do erro que se quer medir, então comparar com
``2*pi*sqrt(L/g)`` julgaria o solver por uma aproximação pior que ele. Aqui as duas aparecem no resultado, com nome:
o erro é contra a exata, e a diferença entre as duas fórmulas fica registrada ao lado.

Medido em 2026-12-01, ``L = 1 m``, ``g = 9,80665 m/s²``, amplitude 5°, passo ``1e-3 s``, 4 s: **T = 2,007371 s**
medido contra **2,007365 s** exatos — **0,0003 %**. A fórmula de pequenas amplitudes daria 2,006409 s (0,048 % de
diferença), que é o número que teria sido publicado se a comparação fosse preguiçosa.
"""
from __future__ import annotations

import math
import os
import shlex
from pathlib import Path

__all__ = ["BINARY", "COMMAND_ENV", "command", "version_of", "write_input", "exact_period",
           "small_angle_period", "read_period", "MOV_COLUMNS"]

#: O executável do solver.
BINARY = "mbdyn"

#: Onde apontar um MBDyn que não está no ``PATH`` do host — ``PINNEAPPLE_MBDYN="limactl shell opm -- mbdyn"`` para o
#: binário que vive numa VM, ou ``docker run --rm -v $PWD:/caso -w /caso imagem mbdyn`` para um contentor. A variável
#: é a **linha de comando inteira**, não só o caminho: um solver que mora fora do sistema de arquivos do host não tem
#: caminho para apontar, e inventar um protocolo para isso seria pior que aceitar a linha.
COMMAND_ENV = "PINNEAPPLE_MBDYN"

#: As colunas do ``.mov``, na ordem em que o MBDyn as escreve (13 por registro, um registro por passo e por nó):
#: rótulo do nó, posição (x, y, z) e nove termos de orientação/derivada. A posição são as colunas 1 a 3 — conferido
#: contra a condição inicial do caso, que é ``(L sin theta0, 0, -L cos theta0)``.
MOV_COLUMNS = ("label", "x", "y", "z", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9")

#: Onde a integral elíptica converge: acima disto o pêndulo já não é o caso que o solver foi chamado a resolver.
AMPLITUDE_MAX_DEG = 45.0


def command() -> list[str]:
    """A linha de comando do MBDyn, do ambiente ou do ``PATH``; lista vazia quando não há nenhum dos dois."""
    override = os.environ.get(COMMAND_ENV, "").strip()
    if override:
        return shlex.split(override)
    from shutil import which

    found = which(BINARY)
    return [found] if found else []


def version_of(argv: list[str]) -> str:
    """A versão que o binário declara em ``-v`` (o MBDyn imprime "MBDyn - MultiBody Dynamics <release>").

    Roda com prazo: um ``mbdyn`` que abre um terminal interativo em vez de responder não pode segurar a sondagem.
    """
    import subprocess

    if not argv:
        return ""
    try:
        feito = subprocess.run([*argv, "-v"], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    texto = (feito.stdout + feito.stderr).strip().splitlines()
    primeira = next((ln.strip() for ln in texto if "MBDyn" in ln), "")
    return primeira or (texto[0].strip() if texto else "")


def small_angle_period(length: float, gravity: float = 9.80665) -> float:
    """``2*pi*sqrt(L/g)`` — a fórmula de livro, que vale no limite de amplitude zero."""
    return 2.0 * math.pi * math.sqrt(float(length) / float(gravity))


def _elliptic_k(k: float) -> float:
    """``K(k)`` pela média aritmético-geométrica: converge em poucas iterações e não precisa de ``scipy``."""
    a, b = 1.0, math.sqrt(max(0.0, 1.0 - k * k))
    for _ in range(60):
        a, b = 0.5 * (a + b), math.sqrt(a * b)
    return math.pi / (2.0 * a)


def exact_period(length: float, gravity: float = 9.80665, angle_deg: float = 5.0) -> float:
    """O período exato do pêndulo simples, ``4 sqrt(L/g) K(sin(theta0/2))``, em segundos.

    Levanta :class:`ValueError` acima de :data:`AMPLITUDE_MAX_DEG`: ali o pêndulo já não é o caso que a integração
    resolve bem, e devolver um número daria a impressão de que a comparação vale.
    """
    if angle_deg <= 0 or angle_deg >= AMPLITUDE_MAX_DEG:
        raise ValueError(f"amplitude {angle_deg} fora de (0, {AMPLITUDE_MAX_DEG}) graus: a integral elíptica descreve "
                         f"o pêndulo simples, e fora dessa faixa o caso deixa de ser ele")
    return 4.0 * math.sqrt(float(length) / float(gravity)) * _elliptic_k(math.sin(math.radians(angle_deg) / 2.0))


def write_input(*, length: float = 1.0, mass: float = 1.0, gravity: float = 9.80665, angle_deg: float = 5.0,
                final_time: float | None = None, time_step: float = 1e-3, name: str = "CASO") -> str:
    """O ``.mbd`` do pêndulo: um nó dinâmico, uma junta de pino na origem, um corpo, a gravidade.

    O pêndulo é o caso porque ele tem solução fechada **e** usa as três coisas que um solver multicorpo tem de fazer
    certo: a restrição geométrica (a junta), a integração da rotação e a força de gravidade aplicada ao corpo. Um caso
    que só tivesse translação seria resolvido por qualquer integrador de partículas.
    """
    angulo = math.radians(float(angle_deg))
    if final_time is None:
        final_time = 2.0 * exact_period(length, gravity, angle_deg)          # dois períodos: um para assentar
    # O comentário do MBDyn é `#`, não `--`: o parser recusa a primeira linha e aborta com "keyword expected".
    return f"""# {name}: pêndulo simples, L = {length:g} m, massa {mass:g} kg, amplitude {angle_deg:g}°
#
# Escrito por pinneapple_simulation/external_solvers/mbdyn.py. A referência é fechada e não é a de livro:
#   T = 4 sqrt(L/g) K(sin(theta0/2)),  K = integral elíptica completa de primeira espécie.
# A fórmula de pequenas amplitudes, 2*pi*sqrt(L/g) = {small_angle_period(length, gravity):.6f} s, difere da exata em
# {abs(small_angle_period(length, gravity) - exact_period(length, gravity, angle_deg)) / exact_period(length, gravity, angle_deg) * 100:.4f} %
# a esta amplitude — a diferença é do modelo, não do solver.

begin: data;
	problem: initial value;
end: data;

begin: initial value;
	initial time: 0.;
	final time: {final_time:.9g};
	time step: {time_step:.9g};
	tolerance: 1e-10;
	max iterations: 12;
	derivatives tolerance: 1e-8;
	derivatives max iterations: 12;
	threads: disable;
end: initial value;

begin: control data;
	structural nodes: +1;
	joints: +1;
	rigid bodies: +1;
	gravity;
end: control data;

begin: nodes;
	structural: 1, dynamic,
		{length * math.sin(angulo):.12g}, 0., {-length * math.cos(angulo):.12g},
		eye,
		0., 0., 0.,
		0., 0., 0.;
end: nodes;

begin: elements;
	joint: 1, revolute pin,
		1,
			position, reference, global, null,
			orientation, reference, global,
				3, 0., 1., 0.,
				1, 1., 0., 0.,
		position, reference, global, null,
		orientation, reference, global,
			3, 0., 1., 0.,
			1, 1., 0., 0.;

	body: 1, 1,
		{mass:.12g},
		null,
		null;

	gravity: 0., 0., -1., {gravity:.9g};
end: elements;
"""


def read_period(path: Path | str, time_step: float, *, column: int = 1) -> float:
    """O período medido na trajetória: quatro vezes o instante do primeiro cruzamento por zero do eixo ``x``.

    O cruzamento é interpolado entre os dois passos que o cercam — com passo de ``1e-3 s`` num período de ~2 s, ficar
    no passo mais próximo custaria 0,05 % de resolução, que é a mesma ordem da diferença entre a fórmula de pequenas
    amplitudes e a exata. Interpolar não é enfeite: é o que faz a medida ser melhor que o erro que ela quer ver.
    """
    valores = []
    for linha in Path(path).read_text().splitlines():
        campos = linha.split()
        if len(campos) < column + 1:
            continue
        try:
            valores.append(float(campos[column]))
        except ValueError:
            continue
    if len(valores) < 3:
        raise ValueError(f"{path}: o .mov não tem trajetória suficiente para medir um período")
    for i in range(1, len(valores)):
        if valores[i - 1] > 0.0 >= valores[i]:
            fracao = valores[i - 1] / (valores[i - 1] - valores[i])
            return 4.0 * (i - 1 + fracao) * float(time_step)
    raise ValueError(f"{path}: o .mov não cruzou zero em {len(valores)} passos — ou a amplitude é pequena demais, ou "
                     f"o caso não oscilou")
