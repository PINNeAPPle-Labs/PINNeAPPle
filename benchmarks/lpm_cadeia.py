"""A cadeia de treinos: o que pode ser lançado hoje, o que está bloqueado e por quê, e como retomar.

Por que este módulo existe
--------------------------
As rodadas da campanha eram lançadas por scripts descartáveis em ``/tmp`` (`cadeia_noturna.py`, `cadeia2.py`, ...),
um por noite, cada um com a sua cópia do comando. Isso custou três coisas: o comando de cada rodada ficou fora do
repositório, a ordem só existia na cabeça de quem lançou, e uma máquina desligada no meio deixava trabalho sem registro
— a rodada de três sementes de 30/11/2026 foi interrompida às 09h e não deixou nada, porque o cartão só é escrito no
fim e não havia checkpoint em disco.

Aqui a cadeia é dado: cada rodada aponta para um item de :mod:`benchmarks.lpm_fila`, e um item tem **ou** o comando
que o executa **ou** o bloqueio que explica por que ele ainda não é executável. ``--lista`` mostra os dois; lançar
exige que o comando exista.

O que este módulo **não** faz
----------------------------
Não treina nada por conta própria: chama ``benchmarks.lpm_campaign``, que é quem sabe medir. E não marca item como
feito — quem mede é que escreve o estado na fila.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from benchmarks.lpm_fila import FILA

__all__ = ["Rodada", "CADEIA", "Da", "executaveis", "bloqueadas", "markdown", "lancar", "main"]

#: onde as rodadas escrevem por padrão; fora do repositório, porque dataset e peso são grandes e locais
SAIDA_PADRAO = Path.home() / "lpm-campaign"


@dataclass(frozen=True)
class Rodada:
    """Uma rodada executável: o item da fila que ela fecha, o comando, e o custo medido."""

    item_id: str
    porque: str
    argv: tuple[str, ...] = ()
    horas: float = 0.0
    bloqueio: str = ""

    @property
    def executavel(self) -> bool:
        return bool(self.argv) and not self.bloqueio


#: A cadeia, na ordem da fila. Um item sem ``argv`` precisa de trabalho antes de precisar de máquina — e é isso que
#: o ``bloqueio`` diz, para que a lista não prometa uma rodada que não existe.
CADEIA: tuple[Rodada, ...] = (
    Rodada("wing_padrao",
           "três sementes nas 1.200 épocas: separa mínimo real de sorte de inicialização, e é o número que a rodada "
           "interrompida de 30/11 ia produzir",
           ("--families", "pp_shift_wing", "--stage", "train", "--scale", "full", "--epochs", "1200",
            "--replicates", "3", "--progress-every", "300"),
           horas=9.0),
    Rodada("elmer",
           "o caso de magnetostática tem de ser escrito antes de rodar; mora na API do Studio, não aqui",
           bloqueio="o caso estático ficou pronto em 30/11 (app/gemeo/elmer.py, solenoide conferido contra "
                    "μ0 N² π r_m²/l com −3,26 % em l/a = 10). O que falta não é máquina nem sintaxe: é ligar o caso "
                    "ao pipeline do gêmeo e cobrir harmônico e transiente, no repositório privado",
           horas=4.0),
    Rodada("opm",
           "o quarto escopo do gêmeo não roda hoje porque o programa não tem imagem nem pacote",
           bloqueio="compilar o OPM Flow em contêiner leva 1 a 2 dias de máquina, e a receita de build ainda não "
                    "existe neste repositório",
           horas=36.0),
    Rodada("wing3d",
           "a primeira das seis conversões 3-D; as outras cinco repetem o que ela ensinar",
           bloqueio="a família existe e é analítica (o campo sai da teoria); convertê-la é **resolver** o caso 3-D — "
                    "geometria, malha e solver — e não há escritor de caso 3-D. O escritor de caso 2-D existe "
                    "(pinneapple_design.aero.case); o 3-D não. Código antes de máquina",
           horas=4.0),
    Rodada("pump", "conversão 2 de 6, com a curva de altura versus vazão como conferência",
           bloqueio="depende do escritor de caso 3-D que a conversão da asa define", horas=5.0),
    Rodada("coldplate", "conversão 3 de 6, dois materiais ao mesmo tempo",
           bloqueio="depende do escritor de caso 3-D que a conversão da asa define", horas=4.0),
    Rodada("marine", "conversão 4 de 6, a geometria mais difícil das seis",
           bloqueio="depende do escritor de caso 3-D que a conversão da asa define", horas=5.0),
    Rodada("aircraft", "conversão 5 de 6; ela empresta a malha e o caso para a família do míssil",
           bloqueio="depende do escritor de caso 3-D que a conversão da asa define", horas=7.0),
    Rodada("carcrash", "conversão 6 de 6, dinâmica explícita — o mais caro e o menos parecido com os outros",
           bloqueio="depende do escritor de caso 3-D que a conversão da asa define", horas=10.0),
    Rodada("missile", "a família do míssil entra depois da aeronave, que empresta malha e verificação",
           bloqueio="depende da família da aeronave (item anterior)", horas=8.0),
)


@dataclass(frozen=True)
class Da:
    """Uma rodada pronta para lançar: o que a fila diz dela e o comando completo."""

    rodada: Rodada
    estado: str
    titulo: str
    comando: tuple[str, ...]


def _item(item_id: str):
    return next((i for i in FILA if i.id == item_id), None)


def executaveis(out: Path = SAIDA_PADRAO, de: str = "") -> list[Da]:
    """As rodadas que têm comando **e** item em aberto na fila, na ordem da cadeia."""
    prontas, ligado = [], not de
    for rodada in CADEIA:
        if de and rodada.item_id == de:
            ligado = True
        item = _item(rodada.item_id)
        if item is None or not rodada.executavel or item.estado == "feito" or not ligado:
            continue
        prontas.append(Da(rodada=rodada, estado=item.estado, titulo=item.titulo,
                          comando=(sys.executable, "-m", "benchmarks.lpm_campaign", *rodada.argv,
                                   "--out", str(out), "--force")))
    return prontas


def bloqueadas() -> list[Rodada]:
    """As rodadas que a fila ainda não pode lançar, com o motivo — é o que evita prometer máquina que não existe."""
    return [r for r in CADEIA if not r.executavel and (_item(r.item_id) or None) and
            _item(r.item_id).estado != "feito"]


def markdown() -> str:
    """A cadeia como tabela, para o documento de retomada citar em vez de reescrever."""
    linhas = ["| item | rodada | custo | estado |", "|---|---|---|---|"]
    for rodada in CADEIA:
        item = _item(rodada.item_id)
        estado = item.estado if item else "?"
        if item and item.estado == "feito":
            estado = "feito"
        elif rodada.executavel:
            estado = f"**lançável** ({estado})"
        else:
            estado = f"bloqueada: {rodada.bloqueio}"
        linhas.append(f"| {item.n if item else '?'} | {item.titulo if item else rodada.item_id} | "
                      f"{rodada.horas:g} h | {estado} |")
    return "\n".join(linhas)


def lancar(out: Path, de: str = "", destacar: Path | None = None) -> int:
    """Roda as rodadas executáveis em sequência; com ``destacar``, solta em sessão própria e volta."""
    prontas = executaveis(out, de=de)
    if not prontas:
        print("nenhuma rodada executável: a fila está feita ou bloqueada (veja --lista)")
        return 1
    if destacar is None:
        return _rodar(prontas, out)
    if os.fork():
        print(f"cadeia destacada ({len(prontas)} rodada(s)); acompanhe com: tail -f {destacar}")
        return 0
    os.setsid()
    if os.fork():
        os._exit(0)
    devnull = os.open(os.devnull, os.O_RDWR)
    for alvo in (0, 1, 2):
        os.dup2(devnull, alvo)
    codigo = _rodar(prontas, out, log=destacar)
    os._exit(codigo)


def _rodar(prontas: list[Da], out: Path, log: Path | None = None) -> int:
    codigo = 0
    for i, da in enumerate(prontas, start=1):
        linha = f"--- {i}/{len(prontas)} {da.rodada.item_id} — {datetime.now():%F %T} ---"
        print(linha, flush=True)
        if log is not None:
            with log.open("a", encoding="utf-8") as arquivo:
                arquivo.write(linha + "\n")
                arquivo.flush()
                os.fsync(arquivo.fileno())
        destino = log.open("a") if log is not None else None
        codigo = subprocess.call(list(da.comando), cwd=Path(__file__).resolve().parents[1], stdout=destino,
                                 stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": "."})
        if destino is not None:
            destino.close()
        if codigo != 0:
            print(f"{da.rodada.item_id}: saiu com {codigo}; a cadeia para aqui", flush=True)
            return codigo
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A cadeia de treinos da campanha: listar e lançar")
    parser.add_argument("--lista", action="store_true", help="mostra a cadeia inteira (padrão quando nada é pedido)")
    parser.add_argument("--out", type=Path, default=SAIDA_PADRAO)
    parser.add_argument("--de", default="", help="começa nesta rodada (id do item) e segue a ordem")
    parser.add_argument("--destacar", type=Path, default=None,
                        help="solta em sessão própria (double fork) e escreve o log neste arquivo")
    args = parser.parse_args(argv)
    if args.lista or (not args.de and not args.destacar):
        prontas = executaveis(args.out)
        print(markdown())
        print()
        print(f"lançáveis agora: {len(prontas)}" + (f" ({', '.join(d.rodada.item_id for d in prontas)})" if prontas else ""))
        return 0
    return lancar(args.out, de=args.de, destacar=args.destacar)


if __name__ == "__main__":
    raise SystemExit(main())
