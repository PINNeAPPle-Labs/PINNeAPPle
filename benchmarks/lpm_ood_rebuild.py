"""Recalibra o detector de fora-da-faixa de um modelo **já treinado**, sem treinar de novo.

O problema que este módulo conserta
-----------------------------------
O alarme de fora da faixa não dispara em parte dos casos, e a razão medida é uma só: o detector guarda a assinatura
dos desenhos de treino (o código de geometria e, agora, os parâmetros) e recusa-se a opinar quando sobra menos de
duas assinaturas distintas. Em famílias que varrem o **parâmetro** sobre uma nuvem de pontos fixa — o carro varre o
ângulo da traseira e a altura do solo nos mesmos pontos amostrados — todo desenho tem o mesmo código de geometria, a
referência colapsa para uma linha e o alarme nunca mais toca. O modelo então responde com confiança a um caso que não
conhece, que é a pior falha possível num surrogate.

O que ele faz
-------------
Abre o modelo salvo, reconstrói a assinatura a partir do **dataset que já está em disco** (desenhos de treino, pelo
``split`` que o manifesto registra), reescreve o bloco ``ood`` do cartão com o número medido e guarda as assinaturas
de volta no ``model.pt`` — para que a próxima carga já traga a referência. Não toca nos pesos: o erro de held-out não
muda, e o cartão diz que a recalibragem foi feita e quando.

O que ele **não** faz
---------------------
Não conserta um detector que está medindo a coisa errada; e não promete que o alarme vai disparar. Se as sondas
continuarem passando depois da recalibragem, o cartão mostra isso — e o problema passa a ser o detector, não o dado.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["rebuild", "_divisoes", "main"]


def _divisoes(designs: list[Any], registros: list[dict[str, Any]]) -> tuple[list[Any], list[Any], list[Any], bool]:
    """Separa treino, validação e teste — calibração e medida em conjuntos distintos sempre que o manifesto deixa.

    Três divisões existem por um motivo: o limiar do alarme é ajustado na validação e o número que vai para o cartão
    é medido no teste. Somar as duas ("tudo o que não é treino") calibra e mede no mesmo conjunto e infla o resultado
    sem que nada pareça errado. Quando o manifesto não tem validação separada — como o carro, que só tem treino e
    teste — a calibração cai no próprio conjunto medido, que é a regra do estágio de treino, e o último valor diz
    isso em vez de deixar o número passar por limpo.
    """
    def do(split: str) -> list[Any]:
        return [d for d, r in zip(designs, registros, strict=True) if r.get("split") == split]

    treino, validacao, teste = do("train"), do("validation"), do("test")
    if not validacao:
        validacao = [d for d, r in zip(designs, registros, strict=True)
                     if r.get("split") not in ("train", "test")]
    compartilhado = not validacao
    if compartilhado:                       # sem validação: calibra no teste, e o relatório declara
        validacao = list(teste)
    if not teste:
        teste, compartilhado = list(validacao), True
    return treino, validacao, teste, compartilhado


def _familia(nome: str) -> Any:
    """A família do catálogo, do mesmo jeito que as rotas a procuram."""
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_pipeline import families

    conhecidas = {**families(), **families_3d()}
    if nome not in conhecidas:
        raise KeyError(f"família {nome!r} não está no catálogo instalado")
    return conhecidas[nome]


def rebuild(run_dir: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Recalibra o OOD de uma rodada e devolve o que mudou — sem salvar nada quando ``dry_run``."""
    import torch

    from pinneapple_neural.lpm_stages.dataset import load_dataset
    from pinneapple_neural.lpm_stages.fit import _ood_report, load_model

    raiz = Path(run_dir)
    cartao_path = raiz / "model" / "card.json"
    cartao = json.loads(cartao_path.read_text(encoding="utf-8"))
    designs, manifesto = load_dataset(raiz / "dataset")
    treino, validacao, teste, compartilhado = _divisoes(designs, manifesto["designs"])
    if not treino:
        raise ValueError(f"{raiz}: o manifesto não marca nenhum desenho como treino")
    if not validacao or not teste:
        raise ValueError(f"{raiz}: o manifesto não tem desenho fora do treino para calibrar nem medir")

    modelo = load_model(raiz)
    antes = {"codigos": int(modelo.train_codes.shape[0]), "dimensao": int(modelo.train_codes.shape[1])}
    modelo.remember_training_set(treino)
    depois = {"codigos": int(modelo.train_codes.shape[0]), "dimensao": int(modelo.train_codes.shape[1])}

    # o limiar é calibrado na validação, como no treino: é o que impede o alarme de gritar com o corpo normal
    limiar = modelo.calibrate_ood(validacao)
    familia = _familia(str(cartao["family"]["name"]))
    relatorio = _ood_report(modelo, familia, teste)
    relatorio["threshold"] = limiar
    # quantos dos desenhos avaliados estão, de fato, fora da caixa em que o modelo foi treinado: é isso que separa
    # "o alarme está gritando" de "o conjunto de teste inteiro é extrapolação", e as duas leituras pedem decisões
    # diferentes de quem lê o número
    fora_da_caixa = sum(1 for d in teste if modelo.ood(d)["reasons"]
                        and any("outside the trained range" in r for r in modelo.ood(d)["reasons"]))
    relatorio["rebuilt"] = {
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "why": "a referência do OOD é a assinatura (geometria + parâmetros) dos desenhos de treino; sem os parâmetros, "
               "uma família que varre o parâmetro sobre uma nuvem de pontos fixa colapsa a referência e o alarme "
               "nunca dispara",
        "training_designs": len(treino), "threshold_on": len(validacao), "evaluated_on": len(teste),
        "calibration_is_the_measure": compartilhado,
        "evaluated_beyond_trained_range": fora_da_caixa,
        "evaluated_is_extrapolation": bool(teste) and fora_da_caixa == len(teste),
        "signatures_before": antes, "signatures_after": depois,
        "reference": "a distância mediana entre dois desenhos de treino distintos: o vizinho mais próximo colapsa "
                     "quando o acervo repete o mesmo projeto com pequenas variações (o reservatório varia o passo de "
                     "tempo) e transforma o passo do tempo na régua do alarme",
        "weights": "intocados: o erro de held-out do cartão continua sendo o da rodada",
    }
    cartao["ood"] = relatorio
    # o bloco de confiança não pode dizer uma coisa e o do alarme outra
    medido = cartao.get("trust", {}).get("measured_here")
    if isinstance(medido, list):
        cartao["trust"]["measured_here"] = [
            (f"OOD: {relatorio['probes_flagged']}/{relatorio['probes_total']} probes outside the family flagged, "
             f"{relatorio['held_out_flagged']}/{len(relatorio['held_out'])} held-out designs flagged"
             + (f" (all {len(relatorio['held_out'])} are outside the trained range: this split is extrapolation)"
                if relatorio["rebuilt"]["evaluated_is_extrapolation"] else ""))
            if lin.startswith("OOD:") else lin for lin in medido]

    if not dry_run:
        # o modelo carrega a referência na próxima vez que for aberto
        estado = torch.load(raiz / "model" / "model.pt", map_location="cpu", weights_only=False)
        shutil.copy2(raiz / "model" / "model.pt", raiz / "model" / "model.pt.antes-do-ood")
        estado["state_dict"]["train_codes"] = modelo.train_codes.detach().cpu()
        estado["state_dict"]["param_lo"] = modelo.param_lo.detach().cpu()
        estado["state_dict"]["param_hi"] = modelo.param_hi.detach().cpu()
        estado["state_dict"]["ood_factor"] = modelo.ood_factor.detach().cpu()
        estado["state_dict"]["ood_params_normalized"] = modelo.ood_params_normalized.detach().cpu()
        estado["state_dict"]["ood_shape_dim"] = modelo.ood_shape_dim.detach().cpu()
        estado["state_dict"]["ood_profile_mean"] = modelo.ood_profile_mean.detach().cpu()
        estado["state_dict"]["ood_profile_std"] = modelo.ood_profile_std.detach().cpu()
        tmp = raiz / "model" / "model.pt.novo"
        torch.save(estado, tmp)
        tmp.replace(raiz / "model" / "model.pt")
        cartao_path.write_text(json.dumps(cartao, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"run": str(raiz), "family": cartao["family"]["name"], "ood": relatorio, "dry_run": dry_run}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="recalibra o detector de fora-da-faixa de um modelo já treinado")
    ap.add_argument("run", nargs="+", help="diretório da rodada (o que tem dataset/ e model/)")
    ap.add_argument("--dry-run", action="store_true", help="mede e não grava nada")
    args = ap.parse_args(argv)
    for caminho in args.run:
        r = rebuild(caminho, dry_run=args.dry_run)
        o = r["ood"]
        print(f"{r['family']:<20} assinaturas {o['rebuilt']['signatures_before']['codigos']} → "
              f"{o['rebuilt']['signatures_after']['codigos']}; "
              f"limiar {o['threshold']:.2f}, sondas acusadas {o['probes_flagged']}/{o['probes_total']}; "
              f"held-out acusado {o['held_out_flagged']}/{len(o['held_out'])}")
        for p in o["probes"]:
            print(f"    {'ACUSA' if p['ood'] else 'passa'}  {p['name'][:60]:<60} {p['ood_score']:.2f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
