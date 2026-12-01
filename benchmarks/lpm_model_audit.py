"""A auditoria dos modelos existentes: divisão, semente, normalização, agrupamento e vazamento.

Cada cartão diz o que mediu; este módulo confere se o que ele diz é **coerente com o manifesto** de onde saiu. São
checagens que não precisam do modelo — só do cartão e do manifesto — e por isso rodam em segundos sobre o acervo
inteiro, que é o que permite tê-las como teste de regressão científica em vez de auditoria manual.

As sete checagens, e o defeito que cada uma pega:

``split``
    os desenhos de treino e de teste somam o total do manifesto, e nenhum corpo (``geometry_id``) aparece nos dois
    lados. Pega o split refeito à mão e o agrupamento quebrado.
``reproducible``
    a divisão é **reconstruída** da regra que a família declara (o split publicado, quando existe; senão a fração e a
    semente do cartão) e as contagens batem com as que o cartão registra. Pega o cartão que descreve uma divisão que
    ninguém consegue refazer — inclusive o que conta a validação como treino.
``declared_box``
    todo valor de condicionamento que o manifesto guarda cai dentro da caixa que a família declara. Pega a caixa
    copiada errada: o `pp_shift_wing` declarava Reynold de 21,4 a 31,9 milhões e os dados vão de 26,0 a 35,8, o que
    desalinha tudo o que se calcula da caixa — o escore de fora da faixa, a cobertura e as sondas.
``seeds``
    a semente do dataset e a do treino estão registradas, e as réplicas, quando existem, trazem as sementes. Pega o
    número que não se reproduz porque ninguém sabe com que semente saiu.
``normalization``
    o condicionamento gravado está em [0, 1] (a caixa declarada), salvo os desenhos que o cartão declara fora dela.
    Pega a normalização esquecida.
``grouping``
    todo desenho de um mesmo corpo cai no mesmo lado da divisão. Pega o vazamento silencioso de quatro condições do
    mesmo corpo em lados opostos.
``blind_geometry``
    corpos distintos chegam ao modelo com a **mesma** entrada de geometria: a nuvem de pontos é idêntica em todos os
    desenhos e a família não declara descritor de corpo. É o defeito que fez o carro parar em 0,20 — o modelo
    recebia o mesmo corpo 44 vezes e era perguntado sobre campos diferentes.
``leakage``
    o teste travado não participa da validação, e os corpos de refinamento não pontuam. Pega decisão lida no teste.
``record``
    o cartão traz tolerância, baseline de campo constante, e o veredito diz sobre qual número responde
    (``tolerance_basis``). Pega o cartão que publica um erro sem a régua ao lado.

    python -m benchmarks.lpm_model_audit --out ~/lpm-campaign --json ~/lpm-campaign/report/modelos.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["AUDIT_SCHEMA", "audit", "checks", "main"]

AUDIT_SCHEMA = "pinneapple.lpm.model_audit/1"

#: 1 % do vão declarado: o que passa disso é caixa errada, não casa decimal — o `pp_reservoir_opm` erra 0,25 % porque
#: as colunas do CSV de origem vêm arredondadas, e o `pp_shift_wing` errava 44 % na caixa do Reynolds
BOX_TOLERANCE = 1e-2

CHECKS = ("split", "reproducible", "declared_box", "seeds", "normalization", "grouping", "blind_geometry",
          "leakage", "record")


def _rebuild(manifest: dict[str, Any], split: dict[str, Any]) -> tuple[list[int], list[int]] | None:
    """Refaz a divisão pela regra que a família e o cartão declaram — nunca lendo os marcadores do manifesto.

    Ler os marcadores do manifesto daria "bate" por construção, que é o oposto de auditar. O caminho é o mesmo que o
    ajuste percorre: o split publicado pela família quando o dataset traz marcas, senão a fração e a semente do cartão.
    """
    from pinneapple_neural.lpm_pipeline import _family_by_name
    from pinneapple_neural.lpm_stages.fit import _split_by_geometry

    records = manifest.get("designs") or []
    if not records:
        return None
    try:
        publicada = _family_by_name((manifest.get("family") or {}).get("name", "")).published_split(records)
    except Exception:                                          # noqa: BLE001 - sem família instalada, cai na regra
        publicada = None
    if publicada is not None:
        return publicada
    seed = split.get("seed")
    if seed is None:
        return None
    try:
        return _split_by_geometry(manifest, float(split.get("holdout_fraction") or 0.25), int(seed))
    except Exception:                                          # noqa: BLE001 - um corpo só não tem o que dividir
        return None


def checks(card: dict[str, Any], manifest: dict[str, Any],
           designs: list[Any] | None = None) -> dict[str, dict[str, Any]]:
    """As nove checagens, cada uma com veredicto e o motivo — nunca um booleano sem frase."""
    records = manifest.get("designs") or []
    split = card.get("split") or {}
    dataset = card.get("dataset") or {}
    resultado: dict[str, dict[str, Any]] = {}

    refeita = _rebuild(manifest, split)
    treino_g: set[int] = set()
    teste_g: set[int] = set()
    if refeita is None:
        treino_i, teste_i = set(), set()
        resultado["split"] = {"ok": None, "detail": "não foi possível reconstruir a divisão"}
    else:
        treino_i, teste_i = set(refeita[0]), set(refeita[1])
        treino_g = {int(records[i].get("geometry_id", i)) for i in treino_i}
        teste_g = {int(records[i].get("geometry_id", i)) for i in teste_i}
        resultado["split"] = {
            "ok": bool(treino_i) and bool(teste_i) and not (treino_g & teste_g),
            "detail": f"{len(treino_i)} treino / {len(teste_i)} teste de {len(records)}; corpos em comum: "
                      f"{sorted(treino_g & teste_g)}",
        }

    # a divisão refeita tem de fechar com as contagens que o cartão registra
    declarado = {"train": split.get("n_train_designs"), "test": split.get("n_holdout_designs")}
    contado = {"train": len(treino_i), "test": len(teste_i)}
    bate = all(declarado[k] is None or int(declarado[k]) == contado[k] for k in ("train", "test"))
    resultado["reproducible"] = {
        "ok": bate and bool(split.get("policy")),
        "detail": f"cartão {declarado}, refeito {contado}, semente {split.get('seed')}, política "
                  f"{str(split.get('policy'))[:40]!r}",
    }

    resultado["declared_box"] = _declared_box(manifest)

    sementes = {"dataset": dataset.get("seed"), "train": (card.get("training") or {}).get("seed")}
    replicas = card.get("repetitions") or {}
    faltando = [k for k, v in sementes.items() if v is None]
    if replicas and not replicas.get("seeds"):
        faltando.append("replicates")
    resultado["seeds"] = {"ok": not faltando, "detail": f"{sementes}; réplicas {replicas.get('seeds')}; "
                                                      f"faltando {faltando}"}

    limites = _conditioning_bounds(manifest)
    fora = _outside_normalized(records, designs, limites)
    declarados_fora = sum(1 for linha in (card.get("held_out", {}).get("per_design") or []) if linha.get("ood"))
    resultado["normalization"] = {
        "ok": None if fora is None else not fora,
        "detail": "condicionamento ausente do manifesto e do dataset" if fora is None else
                  f"{len(fora)} desenho(s) fora de [0,1] no condicionamento; o cartão declara {declarados_fora} "
                  f"sinalizado(s) pelo alarme",
    }

    por_corpo: dict[int, set[str]] = {}
    for i, r in enumerate(records):
        lado = "train" if i in treino_i else ("test" if i in teste_i else "")
        por_corpo.setdefault(int(r.get("geometry_id", i)), set()).add(lado)
    divididos = {g: sorted(lados) for g, lados in por_corpo.items() if len(lados) > 1}
    resultado["grouping"] = {"ok": None if not records else not divididos,
                             "detail": "manifesto sem desenhos" if not records else
                                       f"{len(por_corpo)} corpo(s); em dois lados: {divididos}"}

    resultado["blind_geometry"] = _blind_geometry(card, manifest, designs)

    locked = int(split.get("n_locked_designs") or 0)
    refinados = set(dataset.get("refined_geometries") or [])
    refinados_no_teste = sorted(refinados & teste_g)
    resultado["leakage"] = {
        "ok": not refinados_no_teste and (locked == 0 or locked < int(split.get("n_holdout_designs") or 0)),
        "detail": f"travados {locked} de {split.get('n_holdout_designs')} de validação; corpos de refinamento no "
                  f"teste: {refinados_no_teste}",
    }

    held = card.get("held_out") or {}
    resultado["record"] = {
        "ok": held.get("tolerance") is not None and held.get("constant_field_baseline_relative_l2") is not None
              and held.get("within_tolerance") is not None,
        "detail": f"tolerância {held.get('tolerance')}, baseline {held.get('constant_field_baseline_relative_l2')}, "
                  f"base do veredicto {held.get('tolerance_basis', 'não declarada')}",
    }
    return resultado


def _conditioning_bounds(manifest: dict[str, Any]) -> int:
    familia = manifest.get("family") or {}
    return len(familia.get("operating_params") or {}) + len(familia.get("geometry_features") or {})


def _declared_box(manifest: dict[str, Any]) -> dict[str, Any]:
    """Todo valor que o manifesto guarda cai dentro da caixa que a família declara?

    A caixa declarada é a régua de três coisas ao mesmo tempo: a normalização do condicionamento, o escore de fora da
    faixa e a cobertura. Uma caixa mais estreita que os dados não é um detalhe de arredondamento — ela faz o modelo
    normalizar para 1,38, o alarme acusar corpos que o treino viu e o relatório publicar uma cobertura que não é a do
    acervo.
    """
    familia = manifest.get("family") or {}
    caixa = {**{k: v for k, v in (familia.get("operating_params") or {}).items()},
             **{k: v for k, v in (familia.get("geometry_features") or {}).items()}}
    registros = manifest.get("designs") or []
    if not caixa or not registros:
        return {"ok": None, "detail": "sem caixa declarada ou sem desenhos"}
    fora: dict[str, list[float]] = {}
    for nome, (lo, hi) in caixa.items():
        valores = [d.get("operating", {}).get(nome, d.get("geometry", {}).get(nome)) for d in registros]
        valores = [float(v) for v in valores if isinstance(v, (int, float))]
        if not valores:
            continue
        vao = abs(float(hi) - float(lo)) or 1.0
        baixo, alto = min(valores), max(valores)
        if (float(lo) - baixo) / vao > BOX_TOLERANCE or (alto - float(hi)) / vao > BOX_TOLERANCE:
            fora[nome] = [baixo, alto]
    return {"ok": not fora,
            "detail": f"{len(caixa)} parâmetro(s) na caixa; fora dela: " + (
                "; ".join(f"{k} declarado {list(caixa[k])} mas dados [{v[0]:.4g}, {v[1]:.4g}]"
                          for k, v in fora.items()) or "nenhum")}


def _outside_normalized(records: list[dict[str, Any]], designs: list[Any] | None,
                        n_params: int) -> list[int] | None:
    """Índices cujo condicionamento sai de [0, 1] — a normalização pela caixa declarada é min-max, e nada a passa.

    O manifesto de uma família analítica não guarda o condicionamento; o dataset, sim, já normalizado. Lê-se o
    dataset quando ele está em disco e cai-se para o manifesto quando não está — e ``None`` quando não há de onde ler,
    que é diferente de zero.
    """
    if designs:
        fora = []
        for i, design in enumerate(designs):
            valores = getattr(design, "params", None)
            if valores is None or not len(valores):
                continue
            if any(float(v) < -BOX_TOLERANCE or float(v) > 1.0 + BOX_TOLERANCE
                   for v in valores[:n_params or len(valores)]):
                fora.append(i)
        return fora
    vistos = [i for i, record in enumerate(records) if record.get("conditioning")]
    if not vistos:
        return None
    fora = []
    for i in vistos:
        valores = list(records[i]["conditioning"])[:n_params or len(records[i]["conditioning"])]
        if any(float(v) < -BOX_TOLERANCE or float(v) > 1.0 + BOX_TOLERANCE for v in valores):
            fora.append(i)
    return fora


def _blind_geometry(card: dict[str, Any], manifest: dict[str, Any],
                    designs: list[Any] | None) -> dict[str, Any]:
    """A geometria chega ao modelo? Ou todo corpo tem a mesma entrada e só o nome muda?

    Duas rotas levam a forma até a rede: a nuvem de pontos, que é a entrada, e os descritores de corpo, que entram no
    condicionamento. Se a nuvem é **a mesma** em todos os desenhos e a família não declara descritor, o modelo não
    tem como distinguir um corpo do outro — e o erro do held-out passa a medir a generalização em velocidade, não em
    forma. É exatamente o que aconteceu com o `pp_car` até 30/11.
    """
    familia = manifest.get("family") or {}
    descritores = list((familia.get("geometry_features") or {}).keys())
    records = manifest.get("designs") or []
    corpos = {int(r.get("geometry_id", i)) for i, r in enumerate(records)}
    if len(corpos) <= 1:
        return {"ok": True, "detail": "um único corpo — nada a distinguir"}
    if descritores:
        return {"ok": True, "detail": f"{len(corpos)} corpos, com descritores {descritores}"}
    if not designs:
        return {"ok": None, "detail": f"{len(corpos)} corpos sem descritor e sem dataset para comparar as nuvens"}
    assinaturas = {}
    for i, design in enumerate(designs):
        pontos = getattr(design, "points", None)
        if pontos is None:
            continue
        assinaturas[i] = float(pontos.detach().cpu().double().abs().sum())
    if len(assinaturas) < 2:
        return {"ok": None, "detail": "não foi possível ler a nuvem de pontos do dataset"}
    iguais = max(assinaturas.values()) - min(assinaturas.values()) < 1e-9
    detalhe = (f"{len(corpos)} corpos, nenhum descritor e a nuvem de pontos é idêntica em todos os "
               f"{len(assinaturas)} desenhos" if iguais else
               f"{len(corpos)} corpos sem descritor, mas a nuvem de pontos difere entre desenhos")
    return {"ok": not iguais, "detail": detalhe}


def audit(run_dir: str | Path) -> dict[str, Any]:
    """Um cartão contra o seu manifesto e o seu dataset: as oito checagens e o veredicto agregado."""
    root = Path(run_dir)
    card_path = root / "model" / "card.json"
    dataset_dir = root / "dataset" if (root / "dataset").is_dir() else root
    manifest_path = dataset_dir / "manifest.json"
    if not card_path.is_file():
        return {"run": str(root), "ok": False, "error": "sem model/card.json"}
    if not manifest_path.is_file():
        return {"run": str(root), "ok": False, "error": "sem manifest.json ao lado do cartão"}
    card = json.loads(card_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    designs = None
    try:
        from pinneapple_neural.lpm_stages.dataset import load_dataset

        designs, _ = load_dataset(dataset_dir)
    except Exception:                                              # noqa: BLE001 - a auditoria segue pelo manifesto
        designs = None
    resultado = checks(card, manifest, designs)
    return {"run": str(root), "family": (card.get("family") or {}).get("name"),
            "held_out": (card.get("held_out") or {}).get("relative_l2"),
            "ok": all(entry["ok"] is not False for entry in resultado.values()), "checks": resultado}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="audita os cartões de uma campanha contra os seus manifestos")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    rows: dict[str, Any] = {}
    for root in sorted(p for p in args.out.iterdir() if (p / "model" / "card.json").is_file()):
        rows[root.name] = audit(root)

    print(f"{'família':22s}{'held-out':>9s}  " + " ".join(f"{nome[:10]:>10s}" for nome in CHECKS))
    for nome, linha in rows.items():
        if "error" in linha:
            print(f"{nome:22s}  {linha['error']}")
            continue
        marcas = " ".join(f"{_marca(linha['checks'][c]['ok']):>10s}" for c in CHECKS)
        valor = linha.get("held_out")
        print(f"{nome:22s}{(f'{valor:.4f}' if isinstance(valor, (int, float)) else '—'):>9s}  {marcas}")

    destino = args.json or (args.out / "report" / "modelos.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({"schema": AUDIT_SCHEMA, "out": str(args.out), "families": rows},
                                  indent=1, ensure_ascii=False), encoding="utf-8")
    ruins = [nome for nome, linha in rows.items() if not linha.get("ok")]
    print(f"\n{len(rows) - len(ruins)}/{len(rows)} passam; falham: {ruins or 'nenhuma'}\n{destino}")
    return 0 if not ruins else 1


def _marca(valor: Any) -> str:
    return "n/d" if valor is None else ("ok" if valor else "FALHA")


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
