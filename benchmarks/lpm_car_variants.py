"""Variantes de um espaço de projeto: a mesma divisão, o mesmo dado, e o que muda é a decisão.

O carro é o caso onde o erro fora da amostra (0,20) ficou preso longe do padrão (0,15) enquanto mais época, mais
largura e mais semente não moviam nada — o que diz que o gargalo não estava no orçamento de treino. Este módulo
existe para testar as decisões que sobram, uma por vez, sobre o **mesmo dataset**: a arquitetura, a perda, o
condicionamento (que é onde a representação geométrica entra) e a profundidade.

    python -m benchmarks.lpm_car_variants --dataset ~/lpm-car-repr/pp_car/dataset --out ~/lpm-car-variants

Cada variante treina com a semente e a receita declaradas, e o resultado é lido do cartão que a etapa de treino
escreve — não de uma conta paralela: o número que sai daqui é o mesmo que o pipeline publicaria. Uma variante que
falha não derruba as outras, e o JSON final diz o erro.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

__all__ = ["VARIANTS", "run"]

#: nome -> o que muda em relação à receita do catálogo. `baseline` é o que a campanha já rodou, e serve de régua.
VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "mlp": {"backbone": "mlp"},
    "largura64": {"width": 64},
    "largura192": {"width": 192},
    "tres_camadas": {"attn_layers": 3},
    "perda_relativa": {"loss": "relative"},
    "mlp_perda_relativa": {"backbone": "mlp", "loss": "relative"},
    "sem_geometria": {"drop_features": True},
}


def _without_features(dataset_dir: Path, dest: Path) -> Path:
    """Uma cópia do dataset em que os descritores de corpo não carregam informação.

    É o experimento da representação geométrica ao contrário: mede quanto do ganho veio dos descritores. As colunas
    dos descritores **continuam existindo** e viram uma constante (a média da coluna): assim o modelo tem a mesma
    arquitetura e o mesmo número de entradas, e a única coisa que muda é a informação. Apagar as colunas mudaria
    também a capacidade, e aí o controle mediria duas coisas.
    """
    import numpy as np

    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    keep = len(manifest["family"].get("operating_params") or {})
    params: dict[str, np.ndarray] = {}
    for record in manifest["designs"]:
        with np.load(dataset_dir / record["file"]) as data:
            params[record["file"]] = np.array(data["params"])
    colunas = np.stack(list(params.values()))
    media = colunas[:, keep:].mean(0) if colunas.shape[1] > keep else np.zeros(0)
    for record in manifest["designs"]:
        with np.load(dataset_dir / record["file"]) as data:
            arrays = {k: data[k] for k in data.files}
        if media.size:
            arrays["params"] = np.concatenate([params[record["file"]][:keep], media]).astype(np.float32)
        destino = dest / record["file"]
        destino.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destino, **arrays)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest


def run(dataset_dir: Path, out: Path, variants: dict[str, dict[str, Any]] | None = None,
        epochs: int = 400, seed: int = 0, device: str | None = None) -> dict[str, Any]:
    from pinneapple_neural.lpm_stages.fit import train

    variants = variants or VARIANTS
    rows: dict[str, Any] = {}
    for name, options in variants.items():
        options = dict(options)
        fonte = dataset_dir
        if options.pop("drop_features", False):
            fonte = _without_features(dataset_dir, out / "_sem_geometria" / "dataset")
        started = time.monotonic()
        try:
            summary = train(fonte, out / name, epochs=epochs, seed=seed, device=device, **options)
            card = json.loads((out / name / "model" / "card.json").read_text(encoding="utf-8"))
            held = card.get("held_out") or {}
            rows[name] = {
                "held_out": held.get("relative_l2"),
                "inside_envelope": held.get("relative_l2_within_basis"),
                "p90": held.get("relative_l2_p90"),
                "baseline": held.get("constant_field_baseline_relative_l2"),
                "within_tolerance": held.get("within_tolerance"),
                "loss": (card.get("training") or {}).get("loss"),
                "loss_first": (card.get("training") or {}).get("loss_first"),
                "loss_last": (card.get("training") or {}).get("loss_last"),
                "config": (card.get("model") or {}).get("config"),
                "seconds": round(time.monotonic() - started, 1),
                "options": options,
                "card": str(out / name / "model" / "card.json"),
                "summary_held_out": summary.get("held_out"),
            }
        except Exception as exc:                                        # noqa: BLE001 - uma variante não derruba a tabela
            rows[name] = {"error": f"{exc.__class__.__name__}: {exc}", "options": options,
                          "seconds": round(time.monotonic() - started, 1)}
        print(f"{name:<22} {_fmt(rows[name])}", flush=True)
    return {"schema": "pinneapple.lpm.variants/1", "dataset": str(dataset_dir), "epochs": epochs, "seed": seed,
            "rows": rows}


def _fmt(row: dict[str, Any]) -> str:
    if "error" in row:
        return f"FALHOU — {row['error']}"
    inside = row.get("inside_envelope")
    return (f"held-out {row['held_out']:.4f} · envelope {inside:.4f}" if inside is not None
            else f"held-out {row['held_out']:.4f}") + f" · {row['seconds']:.0f}s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="variantes de treino sobre o mesmo dataset")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="*", help="nomes de variante (padrão: todas)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    chosen = {k: v for k, v in VARIANTS.items() if not args.only or k in args.only}
    result = run(args.dataset, args.out, chosen, epochs=args.epochs, seed=args.seed, device=args.device)
    destino = args.json or (args.out / "variants.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{destino}")
    return 0


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
