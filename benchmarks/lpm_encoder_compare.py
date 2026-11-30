"""Qual representação de geometria serve: as quatro, no mesmo dado, no mesmo orçamento e na mesma divisão.

O modelo condiciona o campo no corpo, e o corpo chega por uma nuvem de pontos. A escolha de como ler essa nuvem é uma
decisão de representação, e a campanha a tomou por herança: ``deepsets`` desde a primeira versão. Este módulo mede as
candidatas de :mod:`pinneapple_neural.lpm_encoders` — ``deepsets``, ``profile``, ``spectral`` e ``graph`` — e publica o
que cada uma custa e o que entrega.

O que se compara, e por quê:

``held_out``
    o erro relativo L2 nos corpos que o treino não viu — a mesma régua do cartão de produção.
``extra``
    a distância ao baseline de campo constante, em unidades do erro do modelo. Um erro de 0,13 é bom ou ruim conforme
    o baseline esteja em 0,14 ou em 0,90, e sem esse número a comparação entre representações é entre números soltos.
``inferência``
    milissegundos por corpo. ``graph`` custa O(n²) no grafo e ``deepsets`` é a mais barata; uma representação que
    melhora o erro em 5 % e custa 10× a consulta é uma decisão, não um ganho.
``parâmetros``
    o tamanho do codificador. Um erro melhor com quatro vezes mais parâmetros é capacidade, não representação.

O orçamento é **curto de propósito** (``--epochs``, 150 por padrão): a pergunta aqui é a *direção* de cada decisão, e
uma tela que roda em minutos é uma tela que se repete quando a receita mudar. O número que vale para 2027 é o do
cartão de produção, com o orçamento dele.

    python -m benchmarks.lpm_encoder_compare --out ~/lpm-encoders --families pp_car --epochs 150
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

__all__ = ["COMPARE_SCHEMA", "compare", "main"]

COMPARE_SCHEMA = "pinneapple.lpm.encoder_compare/1"


def _inference_ms(model: Any, design: Any, repeats: int = 5) -> float | None:
    """Milissegundos por corpo, com o modelo em ``eval`` e sem gradiente."""
    import torch

    try:
        with torch.no_grad():
            model.predict(design)                                  # uma passada de aquecimento
            start = time.monotonic()
            for _ in range(repeats):
                model.predict(design)
            return (time.monotonic() - start) / repeats * 1000.0
    except Exception:                                              # noqa: BLE001 - um caso que não prevê não derruba a tela
        return None


def compare(family: str, encoders: tuple[str, ...], out: Path, *, epochs: int = 150, seed: int = 0,
            device: str | None = None, rebuild: bool = False) -> dict[str, Any]:
    """Uma família, todas as representações; devolve o que cada uma mediu."""
    from pinneapple_neural.lpm_pipeline import _family_by_name, generate_dataset, train
    from pinneapple_neural.lpm_stages.dataset import load_dataset

    out = Path(out)
    dataset = out / family / "dataset"
    if rebuild or not (dataset / "manifest.json").is_file():
        generate_dataset(_family_by_name(family), dataset, seed=seed)
    designs, manifest = load_dataset(dataset)
    hold = [designs[i] for i, r in enumerate(manifest["designs"]) if r.get("split") == "test"]
    linhas: dict[str, Any] = {}
    for encoder in encoders:
        destino = out / family / f"encoder-{encoder}"
        try:
            summary = train(dataset, destino, epochs=epochs, seed=seed, encoder=encoder, device=device,
                            progress_every_s=30.0)
        except Exception as exc:                                   # noqa: BLE001 - uma representação não derruba a tela
            # o erro vai para o log na hora, e não só para o JSON do fim: uma tela que falha em silêncio fica com
            # diretórios de modelo sem cartão e ninguém sabe por quê, que foi o que aconteceu na primeira rodada
            linhas[encoder] = {"error": f"{type(exc).__name__}: {exc}"}
            _log(f"{family}/{encoder}: FALHOU — {type(exc).__name__}: {exc}")
            continue
        from pinneapple_neural.lpm_stages.fit import load_model

        modelo = load_model(destino, device="cpu")
        cartao = json.loads((destino / "model" / "card.json").read_text(encoding="utf-8"))
        codificador = sum(p.numel() for p in modelo.geo.parameters())
        ms = _inference_ms(modelo, hold[0]) if hold else None
        erro = summary.get("held_out_relative_l2")
        baseline = summary.get("constant_field_baseline_relative_l2")
        linhas[encoder] = {
            "held_out_relative_l2": erro,
            "constant_field_baseline_relative_l2": baseline,
            "extra_over_constant_field": (None if erro is None or not baseline else 1.0 - float(erro) / float(baseline)),
            "encoder_parameters": codificador,
            "total_parameters": sum(p.numel() for p in modelo.parameters()),
            "inference_ms_per_design": ms,
            "seconds": summary.get("seconds"),
            "device": str(summary.get("device")),
            "epochs": epochs,
            "within_tolerance": summary.get("within_tolerance"),
            "tolerance": (cartao.get("held_out") or {}).get("tolerance"),
            "tolerance_basis": (cartao.get("held_out") or {}).get("tolerance_basis"),
        }
        _log(f"{family}/{encoder}: held-out {erro if erro is None else round(float(erro), 4)} "
             f"({ms if ms is None else round(ms, 1)} ms por corpo)")
    return {"family": family, "epochs": epochs, "seed": seed, "encoders": linhas}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main(argv: list[str] | None = None) -> int:
    from pinneapple_neural.lpm_encoders import ENCODERS

    parser = argparse.ArgumentParser(description="compara as representações de geometria na mesma divisão")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rebuild", action="store_true", help="regera o dataset mesmo que já exista")
    parser.add_argument("--json", type=Path, default=None)
    a = parser.parse_args(argv)

    resultado: dict[str, Any] = {"schema": COMPARE_SCHEMA, "out": str(a.out), "families": {}}
    for family in a.families:
        resultado["families"][family] = compare(family, tuple(a.encoders), a.out, epochs=a.epochs, seed=a.seed,
                                                device=a.device, rebuild=a.rebuild)

    print(f"\n{'família':16s}{'representação':14s}{'held-out':>9s}{'vs const.':>10s}{'ms/corpo':>10s}"
          f"{'params':>8s}{'codif.':>8s}")
    for family, bloco in resultado["families"].items():
        for encoder, linha in bloco["encoders"].items():
            if "error" in linha:
                print(f"{family:16s}{encoder:14s}  {linha['error'][:60]}")
                continue
            erro = linha["held_out_relative_l2"]
            print(f"{family:16s}{encoder:14s}{_fmt(erro):>9s}{_fmt(linha['extra_over_constant_field']):>10s}"
                  f"{_fmt(linha['inference_ms_per_design']):>10s}{linha['total_parameters']:>8d}"
                  f"{linha['encoder_parameters']:>8d}")

    destino = a.json or (a.out / "report" / "representacoes.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{destino}")
    return 0


def _fmt(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
