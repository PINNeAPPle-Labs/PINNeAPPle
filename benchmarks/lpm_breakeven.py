"""Ponto de equilíbrio: com quantas simulações o modelo passa a pagar o que custou.

Um surrogate não é grátis. Ele custa o dataset que precisou ser resolvido, o treino, e o tempo de inferência de cada
consulta; e ele devolve, por consulta, o tempo que o solver levaria. A conta que decide se a coisa se paga é

    N* = (T_dataset + T_treino) / (T_solver − T_inferência)

— quantas consultas um engenheiro tem de fazer para o custo acumulado do modelo igualar o custo de resolver cada uma.
Acima de N* o modelo ganha; abaixo, um laço de varredura com o solver direto ganha, e um time que adota o surrogate
para dez consultas pagou caro por uma resposta que não precisava de rede neural.

O que este módulo mede é o tempo de solver **da própria referência da família** (:meth:`FieldFamily.field`), e o de
inferência do modelo treinado, ambos em mediana de poucas chamadas — a primeira chamada de um solver Python paga
imports e alocação, e entrar com ela na mediana mediria o import, não a conta. O tempo de treino vem do cartão, e o do
dataset do `campaign.json` quando ele registrou; sem esse registro, o custo do dataset é estimado como
``n_designs × T_solver``, e a estimativa vai escrita ao lado do número.

    python -m benchmarks.lpm_breakeven --out ~/lpm-campaign --json ~/lpm-campaign/report/breakeven.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

__all__ = ["breakeven", "inference_seconds", "measure", "solve_seconds"]


def _median_seconds(call: Any, repeat: int = 3) -> float | None:
    """O tempo mediano de ``call()``: a primeira chamada é um aquecimento, não uma medida."""
    times: list[float] = []
    for k in range(repeat + 1):
        started = time.perf_counter()
        call()
        elapsed = time.perf_counter() - started
        if k:                                                   # a primeira só paga imports e alocação
            times.append(elapsed)
    return statistics.median(times) if times else None


def solve_seconds(family: Any, specs: Any, *, repeat: int = 3) -> float | None:
    """Quanto a referência da família leva para escrever um campo, em segundos.

    Cada medida é um corpo **diferente**: repetir o mesmo projeto mediria o cache da família, não o solver, e um
    solver com cache sempre pareceria instantâneo — que é o erro que faria toda família parecer não pagar o próprio
    custo. A primeira chamada aquece imports e alocação e não entra na mediana.
    """
    specs = list(specs) if isinstance(specs, (list, tuple)) else [specs]
    if not specs:
        return None
    # uma família cuja referência é um solver guarda o campo em disco. Na segunda rodada o mesmo corpo vem do cache e
    # o solver parece instantâneo — foi o que aconteceu com o `pp_channelbump`: 5,4 s na primeira medida e "nunca paga"
    # na seguinte, com o mesmo caso. Medir com um cache vazio é a única forma de medir o solver
    restore = _isolate_solver_cache(family)
    try:
        family.field(specs[0])                                  # aquecimento
        times = []
        for k in range(max(repeat, 1)):
            spec = specs[(k + 1) % len(specs)]
            started = time.perf_counter()
            family.field(spec)
            times.append(time.perf_counter() - started)
    finally:
        restore()
    return statistics.median(times) if times else None


def _isolate_solver_cache(family: Any) -> Any:
    """Aponta o cache do solver para um diretório vazio enquanto a medida roda; devolve o que desfaz."""
    import os
    import tempfile

    try:
        from pinneapple_neural import lpm_families_solver as solver

        env = getattr(solver, "CACHE_ENV", None)
        if not env or getattr(family.reference, "implements", "") != "solver":
            return lambda: None
    except Exception:                                   # noqa: BLE001 - sem o módulo não há cache a isolar
        return lambda: None
    previous = os.environ.get(env)

    def restore() -> None:
        if previous is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = previous

    os.environ[env] = tempfile.mkdtemp(prefix="lpm-breakeven-")
    return restore


def inference_seconds(model: Any, design: Any, *, repeat: int = 3) -> float | None:
    """Quanto o modelo leva para responder uma consulta, em segundos."""
    import torch

    def call() -> None:
        with torch.no_grad():
            model.predict(design)

    return _median_seconds(call, repeat)


def breakeven(*, solve_s: float, inference_s: float, dataset_s: float | None, train_s: float | None,
              n_designs: int | None = None) -> dict[str, Any]:
    """A conta, com o que falta declarado em vez de preenchido.

    ``dataset_s`` ausente cai na estimativa ``n_designs × solve_s`` e o resultado carrega ``estimated: true`` — um
    número estimado é diferente de um número medido, e o relatório não pode imprimir os dois iguais.
    """
    if solve_s is None or solve_s <= 0:
        return {"breakeven_queries": None, "note": "o tempo do solver não foi medido"}
    estimated = dataset_s is None and n_designs is not None
    dataset = float(dataset_s) if dataset_s is not None else (float(n_designs) * solve_s if n_designs else 0.0)
    setup = dataset + float(train_s or 0.0)
    saving = float(solve_s) - float(inference_s or 0.0)
    return {
        "solve_s": float(solve_s), "inference_s": float(inference_s or 0.0),
        "dataset_s": dataset, "dataset_estimated": bool(estimated), "train_s": float(train_s or 0.0),
        "setup_s": setup, "saving_per_query_s": saving,
        "speedup": (float(solve_s) / float(inference_s)) if inference_s else None,
        # uma inferência mais lenta que o solver não tem ponto de equilíbrio: o custo cresce com o uso
        "breakeven_queries": (setup / saving) if saving > 0 else None,
        "note": ("o modelo nunca paga o próprio custo: a inferência é mais lenta que o solver"
                 if saving <= 0 else
                 f"{setup / saving:.0f} consultas para o custo acumulado igualar o do solver direto"),
    }


def measure(out: Path, families: dict[str, Any], *, repeat: int = 3, limit: int | None = None) -> dict[str, Any]:
    """Um run por família que já tem cartão: o tempo do solver, o da inferência e o ponto de equilíbrio."""
    from pinneapple_neural.lpm_pipeline import draw, load_dataset, load_model

    campaign = {}
    for candidate in (out / "campaign.json", out / "runner.json"):
        if candidate.is_file():
            campaign = json.loads(candidate.read_text(encoding="utf-8"))
            break
    rows: dict[str, Any] = {}
    for name, family in families.items():
        root = out / name
        if not (root / "model" / "card.json").is_file():
            continue
        try:
            card = json.loads((root / "model" / "card.json").read_text(encoding="utf-8"))
            dataset_dir = root / "dataset" if (root / "dataset").is_dir() else root
            designs, manifest = load_dataset(dataset_dir)
            model = load_model(root)
            # três corpos diferentes para o solver, pelo motivo escrito em solve_seconds: o mesmo projeto mediria cache
            specs = family.specs() if family.specs() is not None else draw(family, 3, 1, seed=11)
            measured = solve_seconds(family, specs[:3], repeat=repeat)
            # uma família cujo campo vem de campanha guardada tem dois custos diferentes: o de **ler** o campo do
            # disco (o que `field()` faz, e o que `solve_seconds` mede) e o do caso do solver que produziu aquele
            # campo. O carro registrava 1,5 ms de "solver" contra 523 s de caso real, e o ponto de equilíbrio dizia
            # que o modelo nunca se pagava. Quando a família declara o custo do caso, é ele que entra na conta.
            declared = getattr(family, "reference_case_seconds", None)
            n_designs = int(manifest.get("n_designs") or 0) or None
            dataset_s = _stage_seconds(campaign, name, "dataset")
            if declared:
                dataset_s = float(n_designs) * float(declared) if n_designs else dataset_s
                dataset_source = "declared_case_seconds x n_designs"
            else:
                dataset_source = "campaign" if dataset_s is not None else None
            row = breakeven(
                solve_s=declared if declared else measured,
                inference_s=inference_seconds(model, designs[0], repeat=repeat),
                dataset_s=dataset_s,
                train_s=(card.get("training") or {}).get("seconds"),
                n_designs=n_designs,
            )
            row["n_designs"] = int(manifest.get("n_designs") or 0)
            row["solve_s_measured"] = measured
            row["solve_source"] = "declared_by_family" if declared else "measured"
            row["dataset_source"] = dataset_source
            rows[name] = row
        except Exception as exc:                                   # noqa: BLE001 - uma família não derruba a tabela
            rows[name] = {"breakeven_queries": None, "note": f"não medido: {exc.__class__.__name__}: {exc}"}
        if limit is not None and len(rows) >= limit:
            break
    return rows


def _stage_seconds(campaign: dict[str, Any], name: str, stage: str) -> float | None:
    """O tempo que a campanha registrou para a etapa, quando registrou."""
    for entry in campaign.get("families") or []:
        if isinstance(entry, dict) and entry.get("family") == name:
            value = (entry.get(stage) or {}).get("seconds")
            if isinstance(value, (int, float)):
                return float(value)
    return None


def table(rows: dict[str, Any]) -> str:
    head = (f"{'família':22s} {'T_solver':>10s} {'T_infer':>9s} {'speedup':>8s} {'T_dataset':>11s} "
            f"{'T_treino':>9s} {'N*':>8s}")
    lines = [head, "-" * len(head)]
    for name, row in rows.items():
        if row.get("breakeven_queries") is None:
            lines.append(f"{name:22s} {'—':>10s} {'—':>9s} {'—':>8s} {'—':>11s} {'—':>9s} {'—':>8s}  {row.get('note', '')}")
            continue
        estimate = "~" if row.get("dataset_estimated") else " "
        lines.append(f"{name:22s} {row['solve_s'] * 1e3:9.2f}m {row['inference_s'] * 1e3:8.2f}m "
                     f"{row.get('speedup') or 0:7.0f}x {estimate}{row['dataset_s'] / 3600:10.2f}h "
                     f"{row['train_s'] / 3600:8.2f}h {row['breakeven_queries']:8.0f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mede quanto cada modelo custa e a partir de quantas consultas paga")
    parser.add_argument("--out", type=Path, required=True, help="o diretório da campanha")
    parser.add_argument("--families", nargs="*", default=None, help="só estas (padrão: todas as que têm cartão)")
    parser.add_argument("--repeat", type=int, default=3, help="chamadas medidas por família (a mediana decide)")
    parser.add_argument("--json", type=Path, default=None, help="grava a tabela aqui")
    args = parser.parse_args(argv)

    from benchmarks.lpm_campaign import families_by_name

    families = families_by_name()
    if args.families:
        families = {name: value for name, value in families.items() if name in set(args.families)}
    rows = measure(args.out.expanduser(), families, repeat=args.repeat)
    print(table(rows))
    print("\nT_solver e T_infer em ms por consulta; T_dataset e T_treino em horas; N* = consultas até o custo "
          "acumulado do modelo igualar o do solver direto (~ = dataset estimado por n_designs x T_solver)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"{args.json}: {len(rows)} famílias")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
