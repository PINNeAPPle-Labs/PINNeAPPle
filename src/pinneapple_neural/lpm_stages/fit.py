"""Stage 4 of :mod:`pinneapple_neural.lpm_pipeline`: the fit — split **by geometry**, train, and report what the split does and does not say.

Two operating points of one body are the same body, so the split is by geometry and never by design: a model scored
on a body it trained on at another incidence reads as generalisation without being it. The split is fixed by the seed
and written into the card, and a dataset's **refined** geometries (stage 1's second round) are pinned into training —
a body was simulated *because* the model was unsure about it, so it is evidence about the sampler, not about the model.

What the fit measures, and what makes the number usable: the held-out error against the **constant field** baseline,
the ensemble spread, the calibrated confidence, and the out-of-distribution report. :func:`train` also writes
``model/card.json`` (schema ``pinneapple.lpm.family_card/1``) with all of it, and ``model/view.json``, which is what
the panels read.

The registry of design spaces lives in :mod:`pinneapple_neural.lpm_pipeline`, which re-exports this module, so the
import back happens inside :func:`train`.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .._licencas import bloco_de_publicacao
from ..lpm import Design, LargePhysicsModel, canonical_backbone, fit
from .card import _commit as current_commit
from .card import dataset_id
from .dataset import _progress, _solver_versions, load_dataset

if TYPE_CHECKING:                                       # the annotations are strings; this is for the readers of them
    from ..lpm_pipeline import FieldFamily

CARD_SCHEMA = "pinneapple.lpm.family_card/1"
VIEW_SCHEMA = "pinneapple.lpm.view/1"
TRUST = "not_verified_until_independent_review"

__all__ = ["CARD_SCHEMA", "TRUST", "VIEW_SCHEMA", "evaluate", "load_model", "tolerance_record", "train"]


# ---------------------------------------------------------------------------------------------------------- stage 4


def _split_locked(manifest: dict[str, Any], hold_idx: list[int], locked_fraction: float,
                  seed: int) -> tuple[list[int], list[int]]:
    """Divide os corpos do held-out em **validação** e **teste travado**.

    Um held-out que decide alguma coisa deixa de ser held-out: a rodada de refinamento olha o erro dele, a escolha do
    modelo também, e depois de dez decisões o número é o mínimo de dez medidas, não uma medida. O teste travado é a
    resposta a isso — corpos que nenhuma decisão consulta, medidos uma vez no fim e registrados como o número que
    conta. A divisão é por **geometria**, como o split principal: dois pontos de operação do mesmo corpo nunca ficam de
    lados diferentes.
    """
    ids = sorted({int(manifest["designs"][i]["geometry_id"]) for i in hold_idx})
    n_locked = int(round(len(ids) * float(locked_fraction)))
    if not 0 < n_locked < len(ids):
        raise ValueError(f"a locked fraction of {locked_fraction:g} of {len(ids)} held-out geometries leaves "
                         f"{n_locked} locked and {len(ids) - n_locked} for validation; both sides need bodies")
    order = np.random.default_rng(int(seed) + 7).permutation(len(ids))
    locked = {ids[i] for i in order[:n_locked]}
    validation_idx = [i for i in hold_idx if int(manifest["designs"][i]["geometry_id"]) not in locked]
    locked_idx = [i for i in hold_idx if int(manifest["designs"][i]["geometry_id"]) in locked]
    return validation_idx, locked_idx


def _split_by_geometry(manifest: dict[str, Any], holdout_fraction: float,
                       seed: int) -> tuple[list[int], list[int]]:
    """Train/hold-out indices **by geometry**: two operating points of the same body never straddle the split.

    Splitting by design instead would let the model see a body during training and be scored on the same body at
    another operating point, which reads as generalisation without being it.
    """
    ids = sorted({record["geometry_id"] for record in manifest["designs"]})
    if len(ids) < 2:
        raise ValueError("a design space needs at least two geometries to hold one out")
    # a refined body was simulated because the model was unsure about it (stage 1), so it is evidence about the
    # sampler, not about the model: it trains and is never held out. The drawn geometries decide the split.
    refined = set(manifest.get("refined_geometries") or ())
    candidates = [gid for gid in ids if gid not in refined]
    if len(candidates) < 2:
        raise ValueError(f"a design space needs at least two drawn geometries to hold one out; this dataset has "
                         f"{len(candidates)} of {len(ids)} ({len(refined)} refined)")
    order = np.random.default_rng(seed).permutation(len(candidates))
    n_hold = min(max(1, round(len(candidates) * holdout_fraction)), len(candidates) - 1)
    held = {candidates[i] for i in order[:n_hold]}
    train = [i for i, r in enumerate(manifest["designs"]) if r["geometry_id"] not in held]
    hold = [i for i, r in enumerate(manifest["designs"]) if r["geometry_id"] in held]
    return train, hold


def _relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    error = float(torch.linalg.vector_norm(pred - target))
    norm = float(torch.linalg.vector_norm(target))
    return error / norm if norm > 0 else float("nan")


def _warm_start(model: LargePhysicsModel, source: str | Path, expected: dict[str, Any]) -> None:
    """Copy a fitted run's weights into ``model``, refusing a source built for a different architecture.

    A checkpoint is a state dict plus the config it was built from; loading it into a model of another width either
    raises from ``load_state_dict`` with a shape nobody can read, or — worse — succeeds for the layers that happen to
    match. Comparing the config first turns that into one sentence.
    """
    path = Path(source) / "model" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"init_from: {path} is not a fitted run (it has no model/model.pt)")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload.get("config") or {}
    theirs = {"dim": int(config.get("dim", expected["dim"])),
              "n_params": int(config.get("n_params", expected["n_params"])),
              "radii": list(config.get("radii") or expected["radii"])}
    mismatched = [k for k in ("dim", "n_params", "radii") if expected[k] != theirs[k]]
    if mismatched:
        detail = ", ".join(f"{k}: {expected[k]} != {theirs[k]}" for k in mismatched)
        raise ValueError(f"init_from {path} was fitted for another design space ({detail}); warm-starting across a "
                         f"different conditioning width or point dimension mixes two models rather than transferring "
                         f"one")
    state = payload["state_dict"]
    if "train_codes" in state:
        # the codes travel with the weights and the fit replaces them with this dataset's, so the buffer is only
        # sized here to make the load succeed
        model.train_codes = state["train_codes"].clone()
    _adopt_buffer_shapes(model, state)
    model.load_state_dict(state)


def _adopt_buffer_shapes(model: LargePhysicsModel, state: dict[str, Any]) -> None:
    """Dá ao modelo recém-construído a largura dos buffers que o checkpoint decide.

    A faixa dos parâmetros, o perfil de forma e a sua padronização têm largura definida pelos dados, então nascem com
    zero colunas num modelo novo. Copiar o estado sem adotar a largura é erro de forma; adotar só o que está vazio não
    esconde um peso que falte de verdade.
    """
    for nome, tensor in state.items():
        atual = getattr(model, nome, None)
        if torch.is_tensor(atual) and atual.shape != tensor.shape and atual.numel() == 0:
            setattr(model, nome, tensor.clone())


def _complete_state(model: LargePhysicsModel, state: dict[str, Any]) -> dict[str, Any]:
    """Preenche os buffers que o checkpoint é velho demais para ter, e só eles.

    A referência do OOD ganhou dimensão e limiar ao longo do tempo; um ``model.pt`` de antes não os traz. Carregar
    com ``strict=False`` esconderia também um peso que faltasse de verdade — o que se quer é repor o **default** dos
    buffers novos e continuar estrito em todo o resto.
    """
    atuais = model.state_dict()
    return {k: (state[k] if k in state else atuais[k].clone()) for k in atuais}


def load_model(out_dir: str | Path, device: str | None = None) -> LargePhysicsModel:
    """Load a model written by :func:`train`, so a fitted design space can be used without the pipeline.

    The training geometry codes travel in the checkpoint, so the out-of-distribution rule still measures against the
    bodies the model was actually fitted on.
    """
    payload = torch.load(Path(out_dir) / "model" / "model.pt", map_location="cpu", weights_only=False)
    config = payload["config"]
    model = LargePhysicsModel(
        dim=int(config["dim"]), n_fields=int(config["n_fields"]), n_params=int(config["n_params"]),
        radii=tuple(config["radii"]), n_freq=int(config["n_freq"]), width=int(config["width"]),
        code=int(config["code"]), n_heads=int(config["n_heads"]), backbone=str(config["backbone"]),
        attn_heads=int(config["attn_heads"]), attn_layers=int(config["attn_layers"]),
        # um ``model.pt`` anterior a esta versão não registra a representação, e a dele era a DeepSets
        encoder=str(config.get("encoder", "deepsets")),
        smart_latent_tokens=int(config.get("smart_latent_tokens", 64)),
        smart_sample_points=int(config.get("smart_sample_points", 128)),
        smart_surface=config.get("smart_surface", False),
    )
    state = payload["state_dict"]
    if "train_codes" in state:
        # the remembered codes are a buffer whose size is the number of distinct training bodies, so it has to be
        # sized from the checkpoint before the state is copied into it
        model.train_codes = state["train_codes"].clone()
    _adopt_buffer_shapes(model, state)
    model.load_state_dict(_complete_state(model, state) if model.backbone in ("mlp", "attention") else state)
    default_device = ("cuda" if torch.cuda.is_available() else "cpu") if model.backbone not in ("mlp", "attention") else (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(torch.device(device or default_device))
    model.eval()
    return model


def evaluate(model: LargePhysicsModel, family: FieldFamily, designs: list[Design],
             train_designs: list[Design] | None = None) -> dict[str, Any]:
    """Held-out error, ensemble spread, constant-field baseline and the OOD report, over a list of designs.

    Everything here is in the family's physical units: the model fits the scaled field, and the scale is undone
    before any error is computed, so a reported number can be compared with the reference's own units.
    """
    scales = torch.tensor(family.scales, dtype=torch.float32)
    field_error = torch.zeros(len(scales), dtype=torch.float64)
    field_normal = torch.zeros_like(field_error)
    rows, squared_error, squared_normal, base_error, base_normal = [], 0.0, 0.0, 0.0, 0.0
    pares: list[tuple[float, float]] = []
    spreads: list[float] = []
    dentro_do_envelope: list[tuple[bool, float, float]] = []
    envelope = None
    if train_designs:
        larguras = {int(d.params.numel()) for d in train_designs}
        if len(larguras) == 1 and larguras.pop() > 0:
            empilhado = torch.stack([d.params for d in train_designs])
            envelope = (empilhado.min(0).values, empilhado.max(0).values)
    baseline = None
    if train_designs:
        stacked = torch.cat([d.target * scales for d in train_designs])
        baseline = stacked.mean(0)  # the constant field: the mean target vector of the training designs
    for design in designs:
        report = model.predict(design)
        pred = report["mean"].detach().cpu() * scales
        target = design.target * scales
        error = float(torch.linalg.vector_norm(pred - target))
        norm = float(torch.linalg.vector_norm(target))
        squared_error += error ** 2
        squared_normal += norm ** 2
        field_error += (pred.double() - target.double()).square().sum(dim=0)
        field_normal += target.double().square().sum(dim=0)
        pares.append((error, norm))
        if envelope is not None:
            dentro = bool(((design.params >= envelope[0]) & (design.params <= envelope[1])).all())
            dentro_do_envelope.append((dentro, error, norm))
        if baseline is not None:
            base_error += float(torch.linalg.vector_norm(baseline.expand_as(target) - target)) ** 2
            base_normal += norm ** 2
        std = report["std"].detach().reshape(-1)
        spreads += [float(v) for v in std]
        rows.append({"relative_l2": error / norm if norm > 0 else None,
                     # a norma do alvo vai para o cartão porque sem ela o p90 não é reconferível: o erro relativo de
                     # um alvo pequeno é grande por construção, e quem lê o p90 precisa poder ver o denominador
                     "target_norm": norm,
                     "max_abs_error": float((pred - target).abs().max()),
                     "mean_std": float(std.mean()), "ood": bool(report["ood"]),
                     "ood_score": float(report["ood_score"]),
                     # por que o alarme tocou: fora da faixa de operação do treino (extrapolação) ou longe na
                     # assinatura (fora da distribuição). As duas causas somadas escondem uma na outra
                     "extrapolates": bool(report.get("extrapolates")),
                     "ood_reasons": [str(r) for r in report.get("reasons") or []]})
    errors = sorted(r["relative_l2"] for r in rows if r["relative_l2"] is not None)
    # a cauda, medida de dois jeitos. `errors` divide cada erro pela norma do **próprio** alvo, e numa família cuja
    # norma do alvo varia por um fator de cinco isso mede o quanto o alvo é pequeno, não o quanto o modelo erra: no
    # `pp_airfoil` o p90 sai 0,599 contra uma média de 0,108, com o erro **absoluto** plano em ângulo de ataque. A
    # segunda conta divide pelo alvo RMS do conjunto, que é a mesma escala para todos os desenhos.
    absolutos = sorted(float(r["max_abs_error"]) for r in rows)
    norma_rms = math.sqrt(squared_normal / len(pares)) if pares and squared_normal > 0 else 0.0
    escala_compartilhada = sorted(erro / norma_rms for erro, _ in pares) if norma_rms > 0 else []
    std_t = torch.tensor(spreads) if spreads else torch.zeros(1)
    return {
        "n_designs": len(designs),
        "n_points": sum(int(d.query.shape[0]) for d in designs),
        "relative_l2": math.sqrt(squared_error / squared_normal) if squared_normal > 0 else None,
        "per_field_relative_l2": {name: (math.sqrt(float(e / n)) if n > 0 else None)
                                  for name, e, n in zip(family.field_names, field_error, field_normal, strict=True)},
        "relative_l2_p90": errors[min(int(0.9 * (len(errors) - 1)), len(errors) - 1)] if errors else None,
        #: A mesma cauda na escala do conjunto — o erro de cada desenho sobre o alvo RMS de **todos** eles. Não
        #: substitui o de cima (os cartões anteriores só têm aquele) e responde melhor quando os alvos têm tamanhos
        #: muito diferentes: no `pp_airfoil` o p90 por desenho é 0,599 e a média agrupada 0,108, com o erro absoluto
        #: plano em ângulo de ataque — ali o primeiro número mede o quanto o alvo é pequeno, não o quanto o modelo erra
        "relative_l2_p90_shared_scale": (
            escala_compartilhada[min(int(0.9 * (len(escala_compartilhada) - 1)), len(escala_compartilhada) - 1)]
            if escala_compartilhada else None),
        "absolute_error_p90": (absolutos[min(int(0.9 * (len(absolutos) - 1)), len(absolutos) - 1)]
                               if absolutos else None),

        "max_abs_error": max(r["max_abs_error"] for r in rows) if rows else None,
        "constant_field_baseline_relative_l2": (math.sqrt(base_error / base_normal)
                                                if base_normal > 0 else None),
        "tolerance_scope": _tolerance_scope(dentro_do_envelope),
        "spread": {"mean_std": float(std_t.mean()), "p95_std": float(torch.quantile(std_t, 0.95)),
                   "max_std": float(std_t.max()),
                   "note": "standard deviation between the bagged ensemble heads, not a confidence level"},
        "per_design": rows,
    }


def _solvers_match(dataset_solvers: dict[str, str], installed: dict[str, str]) -> bool | None:
    """O acervo foi escrito pelos solvers que estão instalados agora? ``None`` quando não há o que comparar."""
    if not dataset_solvers or not installed:
        return None
    comuns = set(dataset_solvers) & set(installed)
    return all(dataset_solvers[k] == installed[k] for k in comuns) if comuns else None


def tolerance_record(held: dict[str, Any], tolerance: float) -> dict[str, Any]:
    """O veredicto da tolerância, com o número que o sustenta declarado ao lado dele.

    Duas leituras de um cartão são legítimas e não são a mesma: "o modelo cabe no padrão" e "o agregado do teste
    cabe no padrão". Quando parte do teste extrapola, elas discordam — e o cartão do carro discordava em silêncio:
    ``within_tolerance: true`` ao lado de 0,200 contra tolerância 0,17, porque o veredicto era sobre os seis corpos
    dentro do envelope (0,166) e o número ao lado era o agregado. Nada estava errado na medição; o registro é que não
    dizia sobre o que respondia, e um leitor automático (o índice de evidência, um relatório) escolhia o lado errado.

    Este é o único lugar que decide qual número responde pela tolerância, e devolve os três campos que impedem a
    leitura ambígua: a base (``inside_envelope`` ou ``aggregate``), o erro nessa base, e o veredicto do agregado
    separado do veredicto da família.
    """
    escopo = held.get("tolerance_scope") or None
    dentro = escopo.get("relative_l2_inside") if escopo else None
    base = "inside_envelope" if dentro is not None else "aggregate"
    aplica = dentro if dentro is not None else held.get("relative_l2")
    agregado = held.get("relative_l2")
    return {
        "tolerance_basis": base,
        "relative_l2_within_basis": aplica,
        "within_tolerance": aplica is not None and float(aplica) <= tolerance,
        "within_tolerance_aggregate": agregado is not None and float(agregado) <= tolerance,
    }


def _tolerance_scope(por_design: list[tuple[bool, float, float]]) -> dict[str, Any] | None:
    """O mesmo erro, separado por dentro e fora do envelope de operação do treino.

    A tolerância de uma família é medida no conjunto de teste, mas o conjunto de teste de um acervo publicado
    costuma ter corpos **fora** do que o treino cobriu — e aí o número agregado mistura duas coisas: o erro de
    interpolação, que é o que a tolerância promete, e o erro de extrapolação, que é outra afirmação. Separar é o que
    impede um padrão de ser declarado cumprido por causa de um subconjunto, ou descumprido por causa do outro.
    """
    dentro = [d for d in por_design if d[0]]
    fora = [d for d in por_design if not d[0]]
    if not por_design or not fora:
        return None                                     # nada fora do envelope: o agregado já é o número
    def _erro(parcelas: list[tuple[bool, float, float]]) -> float | None:
        soma = sum(e ** 2 for _, e, _ in parcelas)
        norma = sum(n ** 2 for _, _, n in parcelas)
        return math.sqrt(soma / norma) if norma > 0 else None
    return {
        "rule": "o envelope é o mínimo e o máximo de cada parâmetro de operação sobre os desenhos de treino",
        "n_inside": len(dentro), "n_outside": len(fora),
        "relative_l2_inside": _erro(dentro), "relative_l2_outside": _erro(fora),
        "note": "a tolerância é uma afirmação sobre dentro do envelope; fora dele o número é extrapolação, e o "
                "cartão reporta os dois separados em vez de um agregado que não é nem uma coisa nem outra",
    }


def _ood_report(model: LargePhysicsModel, family: FieldFamily,
                holdout: list[Design]) -> dict[str, Any]:
    """The OOD flag on the family's own outside-the-family probes and on the held-out designs."""
    probes = []
    from ..lpm_pipeline import build

    for name, spec in family.ood_probes():
        report = model.ood(build(family, spec))
        probes.append({"name": name, "ood": bool(report["ood"]), "ood_score": float(report["ood_score"]),
                       "reasons": [str(r) for r in report["reasons"]]})
    inside = []
    for i, design in enumerate(holdout):
        report = model.ood(design)
        inside.append({"name": f"held-out design {i}", "ood": bool(report["ood"]),
                       "ood_score": float(report["ood_score"]),
                       "extrapolates": bool(report.get("extrapolates")),
                       "reasons": [str(r) for r in report.get("reasons") or []]})
    scores = sorted(r["ood_score"] for r in inside)
    # as sondas formais de extrapolação: geradas do contrato da família (cada parâmetro empurrado para fora da caixa
    # declarada), não escolhidas por ninguém. Uma que passe é falso negativo, e é a contagem que importa: o alarme
    # existe para dizer que o modelo está sendo perguntado sobre outro regime.
    formal = []
    for name, spec in family.extrapolation_probes():
        try:
            report = model.ood(build(family, spec))
        except Exception as exc:                                   # noqa: BLE001 - uma sonda recusada não derruba o cartão
            # a referência da própria família pode recusar o projeto sonda (o Teertstra do dissipador não cobre o
            # Reynolds que a velocidade a 25 % acima do máximo pede). Isso não é falha do alarme: é a informação de
            # que, naquele braço, não existe verdade contra a qual medir. Fica escrito com o motivo.
            formal.append({"name": name, "ood": None, "ood_score": None, "extrapolates": None,
                           "buildable": False, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        formal.append({"name": name, "ood": bool(report["ood"]), "ood_score": float(report["ood_score"]),
                       "extrapolates": bool(report.get("extrapolates")), "buildable": True,
                       "reasons": [str(r) for r in report.get("reasons") or []]})
    buildable = [entry for entry in formal if entry.get("buildable")]
    missed = [entry["name"] for entry in buildable if not entry["ood"]]
    return {
        "probes": probes,
        "held_out": inside,
        "extrapolation_probes": formal,
        "extrapolation_probes_total": len(formal),
        "extrapolation_probes_buildable": len(buildable),
        "extrapolation_probes_flagged": len(buildable) - len(missed),
        "extrapolation_false_negatives": missed,
        "probes_flagged": sum(1 for p in probes if p["ood"]),
        "probes_total": len(probes),
        "held_out_flagged": sum(1 for r in inside if r["ood"]),
        # o alarme tem duas causas e o cartão separa as duas: um desenho fora da faixa de operação extrapola; um
        # desenho longe na assinatura está fora da distribuição. Somadas, uma escondia a outra — o carro registrava
        # quatro desenhos "sinalizados" com escore 0,02 contra limiar 1,5 e nenhuma linha dizendo por quê
        "held_out_extrapolating": sum(1 for r in inside if r.get("extrapolates")),
        "held_out_flagged_by_distance": sum(1 for r in inside
                                            if r["ood"] and not r.get("extrapolates")),
        "held_out_ood_score_max": scores[-1] if scores else None,
        "held_out_ood_score_median": scores[len(scores) // 2] if scores else None,
        "threshold": float(getattr(model, "ood_factor", torch.tensor([1.5]))[0]),
        "threshold_rule": "a distância da assinatura (geometria + parâmetros) sobre o 95º percentil das distâncias "
                          "ao vizinho mais próximo no treino, acima do limiar calibrado na validação para deixar "
                          "passar 90 % dela",
        "note": "reported as measured: a probe the model does not flag is not thereby inside its validity domain",
        # o que a assinatura **não** vê: uma família cujo que varia entre desenhos é oculto declara aqui, com o número
        # medido, para que o cartão não dê a um cenário novo a confiança que ele deu aos que o modelo viu
        "blind_spots": list(family.ood_blind_spots()),
    }


def _stride(n: int, keep: int) -> list[int]:
    """Every ``n/keep``-th index: the shape of a curve without the file becoming the dataset again."""
    if n <= keep:
        return list(range(n))
    step = n / float(keep)
    return [min(n - 1, int(i * step)) for i in range(keep)]


def _view(*, family_info: dict[str, Any], manifest: dict[str, Any], designs: list[Design], train_idx: list[int],
          hold_idx: list[int], history: list[float], held: dict[str, Any], model: LargePhysicsModel,
          scales: torch.Tensor, tolerance: float, locked_idx: list[int] = ()) -> dict[str, Any]:
    """What a screen draws: the loss curve, the design space and its split, the bodies, and predictions.

    Written next to the card so a figure can be rebuilt without refitting anything. Everything is in the family's
    physical units, and every sample carries the design it came from — a picture of one held-out body is a picture of
    that body, never a claim about a part nobody ran.
    """
    records = manifest["designs"]
    first = records[0] if records else {"geometry": {}, "operating": {}}
    names = [*first.get("geometry", {}), *first.get("operating", {})]
    held_pos = {int(i): k for k, i in enumerate(hold_idx)}
    locked = {int(i) for i in locked_idx}

    rows = []
    for i, record in enumerate(records):
        values = {**record.get("geometry", {}), **record.get("operating", {})}
        k = held_pos.get(i)
        rows.append({"label": record.get("label", str(i)), "geometry_id": record.get("geometry_id"),
                     "values": {n: float(values[n]) for n in names if isinstance(values.get(n), (int, float))},
                     # o grupo vai explícito: quem lê a view para reconstruir o split (o comparador) precisa saber
                     # que um corpo travado não é treino nem validação, e "held_out: false" sozinho o poria no treino
                     "split": "locked" if i in locked else ("validation" if k is not None else "train"),
                     "held_out": k is not None,
                     "relative_l2": (held["per_design"][k]["relative_l2"] if k is not None else None)})

    def spread(name: str) -> float:
        vals = [r["values"][name] for r in rows if name in r["values"]]
        if not vals:
            return 0.0
        return (max(vals) - min(vals)) / (abs(max(vals)) + abs(min(vals)) + 1e-12)

    # the two parameters the design space actually varies most, so the scatter is the design space and not two
    # nearly-constant axes with everything piled in a line
    axes = sorted([n for n in names if rows and n in rows[0]["values"]], key=spread, reverse=True)[:2]
    idx = _stride(len(history), 240)

    picks: list[int] = []
    scored = sorted((k for k in range(len(hold_idx)) if held["per_design"][k]["relative_l2"] is not None),
                    key=lambda k: held["per_design"][k]["relative_l2"])
    if scored:                                          # the best, the median and the worst held-out body
        for k in (scored[0], scored[len(scored) // 2], scored[-1]):
            if k not in picks:
                picks.append(k)
    field_names = list(family_info["field_names"])
    chosen = [(f"held-out {k}", hold_idx[k], True) for k in picks]
    if train_idx:
        chosen.append(("training", train_idx[0], False))
    samples = []
    for tag, position, is_held in chosen:
        design = designs[position]
        report = model.predict(design)
        pred = (report["mean"].detach().cpu() * scales).numpy()
        target = (design.target * scales).numpy()
        q = design.query.detach().cpu().numpy()
        pts = design.points.detach().cpu().numpy()
        if family_info.get("kind") == "custom":
            q, pts = q * family_info["characteristic_length_m"], pts * family_info["characteristic_length_m"]
        keep_q, keep_p = _stride(len(q), 240), _stride(len(pts), 240)
        same = bool(q.shape == pts.shape and np.allclose(q, pts))
        samples.append({
            "label": tag, "design": records[position].get("label", str(position)), "held_out": is_held,
            "relative_l2": (held["per_design"][held_pos[position]]["relative_l2"] if is_held else None),
            "ood": bool(report["ood"]),
            # whether the field is evaluated on the body's own points: the 3-D viewer colours the skin only when the
            # values and the vertices are one set, and draws the bare geometry when they are not
            "at_points": same,
            "points": pts[keep_p].tolist(), "query": q[keep_q].tolist(),
            "target": {f: target[keep_q, j].tolist() for j, f in enumerate(field_names)},
            "pred": {f: pred[keep_q, j].tolist() for j, f in enumerate(field_names)},
        })
    return {
        "schema": VIEW_SCHEMA,
        "family": family_info["name"],
        "title": family_info.get("title", family_info["name"]),
        "dim": int(family_info["dim"]),
        "fields": field_names,
        "units": list(family_info.get("field_units", [])),
        "reference": family_info.get("reference", {}),
        "tolerance": float(tolerance),
        "n_designs": len(rows),
        "split": {"n_train": len(train_idx), "n_held_out": len(hold_idx)},
        "params": names,
        "axes": axes,
        "designs": rows,
        "loss": {"epoch": [i + 1 for i in idx], "loss": [float(history[i]) for i in idx]},
        "samples": samples,
        "note": ("every field here came from the family's own reference (see the card); the prediction is the model's "
                 "mean over its bagged heads, and a sample is one body, not a statement about the design space"),
    }


def _replicates(family: Any, train_designs: list[Design], hold_designs: list[Design], *, seed: int, epochs: int,
                lr: float, batch_designs: int, device: str, count: int, config: dict[str, Any],
                first: dict[str, Any]) -> dict[str, Any] | None:
    """O mesmo split, outras sementes — a barra de erro que um número só não tem.

    A divisão é a mesma de propósito: o que muda entre as repetições é a inicialização e a ordem dos lotes, não os
    corpos. Sem isso o desvio entre sementes mediria também a sorte do split, e uma família com poucos corpos
    apareceria instável por causa do sorteio dos corpos e não do treino.
    """
    if count <= 1:
        return None
    values = [first["relative_l2"]]
    baselines = [first["constant_field_baseline_relative_l2"]]
    seeds = [int(seed)]
    for extra in range(1, int(count)):
        torch.manual_seed(int(seed) + extra)
        other = LargePhysicsModel(**config).to(device)
        fit(other, train_designs, epochs=epochs, lr=lr, seed=int(seed) + extra,
            batch_designs=min(batch_designs, len(train_designs)), device=torch.device(device))
        other.eval()
        repeated = evaluate(other, family, hold_designs, train_designs)
        seeds.append(int(seed) + extra)
        values.append(repeated["relative_l2"])
        baselines.append(repeated["constant_field_baseline_relative_l2"])
    finite = [v for v in values if v is not None]
    mean = sum(finite) / len(finite) if finite else None
    sd = (math.sqrt(sum((v - mean) ** 2 for v in finite) / (len(finite) - 1))
          if len(finite) > 1 else None)
    return {"seeds": seeds, "held_out": values, "baseline": baselines, "mean": mean, "sd": sd,
            "note": (f"{family.name}: o mesmo split, sementes {seeds[0]}–{seeds[-1]}; o número do cartão é a "
                     "primeira e o desvio entre elas é o que separa uma diferença de modelo de uma diferença de "
                     "sorte na inicialização")}


def _evidence(model: LargePhysicsModel, family: Any, pairs: list[tuple[Design, dict[str, Any]]], *,              tolerance: float, limit: int = 4) -> dict[str, Any]:
    """Os portões do VeriPhysics e as métricas de engenharia, sobre alguns corpos do held-out.

    O custo é o da referência: cada corpo amostrado aqui é resolvido de novo pela família para dar o alvo, e é por isso
    que ``limit`` existe. O número que fica no cartão é o **pior** dos corpos amostrados, não a média: um portão que
    passa em três corpos e falha no quarto não passou.
    """
    from ..lpm_pipeline import DesignSpec
    from .gates import engineering_report, surface_gates

    scales = torch.tensor(family.scales, dtype=torch.float32)
    gates: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, float]] = {}
    sampled = 0
    for design, record in pairs[:limit]:
        reported = model.predict(design)
        predicted = (reported["mean"].detach().cpu() * scales).numpy()
        reference = (design.target * scales).numpy()
        points = design.query.numpy() if design.query is not None else design.points.numpy()
        if family.describe().get("kind") == "custom":
            points = points * family.characteristic_length_m
        spec = DesignSpec(geometry=dict(record["geometry"]), operating=dict(record["operating"]),
                          geometry_id=int(record["geometry_id"]), label=record.get("label", ""))
        sampled += 1
        for result in surface_gates(family, spec, predicted, reference, tolerance=tolerance, points=points,
                                    model=family.name, field=", ".join(family.field_names)).results:
            entry = gates.setdefault(result.check_id, {"status": result.status, "value": result.value,
                                                       "tolerance": result.tolerance, "detail": result.detail})
            if result.passed is False:
                entry["status"] = "failed"
            elif result.passed is None and entry["status"] != "failed":
                entry["status"] = "not run"
            if result.value is not None and (entry["value"] is None or result.value > entry["value"]):
                entry["value"], entry["detail"] = result.value, result.detail
        for name, values in engineering_report(family, spec, predicted, reference, points=points).items():
            # fica o corpo com o pior erro, não a média entre corpos: ``cl`` de dois corpos diferentes não se somam, e
            # uma média deles seria um número que não pertence a geometria nenhuma
            previous = metrics.get(name)
            worse = previous is None or values["error"] > previous["error"]
            metrics[name] = ({"reference": values["reference"], "predicted": values["predicted"],
                              "error": values["error"], "design": spec.label} if worse else previous)
    declared = bool(gates) or bool(metrics)
    return {"sampled_designs": sampled, "gates": gates, "engineering": metrics,
            "note": ("pior dos corpos amostrados; um portão só passa se passar em todos"
                     if declared else
                     "a família não declara quantidade conservada, contorno exato, equação nem métrica de "
                     "engenharia: os portões ficam 'not run' em vez de 'passed'")}


def train(dataset_dir: str | Path, out_dir: str | Path, *, epochs: int = 400, lr: float = 2e-3,
          holdout_fraction: float = 0.25, seed: int = 0, width: int = 96, n_heads: int = 4,
          code: int = 32, n_freq: int = 6, backbone: str = "attention", attn_layers: int = 2,
          attn_heads: int = 4, batch_designs: int = 32, radii: tuple[float, float, float] = (0.1, 0.4, 1.2),
          device: str | None = None, verbose: bool = False, progress_every_s: float = 0.0,
          resume: bool = False, init_from: str | Path | None = None, locked_fraction: float = 0.0,
          replicates: int = 1, evidence_designs: int = 4, loss: str = "mse",
          weight_decay: float = 0.0, encoder: str = "deepsets", smart_latent_tokens: int = 64,
          smart_sample_points: int = 128, smart_surface: bool = False, problem=None) -> dict[str, Any]:
    """Fit an LPM on a dataset and write the model and its card.

    With the SMART backbone, pass smart_surface=True for fields on a surface. This centers
    the operator coordinates, scales them by the longest box extent and supplies nearest
    normals to the decoder. Use the default for volume queries or ambiguous surface normals.

    The split is by geometry (see :func:`_split_by_geometry`); the reported error is therefore on bodies the model
    never saw, at operating points it never saw. Nothing here decides that the model is good: it measures it and
    says how.

    ``progress_every_s`` writes ``model/progress.json`` at that interval while the fit runs — epoch of how many, the
    loss so far and the time still needed — so a four-hour fit is not one line of output at the end with nothing
    between. ``0``, the default, writes nothing.

    ``resume`` keeps ``model/fit.pt`` while the fit runs (see :func:`~.lpm.fit`), so a run that is killed continues
    from its last checkpoint instead of from epoch one; the file is gone once the fit finishes.

    ``init_from`` warm-starts from a run's ``model/model.pt`` — the fine-tune between design spaces. The weights are
    only meaningful if the architecture and the conditioning width match, so a mismatch is refused with the two
    numbers named rather than loaded into a model whose first layer is a different size.

    ``locked_fraction`` separates a **locked test** from the validation set: a fraction of the held-out geometries is
    measured once and recorded apart, and nothing downstream (the refinement, the report's choice of what to show)
    consults it. Without it the held-out is a validation set wearing the name of a test.

    ``replicates`` fits the same split with seeds ``seed, seed+1, …`` and records the spread of the held-out error
    across them in the card: one seed is a number without an error bar, and the bar is what makes a comparison between
    two families mean anything.
    """
    backbone = canonical_backbone(backbone)
    designs, manifest = load_dataset(dataset_dir)
    # the dataset caches the neighbourhood features for the radii it was written with; fitting with other radii would
    # make that cache unusable and pay the distance matrix again on every step, so the manifest wins.
    cached = tuple((manifest.get("local") or {}).get("radii") or ())
    if cached and tuple(radii) != cached:
        radii = cached
    family_info = manifest["family"]
    from ..lpm_pipeline import family_from_description
    family = family_from_description(family_info) if problem is None else problem
    if problem is not None and (family_info.get("kind") != "custom" or problem.describe() != family_info):
        raise ValueError("Supplied custom problem does not match the dataset contract")
    if backbone.startswith("physicsnemo_") and any(d.points.shape != d.query.shape or
                                                    not torch.equal(d.points, d.query) for d in designs):
        raise ValueError("PhysicsNeMo LPM backbones require queries identical to surface points")
    dataset_solvers = dict((manifest.get("environment") or {}).get("solvers") or {})
    published = family.published_split(manifest["designs"])
    train_idx, hold_idx = published if published is not None else _split_by_geometry(
        manifest, holdout_fraction, seed)
    locked_idx: list[int] = []
    if locked_fraction > 0.0:
        if published is not None:
            raise ValueError(f"{family_info['name']}: o split é publicado pelo dataset e já está fixado; uma fração "
                             "travada aqui dividiria um teste que os autores definiram")
        hold_idx, locked_idx = _split_locked(manifest, hold_idx, locked_fraction, seed)
    train_designs = [designs[i] for i in train_idx]
    hold_designs = [designs[i] for i in hold_idx]
    locked_designs = [designs[i] for i in locked_idx]
    default_device = ("cuda" if torch.cuda.is_available() else "cpu") if backbone not in ("mlp", "attention") else (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device or default_device)
    torch.manual_seed(int(seed))
    model = LargePhysicsModel(
        dim=int(family_info["dim"]), n_fields=len(family_info["field_names"]),
        n_params=len(family_info["operating_params"]) + len(family_info.get("geometry_features", {})),
        radii=radii, n_freq=n_freq, width=width, code=code,
        n_heads=n_heads, backbone=backbone, attn_heads=attn_heads, attn_layers=attn_layers,
        encoder=encoder, smart_latent_tokens=smart_latent_tokens, smart_sample_points=smart_sample_points,
        smart_surface=smart_surface,
    ).to(dev)
    if init_from is not None:
        _warm_start(model, Path(init_from), expected={"dim": int(family_info["dim"]),
                                                      "n_params": len(family_info["operating_params"])
                                                      + len(family_info.get("geometry_features", {})),
                                                      "radii": list(radii)})
    started = time.monotonic()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    progress_path = Path(out_dir) / "model" / "progress.json"
    first_loss: list[float] = []
    resumed_from = [epochs]                       # lowered to the first epoch this run actually ran
    last_progress = [started]

    def _on_epoch(epoch: int, loss: float) -> None:
        if not first_loss:
            first_loss.append(loss)
        resumed_from[0] = min(resumed_from[0], epoch - 1)    # a resumed fit reports the rate of this run, not of both
        now = time.monotonic()
        if now - last_progress[0] >= progress_every_s or epoch == epochs:
            _progress(progress_path, kind="fit", family=family_info["name"], started_at=started_at, started=started,
                      done=epoch, total=epochs, loss=round(loss, 8), loss_first=round(first_loss[0], 8),
                      resumed_from=resumed_from[0],
                      n_train_designs=len(train_designs), n_holdout_designs=len(hold_designs), device=str(dev))
            last_progress[0] = now

    if progress_every_s > 0:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.unlink(missing_ok=True)           # a previous run's record is not this run's progress
        on_epoch = _on_epoch
    else:
        on_epoch = None
    if resume:
        # the first checkpoint is written at the end of epoch one, before anything below creates the model directory:
        # a fresh run directory plus ``resume`` and no progress writer failed there, which is how this was found
        (Path(out_dir) / "model").mkdir(parents=True, exist_ok=True)
    history = fit(model, train_designs, epochs=epochs, lr=lr, seed=seed,
                  batch_designs=min(batch_designs, len(train_designs)), device=dev, on_epoch=on_epoch,
                  checkpoint_dir=(Path(out_dir) / "model") if resume else None, loss=loss,
                  weight_decay=weight_decay)
    seconds = time.monotonic() - started
    if backbone.startswith("physicsnemo_"):
        model._external_member.budget = f"{epochs} LPM epochs, one optimizer update per epoch"
        model._external_member.trained_on = f"{len(train_designs)} design(s)"
    if progress_every_s > 0:
        _progress(progress_path, kind="fit", family=family_info["name"], started_at=started_at, started=started,
                  done=epochs, total=epochs, finished=True,
                  loss=round(history[-1], 8) if history else None,
                  loss_first=round(history[0], 8) if history else None,
                  n_train_designs=len(train_designs), n_holdout_designs=len(hold_designs), device=str(dev))
    model.eval()
    # o limiar do alarme é escolhido na validação, antes de medir: um limite fixo ou grita com o normal ou nunca toca
    model.calibrate_ood(hold_designs)
    held = evaluate(model, family, hold_designs, train_designs)
    # o erro no próprio treino, medido e não deduzido da perda: a perda é a do objetivo (com a escala do alvo e o
    # bootstrap), e a diferença treino−teste é uma afirmação sobre generalização que só se faz comparando a mesma
    # conta nos dois conjuntos. Uma amostra do treino basta para a ordem de grandeza e não custa o fit de novo.
    sample_idx = _stride(len(train_designs), min(len(train_designs), max(8, evidence_designs * 6)))
    sample = [train_designs[i] for i in sample_idx] or train_designs
    train_report = evaluate(model, family, sample, None)
    generalization = {
        "train_relative_l2": train_report["relative_l2"],
        "held_out_relative_l2": held["relative_l2"],
        "gap": (None if train_report["relative_l2"] is None or held["relative_l2"] is None
                else held["relative_l2"] - train_report["relative_l2"]),
        "n_train_evaluated": len(sample), "n_train_designs": len(train_designs),
        "note": "a mesma conta nos dois conjuntos; a perda de treino não serve para isto, porque carrega a escala do "
                "alvo e o peso do bootstrap",
    }
    ood = _ood_report(model, family, hold_designs)
    tolerance = float(family_info.get("tolerance", 0.05))
    # a tolerância é uma afirmação sobre interpolação; quando parte do conjunto de teste cai fora do envelope de
    # operação do treino (o caso do carro, cujos quatro corpos a 60 m/s extrapolam), quem responde por ela é o
    # subconjunto de dentro, e o agregado deixa de ser o número a comparar
    escopo = held["tolerance_scope"]
    medido_para_a_tolerancia = (escopo["relative_l2_inside"]
                                if escopo and escopo["relative_l2_inside"] is not None else held["relative_l2"])
    within = medido_para_a_tolerancia is not None and medido_para_a_tolerancia <= tolerance
    # dois números, e o cartão diz qual é qual: o agregado de `held_out.relative_l2` e o que a tolerância de fato
    # compara. Sem isto o cartão do carro lia `within_tolerance: true` ao lado de 0,200 contra tolerância 0,17 e
    # parecia contradição — não era, mas quem lê não tinha como saber; e um leitor automático (o índice de evidência,
    # um relatório) escolhia o lado errado. `within_tolerance` continua sendo o veredicto da família (o subconjunto
    # de dentro, quando há fora), e o agregado ganha o seu próprio, para nunca ser lido como se fosse o outro.
    veredicto = tolerance_record(held, tolerance)
    base_da_tolerancia = veredicto["tolerance_basis"]
    agregado_dentro = veredicto["within_tolerance_aggregate"]
    within = veredicto["within_tolerance"]
    # o teste travado é medido porque medir é de graça; o que ele *não* faz é voltar para nenhuma decisão deste
    # pipeline, e o cartão carrega isso escrito para que ninguém o use como validação sem saber
    locked = evaluate(model, family, locked_designs, train_designs) if locked_designs else None
    evidence = _evidence(model, family,
                         [(designs[i], manifest["designs"][i]) for i in hold_idx],
                         tolerance=tolerance, limit=evidence_designs)

    out = Path(out_dir)
    (out / "model").mkdir(parents=True, exist_ok=True)
    view = _view(family_info=family_info, manifest=manifest, designs=designs, train_idx=train_idx,
                 hold_idx=hold_idx, locked_idx=locked_idx, history=history, held=held, model=model,
                 scales=torch.tensor(family.scales, dtype=torch.float32),
                 tolerance=tolerance)
    (out / "model" / "view.json").write_text(json.dumps(view), encoding="utf-8")
    config = {"dim": int(family_info["dim"]), "n_fields": len(family_info["field_names"]),
              "n_params": (len(family_info["operating_params"])
                           + len(family_info.get("geometry_features", {}))), "radii": list(radii), "n_freq": n_freq,
              "width": width, "code": code, "n_heads": n_heads, "backbone": backbone,
              "attn_heads": attn_heads, "attn_layers": attn_layers, "encoder": encoder}
    if backbone == "geotokens":
        config.update(smart_latent_tokens=smart_latent_tokens, smart_sample_points=smart_sample_points,
                      smart_surface=smart_surface)
    torch.save({"schema": CARD_SCHEMA, "config": config, "state_dict": model.state_dict()},
               out / "model" / "model.pt")
    repetitions = _replicates(family, train_designs, hold_designs, seed=int(seed),
                              epochs=epochs, lr=lr, batch_designs=batch_designs, device=str(dev),
                              count=int(replicates), config=config, first=held)
    card = {
        "schema": CARD_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        # qual código mediu isto. Sem o commit, um cartão de 2026 não se refaz em 2027 e ninguém sabe qual das duas
        # rodadas produziu o número -- o v2 já gravava, a produção não
        "commit": current_commit(),
        # o que gerou o número: sem isto, um modelo de 2026 não se reproduz em 2027 e ninguém sabe por quê. É o
        # mínimo que a pergunta "com o que isto foi medido?" exige — versão do Python, do torch, do acelerador.
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform(), "device": str(dev),
                        "accelerator": ("mps" if torch.backends.mps.is_available() else
                                        "cuda" if torch.cuda.is_available() else "cpu"),
                        "solvers": _solver_versions(), "argv": sys.argv[1:]},
        # o acervo foi escrito por um solver; este cartão, por outro? Não bloqueia — registra, porque um número que
        # saiu de um acervo reescrito por outra instalação não é o mesmo número, e quem lê tem de poder ver
        "solvers_match_dataset": _solvers_match(dataset_solvers, _solver_versions()),
        "family": family_info,
        "dataset": {"schema": manifest["schema"], "seed": manifest["seed"],
                    # a identidade do acervo: o SHA-256 do manifesto, que lista cada arquivo e o hash dele. Sem isto a
                    # rastreabilidade caía no pareamento por diretório (catalog.py), que é o mesmo que dizer
                    # "provavelmente este"
                    "id": dataset_id(Path(dataset_dir) / "manifest.json") if (Path(dataset_dir) / "manifest.json").exists()
                    else "",
                    "n_designs": manifest["n_designs"], "n_geometries": manifest["n_geometries"],
                    "conditions_per_geometry": manifest["conditions_per_geometry"],
                    # stage 1's second round, when there was one: which bodies were simulated because the model was
                    # unsure, and that they train only. A card without this key was fitted on the drawn space alone.
                    **({"refinement": manifest["refinement"],
                        "refined_geometries": manifest["refined_geometries"]}
                       if manifest.get("refinement") else {})},
        "split": {"policy": ("the published split of the dataset: a held-out body was held out before training"
                             if published is not None else
                             "random by geometry, fixed by the seed: a held-out body is never a training body"),
                  "seed": int(seed), "holdout_fraction": float(holdout_fraction),
                  "n_train_designs": len(train_designs), "n_holdout_designs": len(hold_designs),
                  "among_refined": sorted({manifest["designs"][i]["geometry_id"] for i in train_idx}
                                          & set(manifest.get("refined_geometries") or ())),
                  "n_train_geometries": len({manifest["designs"][i]["geometry_id"] for i in train_idx}),
                  "n_holdout_geometries": len({manifest["designs"][i]["geometry_id"] for i in hold_idx}),
                  # o teste travado é um subconjunto do held-out, separado por geometria: validação decide, teste
                  # confirma uma vez. Zero aqui quer dizer que o held-out inteiro é validação, e o cartão diz isso
                  "locked_fraction": float(locked_fraction), "n_locked_designs": len(locked_designs),
                  "locked_policy": ("a fraction of the held-out geometries is measured once and consults no decision"
                                    if locked_designs else
                                    "no locked split: the whole held-out is a validation set, and is read by the "
                                    "refinement round")},
        "model": {"class": "LargePhysicsModel", "config": config,
                  "parameters": sum(p.numel() for p in model.parameters()),
                  **({"operator": model._external_member.describe(),
                      "integration": "PhysicsNeMo surface operator with PINNeAPPle ensemble heads and OOD signature"}
                     if backbone.startswith("physicsnemo_") else {})},
        "training": {"epochs": epochs, "lr": lr, "seed": seed, "batch_designs": min(batch_designs, len(train_designs)),
                     "loss_first": history[0] if history else None, "loss_last": history[-1] if history else None,
                     "loss": loss, "weight_decay": float(weight_decay or 0.0), "encoder": encoder,
                     "seconds": round(seconds, 3), "device": str(dev)},
        "generalization": generalization,
        "held_out": {**{k: held[k] for k in ("relative_l2", "relative_l2_p90", "relative_l2_p90_shared_scale",
                                             "per_field_relative_l2", "absolute_error_p90", "max_abs_error",
                                             "constant_field_baseline_relative_l2", "n_designs", "n_points")},
                     "per_design": held["per_design"], "tolerance": tolerance, "within_tolerance": within,
                     "tolerance_scope": escopo,
                     # qual número respondeu pela tolerância, e o veredicto do outro — nunca implícito
                     "tolerance_basis": base_da_tolerancia,
                     "relative_l2_within_basis": medido_para_a_tolerancia,
                     "within_tolerance_aggregate": agregado_dentro},
        # um dataset gerado antes de o campo existir não o traz, e um manifesto antigo não pode impedir um reajuste:
        # a ausência significa "não declarado", que é o mesmo que a licença livre
        "publication": bloco_de_publicacao(bool((family_info.get("reference") or {}).get("non_commercial", False))),
        "ensemble_spread": held["spread"],
        "ood": ood,
        # o número que conta, e que nenhuma decisão leu; ausente quando não há split travado
        "locked_test": (None if locked is None else
                        {**{k: locked[k] for k in ("relative_l2", "relative_l2_p90", "relative_l2_p90_shared_scale",
                                                   "per_field_relative_l2", "absolute_error_p90", "max_abs_error",
                                                   "constant_field_baseline_relative_l2", "n_designs", "n_points")},
                         "tolerance": tolerance, "used_for_selection": False,
                         "note": "medido uma vez no fim; a rodada de refinamento e qualquer escolha desta campanha "
                                 "leem o held-out de validação, nunca este"}),
        "repetitions": repetitions,
        "evidence": evidence,
        "trust": {"decision": TRUST,
                  "measured_here": [
                      f"held-out relative L2 {held['relative_l2']:.4g} on {held['n_designs']} designs of "
                      f"{held['n_points']} points, tolerance {tolerance:g}" if held["relative_l2"] is not None
                      else "held-out error not computed",
                      *([f"the tolerance is claimed inside the training envelope: {escopo['relative_l2_inside']:.4g} "
                         f"on {escopo['n_inside']} of {escopo['n_inside'] + escopo['n_outside']} designs; the other "
                         f"{escopo['n_outside']} extrapolate and give {escopo['relative_l2_outside']:.4g}"]
                        if escopo and escopo["relative_l2_inside"] is not None else []),
                      f"constant-field baseline on the same designs: "
                      f"{held['constant_field_baseline_relative_l2']:.4g}"
                      if held["constant_field_baseline_relative_l2"] is not None else "baseline not computed",
                      f"OOD: {ood['probes_flagged']}/{ood['probes_total']} probes outside the family flagged, "
                      f"{ood['held_out_flagged']}/{len(ood['held_out'])} held-out designs flagged",
                      *([f"locked test: {locked['relative_l2']:.4g} on {locked['n_designs']} designs held apart "
                         f"from every decision"] if locked is not None and locked["relative_l2"] is not None else []),
                      *([f"seed spread: {repetitions['sd']:.4g} over {len(repetitions['seeds'])} seeds "
                         f"on the same split"] if repetitions else []),
                      *(["engineering metrics: " + ", ".join(f"{name} {values['error']:.3g} relative"
                                                              for name, values in evidence["engineering"].items())]
                        if evidence["engineering"] else []),
                  ],
                  "not_measured": [
                      f"the reference itself: {family_info['reference']['implements']} — "
                      f"{family_info['reference']['name']}, with the assumptions it lists",
                      "agreement with a solver or with measured data for any geometry of this family",
                      "whether the ensemble spread is calibrated: it is the spread between bootstrap heads",
                      "behaviour outside the declared geometry and operating bounds of the family",
                      *([f"the gate {name}: {entry['status']}" for name, entry in evidence["gates"].items()
                         if entry["status"] != "passed"]),
                  ]},
    }
    (out / "model" / "card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    # Separate advisory artifact: preserve the model card schema and decisions.
    # The stored training objective and final validation error are not a
    # comparable learning curve; an epoch continuation is not inferred.
    from pinneapple_veriphysics.remediation import advise, context_from_lpm_card
    advisor_context = context_from_lpm_card(card)
    advisory = advise({"decision": card["trust"]["decision"], "gates": evidence["gates"],
                       "field": ", ".join(family_info["field_names"]),
                       "case": family_info["name"]}, context=advisor_context)
    (out / "model" / "remediation.json").write_text(
        json.dumps(advisory.to_dict(), indent=2, allow_nan=False), encoding="utf-8")

    summary = {
        "family": family_info["name"], "field_names": family_info["field_names"], "architecture": backbone,
        "held_out_relative_l2": held["relative_l2"], "held_out_relative_l2_p90": held["relative_l2_p90"],
        "constant_field_baseline_relative_l2": held["constant_field_baseline_relative_l2"],
        "locked_test_relative_l2": (locked or {}).get("relative_l2"),
        "replicates_sd": (repetitions or {}).get("sd"),
        "engineering": {name: values["error"] for name, values in evidence["engineering"].items()},
        "gates": {name: entry["status"] for name, entry in evidence["gates"].items()},
        "ensemble_std_mean": held["spread"]["mean_std"],
        "ood_probes_flagged": f"{ood['probes_flagged']}/{ood['probes_total']}",
        "extrapolation_probes_flagged": f"{ood['extrapolation_probes_flagged']}/{ood['extrapolation_probes_total']}",
        "generalization": generalization,
        "within_tolerance": within, "seconds": round(seconds, 1), "device": str(dev),
        "model": str(out / "model" / "model.pt"), "card": str(out / "model" / "card.json"),
        "remediation": "model/remediation.json",
    }
    if verbose:
        print(json.dumps(summary, indent=2))
    return summary
