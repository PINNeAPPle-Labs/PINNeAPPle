"""Stage 3 of :mod:`pinneapple_neural.lpm_pipeline`: a design space on disk — one ``.npz`` per design, and a manifest that says where every field came from.

The pipeline reads a dataset four times over its life (to fit, to extend, to audit, to publish), so the file layout is
the contract: ``designs/<label>.npz`` holds the points, the normals, the query, the normalised operating point and the
target, and ``manifest.json`` holds what the set *is* — the family and its reference, the parameter bounds used for
normalisation, the seeds, the neighbourhood radii the local features were cached at, and the SHA-256 of every file.

:func:`extend_dataset` is the second round: the campaign fits on a low-discrepancy draw, asks the model where its
confidence is weakest, and writes the bodies it gets back into the same manifest marked as **refined** — one list of
what the model could have seen, and one place to record that a body was simulated for a reason.

Nothing here imports the family registry at module level: the registry and the drawing live in
:mod:`pinneapple_neural.lpm_pipeline`, which re-exports this module, and the two imports are lazy so neither one has to
be imported first.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ..lpm import Design
from .validity import DESIGN_GATE_SCHEMA

if TYPE_CHECKING:                                       # the annotations are strings; this is for the readers of them
    from ..lpm_pipeline import DesignSpec

#: the two schemas this module writes; re-exported by the pipeline so a caller has one place to import from.
#: ``DESIGN_GATE_SCHEMA`` is :mod:`pinneapple_neural.lpm_stages.validity`'s, re-exported here because it is the dataset
#: that records the verdict
DATASET_SCHEMA = "pinneapple.lpm.dataset/1"
PROGRESS_SCHEMA = "pinneapple.lpm.progress/1"

__all__ = ["DATASET_SCHEMA", "DESIGN_GATE_SCHEMA", "PROGRESS_SCHEMA", "extend_dataset", "generate_dataset",
           "load_dataset"]


# ---------------------------------------------------------------------------------------------------------- stage 3


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    """Write a progress file so a reader sees either the previous one or this one, never half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _progress(path: Path, *, kind: str, family: str, started_at: str, started: float, done: int, total: int,
              finished: bool = False, resumed_from: int = 0, **extra: Any) -> None:
    """One progress record: what this stage has finished, how fast, and how long it still needs.

    ``kind`` is ``dataset`` (done/total designs) or ``fit`` (done/total epochs); both carry the same ``done``,
    ``total``, ``per_s`` and ``eta_s`` so a reader renders the two stages with one shape.
    """
    elapsed = max(time.monotonic() - started, 1e-9)
    done_now = done - resumed_from              # a resumed fit starts part-way, so the rate is what *this* run did
    rate = done_now / elapsed if done_now else 0.0
    payload = {"schema": PROGRESS_SCHEMA, "kind": kind, "family": family,
               "started_at": started_at, "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
               "done": int(done), "total": int(total), "finished": bool(finished),
               "elapsed_s": round(elapsed, 1), "per_s": round(rate, 4),
               "eta_s": round((total - done) / rate, 1) if rate > 0 and total > done else 0.0}
    payload.update(extra)
    _write_progress(path, payload)


def _gate_of(exc: BaseException) -> str:
    """Qual portão recusou o projeto — a geometria que não é um corpo, o solver que não convergiu, ou a referência.

    A distinção é o que faz o ``failed`` do manifesto ser útil: "recusado pela geometria" pede um sampler melhor, e
    "não convergiu" pede um caso melhor. Somados no mesmo número, os dois escondem o problema que importa.
    """
    from .validity import GeometryRejected

    if isinstance(exc, GeometryRejected):
        return "geometry"
    if type(exc).__name__ == "CaseNotConverged":
        return "solver"
    return "reference"


def _write_design(family: Any, spec: Any, designs_dir: Path, radii: tuple[float, ...],
                  cache_local: bool, design: Design | None = None) -> tuple[dict[str, Any], int, int]:
    """Build one design, write it as an ``.npz``, and return its manifest record with the value and point counts."""
    from ..lpm_pipeline import build  # the second stage, which is where a design is made
    from .validity import require as require_design_gate

    design = build(family, spec) if design is None else design
    # o portão da geometria, antes de qualquer coisa ir para o disco: a nuvem (e a malha, quando a família escreve uma,
    # e a malha do solver, quando ele sabe dizê-lo) tem de ser um corpo. Ele recebe os pontos em metros — o `build`
    # normalizou pelo comprimento da família, então aqui eles voltam, e a ida e volta em float32 não move nenhum
    # limiar: as regras são de ordens de grandeza, não de dígitos
    gate = require_design_gate(family, spec, design.points.numpy() * float(family.characteristic_length_m),
                               design.normals.numpy())
    if cache_local:
        from ..lpm import multiscale_neighbourhood
        # once per design, at the moment the geometry is fixed: the fit reads these instead of rebuilding the
        # same distance matrices on every epoch (the geometry never changes during a fit)
        design.local = multiscale_neighbourhood(design.query, design.points, design.normals, radii)
    name = spec.label.replace(":", "_") + ".npz"
    path = designs_dir / name
    np.savez(path,
             points=design.points.numpy(), normals=design.normals.numpy(), query=design.query.numpy(),
             params=design.params.numpy(), target=design.target.numpy(),
             **({"local": design.local.numpy()} if design.local is not None else {}))
    record = {**spec.as_dict(), "file": f"designs/{name}", "sha256": _sha256(path),
              "n_points": int(design.points.shape[0]), "n_query_points": int(design.query.shape[0]),
              "n_fields": int(design.target.shape[1]),
              "design_gate": gate.get("metrics") or {}}
    if design.provenance is not None:
        record["provenance"] = json.loads(json.dumps(design.provenance, allow_nan=False))
    if gate.get("notes"):
        # o que o portão viu e não recusou: uma nuvem que é uma curva, normais nulas, pontos repetidos na costura. Vai
        # escrito porque um dataset cujo defeito conhecido está no manifesto é diferente de um que esconde o defeito
        record["gate_notes"] = list(gate["notes"])
    return record, int(design.target.numel()), int(design.points.shape[0])


def _solver_versions() -> dict[str, str]:
    """As versões dos solvers instalados, ou vazio numa família que não usa solver nenhum."""
    try:
        from ..lpm_families_solver import solver_versions

        return solver_versions()
    except Exception:                                          # noqa: BLE001 - sem solver instalado não há versão
        return {}


def generate_dataset(family: Any, out_dir: str | Path, *, n_geometries: int = 32,
                     conditions_per_geometry: int = 3, seed: int = 0, verbose: bool = False,
                     progress_every_s: float = 0.0, radii: tuple[float, ...] = (0.1, 0.4, 1.2),
                     cache_local: bool = True, specs: list[DesignSpec] | None = None,
                     case_builder=None, strict: bool = False) -> dict[str, Any]:
    """Run the family's reference on a drawn design space and write it as a dataset.

    The dataset is what the next stages read: one ``.npz`` per design (points, normals, query, params, target) and a
    ``manifest.json`` carrying the family, its reference, the parameter bounds, the seeds and the SHA-256 of every
    file — so a run can be reproduced and an artefact can be identified later.

    ``progress_every_s`` writes ``progress.json`` in ``out_dir`` at that interval — designs done, rate and the time
    still needed — which is the only thing on disk while a solver-backed family (the 3-D solids take seconds per
    design) is being built. ``0``, the default, writes nothing at all.

    ``specs`` replaces the drawn space with designs the caller already has, which is what the second round of a
    refinement needs (:func:`extend_dataset`); without it the space is :func:`draw`n from the family's own ranges.
    """
    out = Path(out_dir)
    designs_dir = out / "designs"
    designs_dir.mkdir(parents=True, exist_ok=True)
    # a second run into the same directory must leave the dataset it describes, not the union of both: the manifest
    # is rewritten every time, and a file it does not list is a leftover from a larger run
    for stale in designs_dir.glob("*.npz"):
        stale.unlink()
    started = time.monotonic()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    progress_path = out / "progress.json"
    if progress_every_s > 0:                            # never leave a previous run's record beside this one
        progress_path.unlink(missing_ok=True)
    last_progress = started
    if specs is None:
        from ..lpm_pipeline import draw  # stage 1, in the module that owns the family registry
        specs = draw(family, n_geometries, conditions_per_geometry, seed)
    specs = list(specs)
    records, fields_total, points_total = [], 0, 0
    failed: list[dict[str, str]] = []
    per_geometry: dict[int, int] = {}
    for position, spec in enumerate(specs, start=1):
        try:
            design = case_builder(spec) if case_builder is not None else None
            record, values, points = _write_design(family, spec, designs_dir, radii, cache_local, design)
        except Exception as exc:                       # noqa: BLE001
            if strict:
                raise
            # um projeto que a referência não resolve não derruba os outros 959: ele entra no manifesto como falha,
            # com a razão, e o dataset é o que sobrou — que é a verdade. Sem isso, uma família cujo solver reprova
            # 2% dos casos perde a campanha inteira (ou, pior, grava o campo reprovado)
            failed.append({"label": spec.label, "gate": _gate_of(exc), "reason": f"{exc.__class__.__name__}: {exc}"})
            if verbose:
                print(f"  {spec.label}: falhou ({failed[-1]['reason']})")
            continue
        records.append(record)
        fields_total += values
        points_total += points
        per_geometry[spec.geometry_id] = per_geometry.get(spec.geometry_id, 0) + 1
        if verbose:
            print(f"  {spec.label}: {record['n_points']} points, {record['n_fields']} fields")
        if progress_every_s > 0 and (time.monotonic() - last_progress >= progress_every_s or position == len(specs)):
            _progress(progress_path, kind="dataset", family=family.name, started_at=started_at, started=started,
                      done=position, total=len(specs), label=spec.label)
            last_progress = time.monotonic()
    manifest = {
        "schema": DATASET_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        # com que solver o acervo foi escrito: sem isto, um dataset de 2026 não se distingue de um reajuste feito
        # sobre outra instalação, e a assinatura do cache deixaria de proteger o que ela existe para proteger
        "environment": {"solvers": _solver_versions()},
        "family": family.describe(),
        "seed": int(seed),
        "n_geometries": len(per_geometry),
        "conditions_per_geometry": (next(iter(per_geometry.values())) if len(set(per_geometry.values())) == 1
                                    else None) if case_builder is not None else int(conditions_per_geometry),
        **({"conditions_by_geometry": per_geometry, "source": "custom field cases"} if case_builder is not None else {}),
        "n_designs": len(records),
        "n_failed": len(failed),
        "failed": failed,
        "design_gate": DESIGN_GATE_SCHEMA,
        "n_rejected_by_geometry": sum(1 for item in failed if item.get("gate") == "geometry"),
        "n_points": points_total,
        "n_values": fields_total,
        "seconds": round(time.monotonic() - started, 3),
        "designs": records,
        "local": {"radii": list(radii), "cached": bool(cache_local)},
        "note": ("Caller-supplied reference fields; cloud geometry checked, solver convergence and physical validity "
                 "are not established by this import. Group IDs identify physical bodies." if case_builder is not None else
                 "every field in this dataset was produced by the family's own reference (see "
                 "family.reference); no solver was run unless that reference says implements=solver. Every design "
                 "passed the geometry gate first (design_gate: the point cloud, the family's mesh when it writes one, "
                 "and the solver's own mesh verdict); a design a gate refused is listed in `failed` with the gate that "
                 "refused it and the reason, and is not in the dataset"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if progress_every_s > 0:
        _progress(progress_path, kind="dataset", family=family.name, started_at=started_at, started=started,
                  done=len(records), total=len(records), finished=True)
    return manifest


def generate_custom_dataset(problem, out_dir, *, cases=None, simulate=None, n_geometries=32,
                            conditions_per_geometry=3, seed=0, **options):
    """Import cases or call a simulator for each sampled design, using the native dataset format.

    Input failures are fatal (no complete manifest is emitted); users can inspect/retry their solver
    externally. Group identity across different meshes is the caller's responsibility; identical
    point clouds with conflicting IDs or inconsistent geometry parameters are rejected.
    """
    from ..lpm_pipeline import CaseData, DesignSpec, draw

    if (cases is None) == (simulate is None):
        raise ValueError("Provide exactly one of cases= or simulate=")
    root = Path(out_dir)
    if (root / "manifest.json").exists():
        raise FileExistsError("Dataset manifest already exists")
    supplied = {}
    if cases is not None:
        specs = []
        for i, case in enumerate(cases):
            if not isinstance(case, CaseData):
                raise TypeError("cases= must contain pp.lpm.case() objects")
            spec = case.spec
            # Internal labels are stable and safe as filenames, regardless of external case IDs.
            safe = DesignSpec(dict(spec.geometry), dict(spec.operating), spec.geometry_id, f"custom-{i:07d}")
            specs.append(safe)
            supplied[safe.label] = case
    else:
        if not callable(simulate):
            raise TypeError("simulate= must be callable")
        specs = draw(problem, n_geometries, conditions_per_geometry, seed)
        # User names may contain path separators. Do not use them as filenames.
        specs = [DesignSpec(s.geometry, s.operating, s.geometry_id, f"custom-{i:07d}") for i, s in enumerate(specs)]
    if any(type(s.geometry_id) is not int or s.geometry_id < 0 for s in specs):
        raise ValueError("Custom geometry_id must be a nonnegative integer")
    if len({s.geometry_id for s in specs}) < 2:
        raise ValueError("At least two distinct geometry groups are required for a held-out split")
    groups, clouds = {}, {}
    for spec in specs:
        problem.validate_parameters(spec)
        if groups.setdefault(spec.geometry_id, spec.geometry) != spec.geometry:
            raise ValueError("One geometry_id cannot have inconsistent geometry parameters")
    def build_case(spec):
        case = supplied[spec.label] if cases is not None else simulate(spec)
        if not isinstance(case, CaseData):
            raise TypeError("simulate(spec) must return a pp.lpm.case() object")
        if (case.spec.geometry_id != spec.geometry_id or case.spec.geometry != spec.geometry or
                case.spec.operating != spec.operating):
            raise ValueError("The simulator changed the requested DesignSpec")
        if case.spec.split:
            raise ValueError("Custom imports use the native geometry split, not case-level split markers")
        design = case.design(problem)
        points = np.unique(design.points.numpy(), axis=0)
        # Normalize signed zero as well as row order before hashing an exact represented cloud.
        points[points == 0] = 0
        digest = hashlib.sha256(points.tobytes()).hexdigest()
        if clouds.setdefault(digest, spec.geometry_id) != spec.geometry_id:
            raise ValueError("Identical point clouds must share the same geometry_id")
        return design
    return generate_dataset(problem, root, specs=specs, n_geometries=n_geometries,
                            conditions_per_geometry=conditions_per_geometry, seed=seed,
                            case_builder=build_case, strict=True, **options)


def extend_dataset(family: Any, dataset_dir: str | Path, specs: list[Any], *,
                   radii: tuple[float, ...] | None = None, cache_local: bool = True,
                   refinement: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add designs to a dataset already on disk, and mark the geometries they introduce as **refined**.

    This is the second half of stage 1: the campaign fits on a low-discrepancy draw, asks the model where its
    confidence is weakest, and comes back with a handful of bodies to simulate
    (:func:`~pinneapple_neural.lpm_stages.space.refine`). Writing them into the existing dataset rather than a second
    one keeps one manifest — one list of what the model could have seen — and keeps the split's meaning.

    ``refinement`` is the round that produced them (round number, the scores it was chosen from, the threshold). It
    goes into the manifest, and every geometry id the round introduces goes into ``refined_geometries``, which is what
    :func:`_split_by_geometry` reads to keep them out of the held-out set: a body was chosen *because* the model was
    unsure about it, so scoring the model on it would report the choice rather than the model.

    A design already in the dataset (same label) is skipped rather than written twice.
    """
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{root} has no manifest.json: extend a dataset that generate_dataset wrote")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    designs_dir = root / "designs"
    designs_dir.mkdir(parents=True, exist_ok=True)
    cached = tuple((manifest.get("local") or {}).get("radii") or ())
    radii = tuple(radii or cached or (0.1, 0.4, 0.9))
    if cached and tuple(radii) != cached:
        raise ValueError(f"{root} caches its neighbourhood features for radii {cached}; extending it with {radii} "
                         f"would leave two kinds of design in one manifest")

    seen = {record["label"] for record in manifest["designs"]}
    added, skipped, values_total, points_total = [], [], 0, 0
    for spec in specs:
        if spec.label in seen:
            skipped.append(spec.label)
            continue
        record, values, points = _write_design(family, spec, designs_dir, radii, cache_local)
        added.append(record)
        values_total += values
        points_total += points
        seen.add(spec.label)
    if not added:
        return manifest

    rounds = list(manifest.get("refinement") or [])
    if refinement:
        rounds.append({**refinement, "designs": [r["label"] for r in added],
                       "geometry_ids": sorted({r["geometry_id"] for r in added})})
    written = {record["label"] for record in added}
    refined = sorted(set(manifest.get("refined_geometries") or ()) |
                     {spec.geometry_id for spec in specs if spec.label in written})
    geometries = {r["geometry_id"] for r in manifest["designs"]} | {r["geometry_id"] for r in added}
    manifest |= {
        "extended_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_geometries": len(geometries),
        "n_designs": len(manifest["designs"]) + len(added),
        "n_points": int(manifest.get("n_points") or 0) + points_total,
        "n_values": int(manifest.get("n_values") or 0) + values_total,
        "designs": list(manifest["designs"]) + added,
        "refined_geometries": refined,
        "refinement": rounds,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_dataset(dataset_dir: str | Path) -> tuple[list[Design], dict[str, Any]]:
    """Read a dataset written by :func:`generate_dataset` back into :class:`~.lpm.Design` objects."""
    root = Path(dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    designs = []
    for record in manifest["designs"]:
        path = root / record["file"]
        if manifest["family"].get("kind") == "custom":
            if not path.resolve().is_relative_to(root.resolve()) or _sha256(path) != record["sha256"]:
                raise ValueError(f"Custom LPM case failed dataset integrity check: {record['label']}")
        with np.load(path) as data:
            designs.append(Design(
                points=torch.tensor(data["points"], dtype=torch.float32),
                normals=torch.tensor(data["normals"], dtype=torch.float32),
                query=torch.tensor(data["query"], dtype=torch.float32),
                params=torch.tensor(data["params"], dtype=torch.float32),
                target=torch.tensor(data["target"], dtype=torch.float32),
                local=torch.tensor(data["local"], dtype=torch.float32) if "local" in data else None,
            ))
    return designs, manifest
