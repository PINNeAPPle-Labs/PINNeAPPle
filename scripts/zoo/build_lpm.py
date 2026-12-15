"""Bundle a fitted Large Physics Model (an LPM design space) into the zoo: weights, a card and a held-out sample.

    python scripts/zoo/build_lpm.py --campaign ~/lpm-campaign                 # every family with a fitted model
    python scripts/zoo/build_lpm.py --campaign ~/lpm-campaign --only pp_nozzle
    python scripts/zoo/build_lpm.py --campaign ~/lpm-campaign --sample 40     # designs in the bundled held-out sample

The campaign (``python -m benchmarks.lpm_campaign --out ~/lpm-campaign``) writes, per family, ``model/model.pt`` (the
weights, the config and the training geometry codes) and ``model/card.json`` (``pinneapple.lpm.family_card/1``: the
split, the held-out report, the ensemble spread, the OOD probes, the gates and the verdict). Neither is small enough to
read as documentation and neither is loadable by anyone who did not run the campaign, which is why they are copied in
here as a release: a plain ``state_dict``, a ``config.json`` and a zoo ``ModelCard`` whose metrics this script
**recomputes** with the zoo's own ``evaluate``.

What is copied, and what is recomputed
--------------------------------------
* the weights (``state_dict``, ``weights_only=True``-loadable), the architecture config and the family's bounds: copied
  from the campaign, because retraining them here would produce a different model than the one the campaign audited;
* the held-out **sample** (``--sample`` designs, default 25): copied from the campaign's dataset, so the reference the
  zoo evaluates against is the one the family generated, not a re-derivation of it;
* every metric in the card: **recomputed** by ``model.evaluate_splits`` on that sample. The full held-out numbers the
  campaign published travel beside them under ``campaign/``, with the count of designs each was measured on, so the
  two can never be confused for one another;
* the trust report: the zoo's ``validate`` on the stored sample (accuracy gate + the family's identity checks).

A family whose gate the campaign marked failed still ships -- in the ``experimental`` tier, which the catalog records
with the reason and the card prints verbatim. What never happens is a failed gate being written as a passed one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pinneapple_hub.model_card import ModelCard  # noqa: E402
from pinneapple_hub.zoo import _artifacts as art  # noqa: E402
from pinneapple_hub.zoo._catalog import LPM_GROUPS, hf_repo  # noqa: E402
from pinneapple_hub.zoo._lpm import LPMFamilyModel  # noqa: E402

VERSION = "1.0.0"
TIER = "experimental"


def _file(path: Path) -> dict:
    return {"sha256": art.sha256_file(path), "size": path.stat().st_size,
            "bundled": str(path.relative_to(art.ASSETS)).replace("\\", "/")}


def _version() -> str:
    import re
    return re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "src/pinneapple/__init__.py").read_text()).group(1)


def _input_names(family_card: dict) -> list[str]:
    fam = family_card["family"]
    return [*fam["geometry_params"], *fam["operating_params"], *fam.get("geometry_features", {})]


def _sample_designs(manifest: dict, sample: int, seed: int = 0) -> list[dict]:
    """``sample`` held-out designs, drawn once and in a fixed order (sorted by label, then a seeded permutation)."""
    held = sorted((d for d in manifest["designs"] if d.get("split") == "test"), key=lambda d: d["label"])
    if not held:
        raise SystemExit("no held-out designs in this dataset: nothing to evaluate against")
    if sample >= len(held):
        return held
    order = np.random.default_rng(seed).permutation(len(held))
    return [held[i] for i in sorted(order[:sample])]


def _write_sample(dataset: Path, designs: list[dict], root: Path, names: list[str]) -> dict:
    """The bundled held-out sample: parameters, flat points and flat targets with the offsets that split them.

    A family whose bodies carry different numbers of surface points (``pp_fin`` runs 47 to 71) cannot store its sample
    as a rectangular array without a padding the reference never had, so the fields are flattened with offsets.
    """
    params, conditioning, points, normals, target, local = [], [], [], [], [], []
    for record in designs:
        with np.load(root / record["file"], allow_pickle=False) as z:
            params.append([*(record["geometry"][k] for k in names if k in record["geometry"]),
                           *(record["operating"][k] for k in names if k in record["operating"])])
            # the conditioning vector the model was fitted on, min-maxed by the family: it is NOT the physical row
            # above, and feeding one for the other changes the model's input width and its answer
            conditioning.append(z["params"].astype(np.float32))
            points.append(z["points"].astype(np.float32))
            normals.append(z["normals"].astype(np.float32))
            target.append(z["target"].astype(np.float32))
            if "local" not in z:
                raise SystemExit(f"{record['label']}: the design carries no cached neighbourhood features, so the "
                                 f"model cannot be evaluated without recomputing them (--local)")
            local.append(z["local"].astype(np.float32))
    offsets = np.cumsum([0, *(len(p) for p in points)]).astype(np.int64)
    dataset.mkdir(parents=True, exist_ok=True)
    # every array carries its split in the key: that is the layout pp.datasets.load reads (``<split>__<column>``)
    arrays = {"params": np.asarray(params, dtype=np.float64),
              "conditioning": np.asarray(conditioning, dtype=np.float32),
              "points": np.concatenate(points, 0), "normals": np.concatenate(normals, 0),
              "target": np.concatenate(target, 0), "local": np.concatenate(local, 0), "offsets": offsets}
    np.savez_compressed(dataset / "data.npz", **{f"heldout__{k}": v for k, v in arrays.items()})
    return {"n_designs": len(designs), "n_points": int(offsets[-1]), "n_parameters": len(names),
            "n_neighbourhood_features": int(local[0].shape[1]),
            "dtypes": {k: f"{v.dtype}" + ("" if v.ndim == 1 else "[" + ", ".join(str(n) for n in v.shape[1:]) + "]")
                       for k, v in arrays.items()}}


def _solver(family_card: dict) -> str:
    """The name :mod:`pinneapple_data.provenance` records for what produced the field.

    A family whose reference is closed form says so; one whose reference is a solver names it, because the provenance
    rule asks a mesh-based solver for the mesh and the honest answer differs between the two."""
    ref = family_card["family"]["reference"]
    text = f"{ref.get('name', '')} {ref.get('citation', '')}".lower()
    if ref.get("implements") != "solver":
        return "closed-form"
    for token, name in (("openfoam", "openfoam"), ("opm", "opm-flow"), ("shift", "shift-wing"),
                        ("calculix", "calculix"), ("fenics", "fenics"), ("su2", "su2")):
        if token in text:
            return name
    return "solver"


def _card(name: str, family_card: dict, names: list[str], sample_info: dict, campaign: Path,
          data_hash: str = "") -> ModelCard:
    fam, held = family_card["family"], family_card["held_out"]
    gates = (family_card.get("evidence") or {}).get("gates") or {}
    failed = [k for k, v in gates.items() if v.get("status") == "failed"]
    bounds = {**fam["geometry_params"], **fam["operating_params"], **fam.get("geometry_features", {})}
    limitations = [
        *(f"gate {k}: failed -- {gates[k].get('detail', '')}" for k in failed),
        *((family_card.get("trust") or {}).get("not_measured") or []),
        f"the metrics shipped with this release are recomputed on a {sample_info['n_designs']}-design sample of the "
        f"held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 "
        f"({held['n_designs']} designs)",
    ]
    return ModelCard(
        name=name,
        description=(f"{fam['title']}. A Large Physics Model over the design space: the geometry and the operating "
                     f"point in, the field on the body's surface out ({', '.join(fam['field_names'])} on "
                     f"{sample_info['n_points'] // max(sample_info['n_designs'], 1)} to "
                     f"{sample_info['n_points'] // max(sample_info['n_designs'], 1)} points per design). Domain: "
                     f"{fam['domain']}."),
        task=fam["title"],
        version=VERSION,
        inputs=[{"name": k, "unit": "-", "description": "design parameter of the family (bounds in validity_range)"}
                for k in names],
        outputs=[{"name": f, "unit": u, "description": "the family's reference field on the body's surface points"}
                 for f, u in zip(fam["field_names"], fam["field_units"], strict=True)],
        validity_range={**bounds, "regime": (family_card.get("family") or {}).get("regime")
                        or "inside the family's declared geometry and operating bounds"},
        known_limitations=limitations,
        architecture="LargePhysicsModel",
        architecture_config=family_card["model"]["config"],
        equations=[],                                              # filled below from the family, when it declares any
        domain_bounds={k: list(v) for k, v in bounds.items()},
        training_config=family_card.get("training") or {},
        data_lineage={"family": fam["name"], "dataset": f"{name}_heldout",
                      "campaign": str(campaign), "split": family_card.get("split") or {},
                      "full_dataset": family_card.get("dataset") or {},
                      "sample": sample_info},
        cost={"trainable_parameters": family_card["model"].get("parameters"),
              "train_seconds": (family_card.get("training") or {}).get("seconds"),
              "device": (family_card.get("training") or {}).get("device")},
        reference_source=(f"{fam['reference']['name']} -- {fam['reference'].get('citation', '')}. "
                          f"Assumptions: {'; '.join(fam['reference'].get('assumptions') or [])}"),
        citation=fam["reference"].get("citation", ""),
        provenance=_provenance(family_card, data_hash),
        license="apache-2.0",
        tags=[TIER, "LPM", fam["domain"].split("/")[0].strip()],
        pinneapple_version=_version(),
    )


def build_family(name: str, campaign: Path, sample: int, manifest_path: Path) -> dict:
    run = campaign / name
    payload = torch.load(run / "model" / "model.pt", map_location="cpu", weights_only=False)
    family_card = json.loads((run / "model" / "card.json").read_text())
    dataset_manifest = json.loads((run / "dataset" / "manifest.json").read_text())
    names = _input_names(family_card)
    model_name, dataset_name = f"lpm_{name.removeprefix('pp_')}", f"lpm_{name.removeprefix('pp_')}_heldout"

    designs = _sample_designs(dataset_manifest, sample)
    info = _write_sample(art.ASSETS / "datasets" / dataset_name, designs, run / "dataset", names)
    print(f"  sample: {info['n_designs']} designs, {info['n_points']} points", flush=True)

    ds_man = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}, "datasets": {}}
    ds_man.setdefault("datasets", {})[dataset_name] = {
        "version": VERSION, "revision": f"v{VERSION}", "hf_repo": hf_repo("d", dataset_name), "repo_type": "dataset",
        "title": f"Held-out sample of {family_card['family']['title']}",
        "description": (f"{info['n_designs']} held-out designs of the {name} design space, as the campaign wrote them: "
                        f"the parameters, the surface points and the family's reference field."),
        "license": "apache-2.0", "source": f"LPM campaign ({campaign})", "tags": ["LPM", "held-out"],
        "verification": f"generated by the family's own reference: {family_card['family']['reference']['name']}",
        "citation": family_card["family"]["reference"].get("citation", ""),
        "tabular": False, "splits": {"heldout": {"n": info["n_designs"], "description": "designs of bodies no training design touched"}},
        "columns": {
            "params": {"unit": "-", "dtype": info["dtypes"]["params"],
                       "description": "the design's parameters, in this order: " + ", ".join(names)},
            "conditioning": {"unit": "-", "dtype": info["dtypes"]["conditioning"],
                             "description": "the model's min-maxed conditioning vector of the design -- NOT the "
                                            "physical row above"},
            "points": {"unit": "-", "dtype": info["dtypes"]["points"],
                       "description": "surface points, divided by the family's length"},
            "normals": {"unit": "-", "dtype": info["dtypes"]["normals"],
                        "description": "outward unit normals at those points"},
            "target": {"unit": "-", "dtype": info["dtypes"]["target"],
                       "description": "reference field (one column per field), divided by the family's field scales"},
            "local": {"unit": "-", "dtype": info["dtypes"]["local"],
                      "description": "the design's cached multiscale neighbourhood features"},
            "offsets": {"unit": "-", "dtype": info["dtypes"]["offsets"],
                        "description": "start row of each design in points/target/local"},
        },
        "files": {"data.npz": _file(art.ASSETS / "datasets" / dataset_name / "data.npz")},
    }
    _write_manifest(manifest_path, ds_man)

    d = art.ASSETS / "models" / model_name
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v for k, v in payload["state_dict"].items()}
    torch.save({k: v.detach().cpu().clone() for k, v in state.items()}, d / "weights.pt")
    config = {"adapter": "lpm_family", "family": name, "model": payload["config"]}
    (d / "config.json").write_text(json.dumps(config, indent=1) + "\n")

    sample_npz = art.ASSETS / "datasets" / dataset_name / "data.npz"
    card = _card(model_name, family_card, names, info, campaign, data_hash=art.sha256_file(sample_npz))
    from pinneapple_neural.lpm_equations import EQUATIONS
    card.equations = list(EQUATIONS.get(name, ()))
    spec = {"version": VERSION, "adapter": "lpm_family",
            "group": LPM_GROUPS.get(name, family_card["family"]["domain"].split("/")[0].strip()),
            "tier": TIER, "dataset": dataset_name, "task": card.task, "tags": card.tags,
            "guard_metrics": ["heldout/relative_l2"],
            "acceptance": {},                                  # filled below from the family the code ships today
            "card_tolerance": 1e-6}
    model = LPMFamilyModel(model_name, card, config, torch.load(d / "weights.pt", weights_only=True), spec)
    # the family's tolerance is read from the code, not from the campaign card: the card is a snapshot, and the
    # tolerance has been revised since (docs/campaign/modelos-verificados.md, pp_airfoil 0.05 -> 0.13 on 02/12/2026)
    spec["acceptance"] = {"heldout/relative_l2": float(model.family.tolerance) * 1.05}
    spec["family_tolerance"] = float(model.family.tolerance)
    metrics = model.evaluate_splits(("heldout",))
    held = family_card["held_out"]
    metrics.update({"campaign/held_out_relative_l2": held["relative_l2"],
                    "campaign/held_out_relative_l2_p90": held["relative_l2_p90"],
                    "campaign/constant_field_baseline_relative_l2": held["constant_field_baseline_relative_l2"],
                    "campaign/n_designs": float(held["n_designs"])})
    card.validation_metrics = metrics
    from pinneapple_hub import zoo
    report = zoo.validate(model)
    card.attach_trust_report(report)
    if report.decisao != "APPROVED":
        # the release is in the experimental tier on purpose: the measured number and the verdict travel together and
        # the override records who published it and why, which is the mechanism the card already has for this
        card.override_trust(
            f"experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with "
            f"the family's own verdict {report.decisao} and the measured held-out error on the card; not a verified "
            f"model and not to be used as one without independent review",
            by="scripts/zoo/build_lpm.py")
    print(f"  zoo decision {report.decisao}; sample relative L2 {metrics['heldout/relative_l2']:.4f} "
          f"(campaign {held['relative_l2']:.4f} on {held['n_designs']})", flush=True)
    card.save(str(d / "model_card.json"))

    entry = {**spec, "revision": f"v{VERSION}", "hf_repo": hf_repo("m", model_name), "repo_type": "model",
             "files": {f: _file(d / f) for f in ("weights.pt", "config.json", "model_card.json")},
             "trust_decision": report.decisao, "published": False,
             "tier_reason": ("the family's own verdict is not_verified_until_independent_review: no measurement or "
                             "solver outside this repository has been compared with it yet")}
    ds_man.setdefault("models", {})[model_name] = entry
    _write_manifest(manifest_path, ds_man)
    return entry


def _provenance(family_card: dict, data_hash: str) -> dict:
    """What produced these numbers, which code, which seed and which bytes -- the record the card has to carry."""
    from pinneapple_data.provenance import git_commit, solver_uses_a_mesh
    solver = _solver(family_card)
    record = {"solver": solver, "library_version": _version(),
              "seed": int((family_card.get("dataset") or {}).get("seed", 0) or 0),
              "data_hash": data_hash if str(data_hash).startswith("sha256:") else f"sha256:{data_hash}",
              "commit": git_commit(str(ROOT))}
    if solver_uses_a_mesh(solver):
        record["mesh"] = {"note": "the mesh belongs to the reference's own case; the cell count and the mesh hash are "
                                  "recorded by the campaign that produced this dataset, not shipped with the model"}
    return record


def _acceptance(family_card: dict) -> float:
    """The zoo's acceptance limit for the sample metric: the family's tolerance, widened for the sample's own noise.

    The sample is smaller than the campaign's held-out set, so its grouped error moves by a few percent from run to
    run: the limit is the tolerance the family asks for times the 5 % slack the repository already uses on the
    ``pp_car`` family, never a number chosen to make this release pass.
    """
    return float(family_card["family"]["tolerance"]) * 1.05


def _write_manifest(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")


def _families_with_models(campaign: Path) -> list[str]:
    return sorted(p.parent.parent.name for p in campaign.glob("pp_*/model/card.json"))


def main(campaign: Path, only: list[str] | None, sample: int) -> None:
    names = only or _families_with_models(campaign)
    manifest_path = art.MANIFEST
    for name in names:
        print(f"{name} ...", flush=True)
        build_family(name, campaign, sample, manifest_path)
    man = json.loads(manifest_path.read_text())
    total = sum(f["size"] for k in ("models", "datasets") for e in man[k].values()
                for f in e["files"].values() if f.get("bundled"))
    print(f"done: {len(names)} families, {total / 1e6:.1f} MB bundled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, default=Path.home() / "lpm-campaign")
    ap.add_argument("--only", nargs="+", default=None, help="family names (pp_nozzle, ...)")
    ap.add_argument("--sample", type=int, default=150,
                    help="held-out designs bundled for evaluate (default 150, capped by the held-out set)")
    a = ap.parse_args()
    main(a.campaign, a.only, a.sample)
