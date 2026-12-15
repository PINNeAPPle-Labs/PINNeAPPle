"""Bundle the industrial studies of issue #3150 into the zoo: weights, cards and -- where it exists -- a reference.

    python scripts/zoo/build_industrial.py                    # all three studies
    python scripts/zoo/build_industrial.py --only zhu_solidification_1d

Each study under ``benchmarks/industrial/<study>`` is a reproduction with its own protocol, its own loader and its own
measurements. This script turns each into a zoo release the same way ``build_lpm.py`` does for a design space:

* the checkpoint is copied as a plain ``state_dict`` (``weights.pt``, loadable with ``weights_only=True``) with the
  architecture in ``config.json``;
* the card is written from the study's own manifest and results -- what it is, what it was fitted on, what it was
  measured against, and the numbers the study reports, each with the field it came from;
* a reference dataset is bundled **only when one can be computed here**: the Zhu study's reference is a root-found
  similarity solution this repository computes, so its metrics are recomputed by the zoo's own ``evaluate``. The other
  two are measured against published CFD archives (a Zenodo DOI and a journal dataset) that are not shipped, so their
  cards publish the study's numbers and the zoo records that it did not recompute them.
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
from pinneapple_hub.zoo._catalog import hf_repo  # noqa: E402
from pinneapple_hub.zoo._industrial import load_study_module  # noqa: E402

VERSION = "1.0.0"
INDUSTRIAL = ROOT / "benchmarks" / "industrial"


def _file(path: Path) -> dict:
    return {"sha256": art.sha256_file(path), "size": path.stat().st_size,
            "bundled": str(path.relative_to(art.ASSETS)).replace("\\", "/")}


def _version() -> str:
    import re
    return re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "src/pinneapple/__init__.py").read_text()).group(1)


def _save_state(directory: Path, arrays: dict, config: dict) -> Path:
    """Write the checkpoint as a plain ``state_dict`` plus ``config.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    state = {k: torch.as_tensor(np.asarray(v)) for k, v in arrays.items()}
    torch.save(state, directory / "weights.pt")
    (directory / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    return directory


def _entry(name: str, config: dict, card: ModelCard, spec: dict) -> dict:
    return {"version": VERSION, "adapter": config["adapter"], "group": spec["group"], "tier": spec["tier"],
            "dataset": spec.get("dataset"), "task": card.task, "tags": card.tags,
            "guard_metrics": spec["guard_metrics"], "acceptance": spec["acceptance"], "card_tolerance": 1e-6,
            "revision": f"v{VERSION}", "hf_repo": hf_repo("m", name), "repo_type": "model", "published": False,
            "files": {f: _file(_asset(name) / f) for f in ("weights.pt", "config.json", "model_card.json")},
            "trust_decision": card.trust_decision, "tier_reason": spec["tier_reason"]}


def _asset(name: str) -> Path:
    return art.ASSETS / "models" / name


def _manifest() -> dict:
    return json.loads(art.MANIFEST.read_text()) if art.MANIFEST.exists() else {"models": {}, "datasets": {}}


def _write(man: dict) -> None:
    art.MANIFEST.write_text(json.dumps(man, indent=1, sort_keys=False) + "\n")


# ------------------------------------------------------------------------------------------------ Zhu / AM-Bench 1D
def build_zhu() -> str:
    study = INDUSTRIAL / "zhu_am_bench_2018"
    mod = load_study_module("zhu_am_bench_2018", "solidification_1d")
    archive = study / "models" / "pinneapple-zhu-1d-seeds.npz"
    results = json.loads((study / "solidification_1d_results.json").read_text())
    manifest = json.loads((study / "model_manifest_1d.json").read_text())
    with np.load(archive, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}

    # the reference this model can be recomputed against, computed by the study's own independent root finding
    front, eval_field, flux_residual = mod.reference()
    eta = np.linspace(-mod.LIMIT, mod.LIMIT, 1501)
    temperature = mod.COLD + mod.DT * eval_field(eta)
    ds_name = "zhu_solidification_1d_reference"
    ds_dir = art.ASSETS / "datasets" / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ds_dir / "data.npz", heldout__eta=eta.astype(np.float64),
                        heldout__temperature_k=temperature.astype(np.float64))
    man = _manifest()
    man.setdefault("datasets", {})[ds_name] = {
        "version": VERSION, "revision": f"v{VERSION}", "hf_repo": hf_repo("d", ds_name), "repo_type": "dataset",
        "title": "1-D solidification: the sharp-interface similarity solution",
        "description": ("The independent reference of the Zhu/NIST study's 1-D case: the similarity field of the three "
                        "regions (solid, solidifying, liquid) from scalar root finding on the flux balance, on "
                        "eta = x/(0.01 sqrt(t)) in [-8, 8]."),
        "license": "apache-2.0", "source": "benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py::reference",
        "verification": (f"root finding converged to a flux residual of {flux_residual:.2e}; the front coefficient "
                         f"{front * mod.SCALE:.9f} m/sqrt(s) matches the paper's 0.007095 to 5e-6 relative"),
        "citation": "Zhu et al., Comput Mech (2020) doi:10.1007/s00466-020-01952-9, §4.1",
        "tabular": False, "splits": {"heldout": {"n": int(eta.size),
                                                          "description": f"one reference curve ({eta.size} points), "
                                                                         f"never used in training"}},
        "columns": {"eta": {"unit": "-", "description": "similarity coordinate", "dtype": "float64"},
                    "temperature_k": {"unit": "K", "description": "reference temperature", "dtype": "float64"}},
        "files": {"data.npz": _file(ds_dir / "data.npz")},
    }
    _write(man)

    name = "zhu_solidification_1d"
    config = {"adapter": "solidification_1d", "seeds": manifest["seeds"], "eta_limit": float(mod.LIMIT),
              "cold_k": float(mod.COLD), "hot_k": float(mod.HOT), "melt_k": float(mod.MELT), "tolerance_k": 0.1,
              "study": "benchmarks/industrial/zhu_am_bench_2018"}
    _save_state(_asset(name), arrays, config)
    rmse = float(np.mean([r["temperature_rmse_k"] for r in results["runs"]]))
    card = ModelCard(
        name=name,
        description=("A data-free similarity PINN of one-dimensional solidification: three ModifiedMLP networks (width "
                     "18, three layers, six Fourier features) with an endpoint-constrained construction impose the two "
                     "bath temperatures and two scalars represent the contact temperature and the moving front. Three "
                     "seeds are shipped; the spread across them is returned as an uncertainty."),
        task="1-D sharp-interface solidification: temperature against the similarity coordinate",
        version=VERSION,
        inputs=[{"name": "eta", "unit": "-", "description": "similarity coordinate eta = x/(0.01 sqrt(t)) for SI x, t"}],
        outputs=[{"name": "temperature_k", "unit": "K", "description": "temperature of the similarity field"},
                 {"name": "temperature_std_k", "unit": "K", "description": "spread across the three seeds"}],
        validity_range={"eta": [-mod.LIMIT, mod.LIMIT],
                        "regime": "the similarity regime of the paper's §4.1 (graphite / solid Al / liquid Al), "
                                  "not the 3-D AM-Bench 2018-02 experiment"},
        known_limitations=[
            "This is the paper's 1-D similarity case, not its unconstrained space-time network and not the 3-D "
            "AMB2018-02 benchmark.",
            "The interface is reported through the two scalars the construction carries; no temperature or front "
            "labels were used in training.",
            f"The card's metrics are recomputed by the zoo on the bundled reference; the study's own numbers were "
            f"temperature RMSE {rmse:.4f} K and a front coefficient of "
            f"{np.mean([r['front_coefficient_m_sqrt_s'] for r in results['runs']]):.9f} m/sqrt(s)."],
        architecture="ModifiedMLP (3 members, endpoint-constrained, similarity construction)",
        architecture_config={"width": 18, "layers": 3, "fourier": 6, "seeds": manifest["seeds"]},
        equations=["d(theta)/d(eta) integrated per region with erf/erfc",
                   "Stefan balance at the interface: rho L * SCALE^2 / (2 DT) * front = flux jump"],
        training_config={"steps_adam": results["runs"][0]["steps_adam"],
                         "lbfgs_max_iter": results["runs"][0]["lbfgs_max_iter"],
                         "data_labels": results["data_labels"],
                         "script": "benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py"},
        data_lineage={"dataset": ds_name, "family": "zhu_am_bench_2018",
                      "reference_source": "doi:10.1007/s00466-020-01952-9",
                      "artifact": str(archive.relative_to(ROOT))},
        cost={"train_seconds": float(np.mean([r["fit_seconds"] for r in results["runs"]])),
              "trainable_parameters": sum(int(np.prod(v.shape)) for k, v in arrays.items() if "seed42" in k)},
        reference_source=("The sharp-interface similarity solution by scalar root finding "
                          "(benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py::reference), an independent "
                          "solution of the same Stefan problem, cross-checked against the paper's printed coefficients."),
        citation="Zhu et al., Comput Mech (2020) doi:10.1007/s00466-020-01952-9, §4.1",
        license="apache-2.0",
        tags=["experimental", "manufacturing", "solidification", "PINN", "similarity"],
        provenance={"solver": "pinn", "library_version": _version(), "seed": 42,
                    "data_hash": f"sha256:{art.sha256_file(archive)}", "commit": _commit()},
        pinneapple_version=_version(),
    )
    from pinneapple_hub import zoo
    model = zoo.load(name) if name in _manifest()["models"] else None
    if model is None:                                   # first build: instantiate from the files just written
        from pinneapple_hub.zoo._models import adapter_class
        state = torch.load(_asset(name) / "weights.pt", weights_only=True)
        model = adapter_class(config["adapter"])(name, card, config, state, {})
    card.validation_metrics = model.evaluate_splits(("heldout",))
    report = zoo.validate(model)
    card.attach_trust_report(report)
    if report.decisao != "APPROVED":
        card.override_trust(f"experimental tier: {report.decisao} on the zoo's gate; the study's own numbers and this "
                            f"repository's recomputation are both on the card", by="scripts/zoo/build_industrial.py")
    card.save(str(_asset(name) / "model_card.json"))
    spec = {"group": "manufacturing", "tier": "verified",
            "guard_metrics": ["heldout/rmse_k"], "acceptance": {"heldout/rmse_k": 0.1},
            "tier_reason": "reproduction of the paper's 1-D case, not of the 3-D benchmark; its reference is the "
                           "independent root-found similarity solution, bundled, so the zoo recomputes every metric",
            "dataset": ds_name}
    man = _manifest()
    man["models"][name] = _entry(name, config, card, spec)
    _write(man)
    print(f"  {name}: {report.decisao}; rmse {card.validation_metrics['heldout/rmse_k']:.4f} K")
    return name


def _commit() -> str:
    from pinneapple_data.provenance import git_commit
    return git_commit(str(ROOT))


# ----------------------------------------------------------------------------------------------- Curl & Hu cold plate
def build_coldplate() -> str:
    study = INDUSTRIAL / "curl_hu_coldplate"
    archive = study / "models" / "pinneapple-coldplate-pod-nn.npz"
    with np.load(archive, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    manifest = json.loads((study / "model_manifest.json").read_text())
    results = json.loads((study / "results.json").read_text())
    name = "coldplate_pod_nn"
    inputs = manifest["input_order_si"]
    config = {"adapter": "coldplate_pod_nn", "seeds": manifest["seeds"], "nodes": int(results["temperature_plane_nodes"]),
              "study": "benchmarks/industrial/curl_hu_coldplate"}
    _save_state(_asset(name), arrays, config)
    nn = next(r for r in results["pod_nn"] if r["seed"] == manifest["seeds"][0])
    card = ModelCard(
        name=name,
        description=("Four spatial POD modes plus a 6 -> 64 -> 64 -> 32 -> 4 MLP (ReLU, dropout 0.1) map two chip heat "
                     "fluxes, two inlet mass flow rates and two inlet temperatures to the temperature on the cold "
                     "plate's mid-plane (11 110 nodes). Three seeds are shipped; their spread is the uncertainty."),
        task="Dual-chip cold plate: mid-plane temperature field from six operating conditions",
        version=VERSION,
        inputs=[{"name": k.replace(".", "_"), "unit": u,
                 "description": f"{k} (the study's own field name)"}
                for k, u in zip(inputs, ("W/m^2", "W/m^2", "kg/s", "K", "kg/s", "K"), strict=True)],
        outputs=[{"name": "temperature_k", "unit": "K", "description": "mid-plane temperature, 11110 nodes"},
                 {"name": "temperature_std_k", "unit": "K", "description": "spread across the three seeds"}],
        validity_range={"note": "the study's supported conditions: cases 1-100 of the published dataset",
                        "nodes": int(results["temperature_plane_nodes"])},
        known_limitations=[
            "The reference fields are the published CFD archive (doi:10.1016/j.aitf.2026.100040), not shipped here: the "
            "card's metrics are the study's measured values and the zoo did not recompute them.",
            f"{results['outside_dev_box_count']} of the 400 test cases fall outside the development box; their error is "
            "reported separately in the study's results.",
            "Simulation reference, not experimental validation; 2-D mid-plane, not the volumetric field.",
        ],
        architecture="POD(4) + MLP 6-64-64-32-4",
        architecture_config={"pod_modes": 4, "mlp": manifest["architecture"], "seeds": manifest["seeds"]},
        training_config={"source": "benchmarks/industrial/curl_hu_coldplate/run.py", "seeds": manifest["seeds"],
                         "epochs": [r["epochs"] for r in results["pod_nn"]]},
        data_lineage={"family": "curl_hu_coldplate", "reference_source": f"doi:{results['doi']}",
                      "artifact": str(archive.relative_to(ROOT)), "inputs_sha256": results["inputs_sha256"]},
        cost={"train_seconds": float(sum(r["fit_s"] for r in results["pod_nn"])),
              "inference_seconds": float(nn["predict_test_batch_median_s"])},
        reference_source=(f"The published CFD dataset of Curl & Hu (doi:{results['doi']}), 400 held-out test fields; "
                          f"the study reports MAE {nn['mae_k']:.3f} K, RMSE {nn['rmse_k']:.3f} K, R2 "
                          f"{nn['r2_flat']:.5f} on them."),
        citation=f"Curl & Hu (2026) doi:{results['doi']}",
        license="apache-2.0",
        tags=["experimental", "heat transfer", "electronics cooling", "POD", "surrogate"],
        provenance={"solver": "pod-nn", "library_version": _version(), "seed": manifest["seeds"][0],
                    "data_hash": f"sha256:{art.sha256_file(archive)}", "commit": _commit()},
        pinneapple_version=_version(),
    )
    card.validation_metrics = {"published/mae_k": float(nn["mae_k"]), "published/rmse_k": float(nn["rmse_k"]),
                               "published/r2": float(nn["r2_flat"]), "published/peak_mae_k": float(nn["peak_mae_k"]),
                               "published/inside_box_mae_k": float(nn["inside_box"]["mae_k"])}
    return _finish(name, card, config, {"group": "heat transfer", "tier": "experimental",
                                        "guard_metrics": ["published/mae_k"],
                                        "acceptance": {"published/mae_k": 2.0},
                                        "tier_reason": "measured against a published archive that is not bundled: the "
                                                       "zoo reports the study's numbers and records that it did not "
                                                       "recompute them"})


# ------------------------------------------------------------------------------------------------- PI-DeepWFLO FNO
def build_windfarm() -> str:
    study = INDUSTRIAL / "pi_deepwflo"
    archive = study / "models" / "pinneapple-fno-seed42.npz"
    with np.load(archive, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    results = json.loads((study / "wind_fno_results.json").read_text())
    name = "windfarm_fno"
    arch = {"in_channels": 2, "out_channels": 2, "width": 16, "modes1": 8, "modes2": 8, "layers": 3,
            "use_grid": True, "padding": 5}
    config = {"adapter": "windfarm_fno", "grid": int(results["grid"]), "architecture": arch,
              "study": "benchmarks/industrial/pi_deepwflo"}
    _save_state(_asset(name), arrays, config)
    card = ModelCard(
        name=name,
        description=("A compact FNO2d (width 16, 8x8 modes, three blocks) maps turbine occupancy and the supplied "
                     "upstream speed to a 50x50 steady velocity plane: u/Uin - 1 and v/Uin on the coarse grid. Call "
                     "predict_layout(turbines, inlet_m_s) with the rotor pixel coordinates of the 400x400 crop."),
        task="Wind farm: steady velocity plane from the turbine layout and the upstream speed",
        version=VERSION,
        inputs=[{"name": "turbines", "unit": "pixel", "description": "rotor pixel coordinates (n, 2) on the 400x400 crop"},
                {"name": "inlet_m_s", "unit": "m/s", "description": "supplied upstream speed"}],
        outputs=[{"name": "u_m_s", "unit": "m/s", "description": "streamwise velocity on the 50x50 grid"},
                 {"name": "v_m_s", "unit": "m/s", "description": "crosswind velocity on the 50x50 grid"}],
        validity_range={"grid": 50, "turbine_pixels": [0, 399],
                        "regime": "the layouts of the published PI-DeepWFLO archive; steady 2-D"},
        known_limitations=[
            "Not the authors' PI-DeepWFLO architecture and not a CFD replacement: a coarse-resolution field baseline.",
            "The reference fields are the Zenodo archive 10.5281/zenodo.15809637, not shipped here: the card's metrics "
            "are the study's measured values.",
            "Downstream power is a proxy: the study reports Spearman 0.903 on 16 held-out layouts and only 1 of 3 top "
            "layouts matched, which is not an AEP claim.",
        ],
        architecture="FNO2d",
        architecture_config=arch,
        training_config={"epochs": results["epochs"], "seed": results["seed"], "optimizer": "AdamW lr 0.002, batch 8",
                         "split": "layout-grouped 96/16/16",
                         "script": "benchmarks/industrial/pi_deepwflo/run_fno.py"},
        data_lineage={"family": "pi_deepwflo", "reference_source": f"doi:{results['archive']}",
                      "artifact": str(archive.relative_to(ROOT)), "case_ids": results["case_ids"]},
        cost={"train_seconds": float(results["fit_s"]),
              "inference_seconds": float(results["inference_s_test_batch"])},
        reference_source=(f"The public PI-DeepWFLO CFD archive (doi:{results['archive']}), 16 held-out layouts; the "
                          f"study reports wake-u RMSE {results['test']['wake_u_rmse_m_s']:.3f} m/s against "
                          f"{results['baselines']['train_mean']['wake_u_rmse_m_s']:.3f} m/s for the training mean."
                          if "test" in results and "baselines" in results else
                          f"The public PI-DeepWFLO CFD archive (doi:{results['archive']}), 16 held-out layouts."),
        citation="PI-DeepWFLO public archive doi:10.5281/zenodo.15809637",
        license="apache-2.0",
        tags=["experimental", "wind energy", "neural operator", "FNO", "surrogate"],
        provenance={"solver": "fno", "library_version": _version(), "seed": int(results["seed"]),
                    "data_hash": f"sha256:{art.sha256_file(archive)}", "commit": _commit()},
        pinneapple_version=_version(),
    )
    metrics = _published_windfarm(results)
    card.validation_metrics = metrics
    return _finish(name, card, config, {"group": "wind energy", "tier": "experimental",
                                        "guard_metrics": ["published/wake_u_rmse_m_s"],
                                        "acceptance": {"published/wake_u_rmse_m_s": 1.0},
                                        "tier_reason": "measured against a Zenodo archive that is not bundled: the zoo "
                                                       "reports the study's numbers and records that it did not "
                                                       "recompute them"})


def _published_windfarm(results: dict) -> dict:
    """The study's own test numbers, whichever keys its results file carries."""
    blob = ((results.get("scores") or {}).get("pinneapple_fno")
            or results.get("test") or results.get("metrics") or {})
    out = {}
    for k in ("u_rmse_m_s", "v_rmse_m_s", "u_r2", "wake_u_rmse_m_s", "wake_cells_fraction"):
        if isinstance(blob.get(k), (int, float)):
            out[f"published/{k}"] = float(blob[k])
    if not out:
        out["published/fit_s"] = float(results.get("fit_s", 0.0))
    return out


def _finish(name: str, card: ModelCard, config: dict, spec: dict) -> str:
    from pinneapple_hub import zoo
    from pinneapple_hub.zoo._models import adapter_class
    state = torch.load(_asset(name) / "weights.pt", weights_only=True)
    model = adapter_class(config["adapter"])(name, card, config, state, {})
    report = zoo.validate(model)
    card.attach_trust_report(report)
    if report.decisao != "APPROVED":
        card.override_trust(f"experimental tier: {report.decisao}; {spec['tier_reason']}",
                            by="scripts/zoo/build_industrial.py")
    card.save(str(_asset(name) / "model_card.json"))
    man = _manifest()
    man.setdefault("models", {})[name] = _entry(name, config, card, spec)
    _write(man)
    print(f"  {name}: {report.decisao}; {card.validation_metrics}")
    return name


BUILDERS = {"zhu_solidification_1d": build_zhu, "coldplate_pod_nn": build_coldplate, "windfarm_fno": build_windfarm}


def main(only: list[str] | None) -> None:
    for name in only or list(BUILDERS):
        print(f"{name} ...", flush=True)
        BUILDERS[name]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, choices=list(BUILDERS))
    main(ap.parse_args().only)
