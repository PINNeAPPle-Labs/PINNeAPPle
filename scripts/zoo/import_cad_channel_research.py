"""Register two actual original numeric CAD channel checkpoints; regenerate analytic grids only.

The source algorithm, PR and original archived report establish the exact numerical
reference. The training/held-out arrays were not separately archived and are explicitly
regenerated from that original deterministic source, without refitting the checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana
from pinneapple_hub.zoo._cad_channel_research import source_forcing, trunk

ROOT = Path(__file__).resolve().parents[2] / "src/pinneapple_hub/zoo"
SOURCE = "3df2cea01da1a2ee432e5dc0f77ae144748588e9"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3813"
BAD = (b"/workspace/", b"/home/agent/", b"libfile_", b"HF_TOKEN", b"ghp_", b"Authorization:")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(p, value):
    p.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def register(source):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    digest = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
    with zipfile.ZipFile(source) as z:
        report = json.loads(z.read("Canal/report.json"))
        ledger = json.loads(z.read("Canal/ledger.json"))
        assert report["admitted"] and all(e["passed"] for e in ledger["entries"])
        shared = [
            "Canal/report.json",
            "Canal/ledger.json",
            "Canal/candidates.csv",
            "Canal/flow8/profile.csv",
            "Canal/flow16/profile.csv",
            "Canal/flow32/profile.csv",
        ]
        for variant in ("pinn", "operator"):
            name = f"cad_channel_archived_{variant}"
            ds = name + "_data"
            model_dir = ROOT / "assets" / "models" / name
            data_dir = ROOT / "assets" / "datasets" / ds
            model_dir.mkdir(parents=True, exist_ok=False)
            data_dir.mkdir(parents=True, exist_ok=False)
            member = f"Canal/{variant}.npz"
            checkpoint = z.read(member)
            (model_dir / "weights.npz").write_bytes(checkpoint)
            with np.load(io.BytesIO(checkpoint), allow_pickle=False) as cp:
                a = {k: cp[k] for k in cp.files}
            grid = np.linspace(0, 1, 501)
            if variant == "pinn":
                w, b, c = np.split(a["theta"], 3)
                v, r = trunk(grid, w, b)
                ref = grid * (1 - grid) / 2
                pred = v @ c
                residual = r @ c - 1
                train = np.linspace(0, 1, 40)
                splits = {
                    "collocation": {"x": train, "forcing": np.ones_like(train)},
                    "locked": {"x": grid, "u": ref},
                }
                inputs = ["x"]
                seed = 27
                training = {
                    "method": "nonlinear least squares, hard endpoint factors",
                    "original_collocation_n": 40,
                    "max_nfev": 300,
                }
                assert np.isclose(
                    np.max(abs(pred - ref)), report["operator"]["pinn_max_error"], rtol=1e-6
                )
                assert np.isclose(
                    np.max(abs(residual)), report["operator"]["pinn_residual"], rtol=1e-6
                )
                scope = "Deterministically regenerated evaluation grid overlaps original training collocation; not independent test."
                params = 24
            else:
                rng = np.random.default_rng(42)
                w = rng.uniform(-3, 3, 48)
                b = rng.uniform(-2, 2, 48)
                assert np.array_equal(w, a["w"]) and np.array_equal(b, a["b"])
                sensors = np.linspace(0, 1, 9)
                assert np.array_equal(sensors, a["sensors"])
                train_coeff = rng.normal(size=(40, 3))
                test_coeff = rng.normal(size=(12, 3))
                x = np.linspace(0, 1, 125)
                sensor_train = train_coeff @ source_forcing(sensors).T
                sensor_test = test_coeff @ source_forcing(sensors).T
                v, r = trunk(grid, w, b)
                pred = (sensor_test @ a["weights"] @ v.T).ravel()
                ref = (
                    test_coeff
                    @ np.array(
                        [
                            grid * (1 - grid) / 2,
                            np.sin(np.pi * grid) / np.pi**2,
                            np.sin(2 * np.pi * grid) / (2 * np.pi) ** 2,
                        ]
                    )
                ).ravel()
                residual = (
                    (sensor_test @ a["weights"] @ r.T) - (test_coeff @ source_forcing(grid).T)
                ).ravel()

                def rows(sensors_values, axis):
                    return {
                        **{
                            f"sensor_{i}": np.repeat(sensors_values[:, i], len(axis))
                            for i in range(9)
                        },
                        "x": np.tile(axis, len(sensors_values)),
                    }

                splits = {
                    "collocation": {
                        **rows(sensor_train, x),
                        "forcing": (train_coeff @ source_forcing(x).T).ravel(),
                    },
                    "locked": {**rows(sensor_test, grid), "u": ref},
                }
                inputs = [f"sensor_{i}" for i in range(9)] + ["x"]
                seed = 42
                training = {
                    "method": "physics-informed random-feature operator; least squares on PDE residual",
                    "train_forcings": 40,
                    "heldout_forcings": 12,
                    "collocation_n": 125,
                    "trunk_width": 48,
                }
                assert np.isclose(
                    np.linalg.norm(pred - ref) / np.linalg.norm(ref),
                    report["operator"]["heldout_relative_l2"],
                    rtol=1e-5,
                )
                assert np.isclose(
                    np.max(abs(residual)), report["operator"]["max_pde_residual"], rtol=1e-5
                )
                scope = "Regenerated original 12 distinct synthetic held-out forcing draws from exact source RNG; original trunk arrays match exactly."
                params = 432
            e = pred - ref
            metrics = {
                "locked/relative_l2": float(np.linalg.norm(e) / np.linalg.norm(ref)),
                "locked/rmse": float(np.sqrt(np.mean(e * e))),
                "locked/max_abs_error": float(np.max(abs(e))),
                "locked/max_pde_residual": float(np.max(abs(residual))),
            }
            np.savez_compressed(
                data_dir / "data.npz",
                **{f"{k}__{q}": v for k, rows in splits.items() for q, v in rows.items()},
            )
            members = []
            with zipfile.ZipFile(data_dir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as zz:
                for f in [member, *shared]:
                    raw = z.read(f)
                    if any(t in raw for t in BAD):
                        raise ValueError("private artifact not eligible")
                    zz.writestr(f, raw)
                    members.append({"name": f, "sha256": sha(raw), "size": len(raw)})
            dump(
                data_dir / "evidence.json",
                {
                    "schema": "pinneapple.cad_channel_research/1",
                    "members": members,
                    "source_archive_sha256": digest,
                    "source_pr": PR,
                    "source_commit": SOURCE,
                    "original_checkpoint_sha256": sha(checkpoint),
                    "reference_data_provenance": "regenerated from exact original deterministic analytic source; not archived measured labels",
                    "source_scope": scope,
                    "original_report_admitted": report["admitted"],
                    "original_ledger_passed": [x["name"] for x in ledger["entries"]],
                },
            )
            adapter = f"external_cad_channel_{variant}"
            tr = TrustReport(
                [
                    checagem_booleana("original source numerical study admitted", True),
                    checagem_booleana("independent experimental qualification", None),
                    checagem_booleana("industrial operating qualification", None),
                ],
                model=name,
            )
            assert tr.decisao == "REVIEW"
            dump(
                model_dir / "config.json",
                {
                    "adapter": adapter,
                    "original_verification": {
                        "research_verdict": "original numeric source admitted; no independent production qualification"
                    },
                },
            )
            title = (
                "Archived CAD channel dimensionless tanh PINN"
                if variant == "pinn"
                else "Archived CAD channel random-feature physics-informed operator"
            )
            card = {
                "name": name,
                "version": "0.1.0",
                "task": title,
                "description": "Exact original float64 numerical checkpoint from CAD channel study; no retraining.",
                "inputs": [{"name": k, "unit": "1"} for k in inputs],
                "outputs": [{"name": "u", "unit": "1"}],
                "validity_range": {"x": [0, 1]},
                "known_limitations": [
                    scope,
                    "Dimensionless interval/three-mode synthetic forcing only; no experimental or industrial qualification; UQ not recorded.",
                ],
                "architecture": "Tanh PINN, endpoint factors"
                if variant == "pinn"
                else "Physics-informed linear sensor branch and fixed random-feature tanh trunk",
                "architecture_config": training,
                "training_config": training,
                "cost": {"trainable_parameters": params},
                "validation_metrics": metrics,
                "reference_source": "Original deterministic analytic benchmark regenerated from exact source code",
                "data_lineage": {
                    "dataset": ds,
                    "source_archive_sha256": digest,
                    "original_checkpoint_sha256": sha(checkpoint),
                    "original_numeric_report": report["operator"],
                    "original_study_admitted": report["admitted"],
                    "original_ledger_passed": [x["name"] for x in ledger["entries"]],
                    "reference_data_provenance": scope,
                },
                "provenance": {
                    "solver": "original CAD channel numeric study",
                    "seed": seed,
                    "library_version": "1.2.0",
                    "commit": SOURCE,
                    "data_hash": "sha256:" + sha((data_dir / "data.npz").read_bytes()),
                },
                "license": "apache-2.0",
                "citation": PR,
                "tags": ["experimental", "research", "analytic", "channel"],
                "trust_report": tr.to_dict(),
            }
            dump(model_dir / "model_card.json", card)

            def specs(path, kind, n):
                return {
                    p.name: {
                        "sha256": sha(p.read_bytes()),
                        "size": p.stat().st_size,
                        "bundled": f"{kind}/{n}/{p.name}",
                    }
                    for p in path.iterdir()
                }

            common = {
                "version": "0.1.0",
                "revision": "v0.1.0",
                "published": False,
                "research_only": True,
                "source_pr": PR,
                "source_commit": SOURCE,
            }
            manifest["models"][name] = {
                **common,
                "adapter": adapter,
                "weights_format": "npz",
                "dataset": ds,
                "task": title,
                "tier": "experimental",
                "group": "native research campaigns",
                "tags": ["experimental", "analytic", "channel"],
                "guard_metrics": ["locked/relative_l2"],
                "card_tolerance": 0.001,
                "trust_decision": "REVIEW",
                "production_approved": False,
                "hf_repo": "PINNeAPPle-Labs/" + name.replace("_", "-"),
                "repo_type": "model",
                "files": specs(model_dir, "models", name),
            }
            columns = {
                k: {
                    "unit": "1",
                    "dtype": "float64",
                    "description": "Regenerated deterministic original analytic benchmark array; not measured native label",
                }
                for rows in splits.values()
                for k in rows
            }
            manifest["datasets"][ds] = {
                **common,
                "title": title + " reference data",
                "description": "Regenerated original analytic grids/forcing plus exact archived source report, model checkpoint and native profile CSV evidence.",
                "license": "apache-2.0",
                "source": PR,
                "citation": PR,
                "verification": "Original source report numerically reproduced; not independently qualified",
                "experimental": True,
                "tabular": True,
                "tags": ["experimental", "analytic"],
                "hf_repo": "PINNeAPPle-Labs/" + ds.replace("_", "-"),
                "repo_type": "dataset",
                "splits": {
                    k: {
                        "n": len(next(iter(v.values()))),
                        "description": "deterministically regenerated from original source",
                    }
                    for k, v in splits.items()
                },
                "split_rule": scope,
                "columns": columns,
                "files": specs(data_dir, "datasets", ds),
            }
            print(name, sha(checkpoint), metrics, flush=True)
    dump(ROOT / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    a = p.parse_args()
    register(a.source)
