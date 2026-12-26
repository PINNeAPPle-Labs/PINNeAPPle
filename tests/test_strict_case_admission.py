"""Civil heat diffusion evidence-contract fixtures; no certification claim."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pinneapple as pp
from pinneapple.case_qualification import Qualification, QualificationError
from pinneapple.case_workflow import CaseWorkflow
from pinneapple.field_preprocessing import Normalizer
from pinneapple.training_contract import fit_prepared


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    rows = ["case_id,geometry_id,geometry,simulation"]
    records = {}
    for i in range(3):
        # Manufactured steady conduction with three differently sized specimens.
        name = str(i)
        length = i + 1
        g = tmp_path / f"g{i}.json"
        g.write_text(json.dumps({"length_m": length}))
        f = tmp_path / f"f{i}.npz"
        x = np.linspace(0, length, 5)
        np.savez(f, x=x[:, None], T=(300 + 10*x/length)[:, None])
        mesh = tmp_path / f"mesh{i}.json"
        mesh.write_text(json.dumps({"nodes": x.tolist()}))
        log = tmp_path / f"log{i}.txt"
        log.write_text("Manufactured solution fixture, residual=0\n")
        ref = tmp_path / f"ref{i}.csv"
        ref.write_text(f"analytic_heat_flux_W_m2,{10/length}\n")
        convergence = {"resolution": [0.2, 0.1, 0.05],
                       "qoi": {"temperature": {"values": [305., 305., 305.], "unit": "K"}}}
        conservation = {"energy": {"error": 0., "unit": "W"}}
        projection = {"method": "identity", "error": 0.}
        artifact_paths = {"geometry": g, "result": f, "mesh": mesh,
                          "solver_log": log, "reference": ref}
        for key, content in {
            "convergence": {"mesh_convergence": convergence},
            "conservation": {"conservation": conservation},
            "projection": {"projection": projection}
        }.items():
            path = tmp_path / f"{key}{i}.json"
            path.write_text(json.dumps({"result_sha256": digest(f), **content}))
            artifact_paths[key] = path
        records[name] = {
            "artifacts": {k: {"path": str(p), "sha256": digest(p)} for k, p in artifact_paths.items()},
            "problem": {"equations": "steady heat conduction", "analysis": "steady",
                        "inputs": {"length": {"value": length, "unit": "m"}},
                        "boundary_conditions": {"left": {"value": 300, "unit": "K"},
                                                "right": {"value": 310, "unit": "K"}},
                        "materials": {"conductivity": {"value": 1, "unit": "W/(m K)"}}},
            "solver": {"status": "converged", "residual": 0., "name": "analytic fixture", "version": "1"},
            "mesh_convergence": convergence,
            "reference": {"temperature": {"error": 0., "unit": "K"}},
            "reference_source": "exact one-dimensional heat equation",
            "reference_kind": "analytic",
            "conservation": conservation, "projection": projection,
            "field_units": {"x": "m", "T": "K"},
            "provenance": {"run_id": name, "configuration_id": name, "verifier": "unit-test fixture"},
        }
        rows.append(f"{i},group{i},{g.name},{f.name}")
    manifest = tmp_path / "cases.csv"
    manifest.write_text("\n".join(rows))
    profile = Qualification(records, {"temperature": .01}, {"energy": .01}, 1e-6, 0.0,
                            {"temperature": "K"}, {"energy": "W"})
    return manifest, profile


def load(f):
    manifest, profile = f
    return pp.data.load(manifest, fields={"x": "x", "T": "T"}, qualification=profile)


def prepared(data):
    return data.preprocess(architecture="fno", targets=("T",))


def adapter():
    calls = []
    return SimpleNamespace(fit=lambda **kw: calls.append("fit"),
                           evaluate=lambda *a, **kw: {"rmse": 0.}), calls


def test_strict_public_path_admits_complete_fixture(tmp_path):
    data = load(fixture(tmp_path))
    assert {d.verdict.value for d in data.qualification.evaluate(data, targets=("T",))} == {"approved"}
    impl, calls = adapter()
    fit_prepared(prepared(data), adapter=impl)
    assert calls == ["fit"]


@pytest.mark.parametrize("key", ["problem", "solver", "mesh_convergence", "reference",
                                "conservation", "projection", "provenance", "field_units"])
def test_missing_evidence_blocks_before_normalization(tmp_path, monkeypatch, key):
    f = fixture(tmp_path)
    f[1].records["0"].pop(key)
    data = load(f)
    monkeypatch.setattr(Normalizer, "fit", lambda *_: pytest.fail("normalized unqualified data"))
    with pytest.raises(QualificationError):
        pp.surrogate.fit(data, architecture="fno", workflow=CaseWorkflow(targets=("T",)))


@pytest.mark.parametrize("role", ["result", "geometry", "mesh", "solver_log", "reference",
                                 "projection", "convergence", "conservation"])
def test_hash_tampering_denies_before_fit(tmp_path, role):
    f = fixture(tmp_path)
    data = load(f)
    p = prepared(data)
    entry = f[1].records["0"]["artifacts"][role]
    path = Path(entry["path"])
    path.write_bytes(path.read_bytes() + b"tamper")
    impl, calls = adapter()
    with pytest.raises(QualificationError):
        fit_prepared(p, adapter=impl)
    assert not calls


def test_prepared_tamper(tmp_path):
    p = prepared(load(fixture(tmp_path)))
    p.normalizer.mean[0] += 1
    impl, calls = adapter()
    with pytest.raises(QualificationError):
        fit_prepared(p, adapter=impl)
    assert not calls


def test_alias_reject_even_with_distinct_ids(tmp_path):
    f = fixture(tmp_path)
    e = f[1].records["1"]["artifacts"]["geometry"]
    g = Path(e["path"])
    g.write_bytes(Path(f[1].records["0"]["artifacts"]["geometry"]["path"]).read_bytes())
    e["sha256"] = digest(g)
    data = load(f)
    assert "rejected" in {d.verdict.value for d in data.qualification.evaluate(data, targets=("T",))}
    with pytest.raises(QualificationError):
        prepared(data)


def test_explicit_bad_solver_wins_missing(tmp_path):
    f = fixture(tmp_path)
    f[1].records["0"]["solver"]["status"] = "diverged"
    f[1].records["0"].pop("field_units")
    d = load(f)
    assert d.qualification.evaluate(d, targets=("T",))[0].verdict.value == "rejected"


def test_missing_case_review(tmp_path):
    f = fixture(tmp_path)
    f[1].records.pop("0")
    d = load(f)
    assert d.qualification.evaluate(d, targets=("T",))[0].verdict.value == "review"
