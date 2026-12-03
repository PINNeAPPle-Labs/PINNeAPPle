"""E2 -- governance: provenance filled from the case, a content-addressed index, dataset versions and licences.

Four claims, one per class of question the campaign asked for:

* a bundle's provenance is filled from the files a solver left behind, not left empty;
* two datasets that are the same data are found as such, whatever their manifests say;
* a broken container is reported by path and problem, never repaired;
* a dataset declares its own version, and a licence is checked against the identifiers the collection can recognise.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_data.case_provenance import (
    file_refs_of,
    probe_solver_version,
    provenance_from_case,
    read_case_files,
    solver_name,
)
from pinneapple_data.dataindex import (
    DataIndex,
    bump_version,
    compare_versions,
    dataset_version,
    spdx_problem,
    with_dataset_version,
)
from pinneapple_data.fieldstore import open_store
from pinneapple_data.provenance import from_manifest, problems
from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle


# ── the cases a solver leaves behind ────────────────────────────────────────────────────────────────────────
def _write(root, files: dict[str, str]):
    for name, text in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


def openfoam_case(root) -> None:
    _write(root, {
        "system/controlDict": """
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application     icoFoam;
startTime       0;
endTime         0.5;
deltaT          0.005;
writeControl    timeStep;
writeInterval   20;
""",
        "system/fvSchemes": """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
""",
        "constant/turbulenceProperties": """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType  laminar;
""",
        "constant/polyMesh/owner": """
FoamFile
{
    version 2.0;
    format  ascii;
    class   labelList;
    note    "nPoints:400 nCells:400 nFaces:820 nInternalFaces:760";
    object  owner;
}
760(0 1 2)
""",
    })


def calculix_case(root) -> None:
    _write(root, {"beam.inp": """*HEADING
cantilever
*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
*ELEMENT, TYPE=S3, ELSET=EALL
1, 1, 2, 3
*MATERIAL, NAME=STEEL
*ELASTIC
210000., 0.3
*STEP
*STATIC
*END STEP
"""})


# ── 1. provenance from a case ───────────────────────────────────────────────────────────────────────────────
def test_an_openfoam_case_fills_solver_config_and_inputs(tmp_path):
    openfoam_case(tmp_path / "case")
    p = provenance_from_case(tmp_path / "case", source="lid-driven cavity", license="cc-by-4.0",
                             environ={"WM_PROJECT_VERSION": "2412"})
    assert p.solver == "openfoam-icoFoam"
    assert p.solver_version == "2412"
    assert p.config, "the parsed case is the point: config used to be empty for every dataset in the repository"
    assert p.inputs, "the files the parser used are the inputs, and each carries its SHA-256"
    assert all(len(i.sha256) == 64 for i in p.inputs)
    assert p.license == "cc-by-4.0"


def test_a_calculix_deck_is_recognised_as_calculix(tmp_path):
    calculix_case(tmp_path / "fea")
    p = provenance_from_case(tmp_path / "fea", license="cc-by-4.0", environ={})
    assert p.solver.startswith("calculix"), p.solver
    assert p.config


def test_an_unknown_version_is_left_empty_rather_than_invented(tmp_path):
    openfoam_case(tmp_path / "case")
    p = provenance_from_case(tmp_path / "case", license="cc-by-4.0", environ={})
    assert p.solver_version == "", "an invented version cannot be caught later; an empty one can"


def test_the_version_the_caller_knows_wins_over_the_environment(tmp_path):
    openfoam_case(tmp_path / "case")
    p = provenance_from_case(tmp_path / "case", license="cc-by-4.0", version="2312", environ={"WM_PROJECT_VERSION": "2412"})
    assert p.solver_version == "2312"


def test_probe_reads_the_family_of_env_vars():
    assert probe_solver_version("openfoam-simpleFoam", environ={"WM_PROJECT_VERSION": "2412"}) == "2412"
    assert probe_solver_version("calculix-ccx", environ={"CCX_VERSION": "2.23"}) == "2.23"
    assert probe_solver_version("pinn", environ={"WM_PROJECT_VERSION": "2412"}) == ""


def test_solver_name_reads_the_record_not_the_folder():
    assert solver_name({"detected": {"format": "OpenFOAM case"}, "application": "pimpleFoam"}) == "openfoam-pimpleFoam"
    assert solver_name({"detected": {"format": "OpenFOAM case"}}) == "openfoam"
    assert solver_name({"detected": {"format": "CalculiX deck"}}) == "calculix-ccx"
    assert solver_name({}) == ""


def test_reading_a_case_twice_gives_the_same_hashes(tmp_path):
    openfoam_case(tmp_path / "case")
    assert read_case_files(tmp_path / "case") == read_case_files(tmp_path / "case")
    assert [f.sha256 for f in file_refs_of(tmp_path / "case")] == [f.sha256 for f in file_refs_of(tmp_path / "case")]


# ── 2. the index over a collection ───────────────────────────────────────────────────────────────────────────
def _bundle(title: str, *, scale: float = 1.0, license: str = "cc-by-4.0") -> PhysicsDataBundle:
    x = np.linspace(0.0, 1.0, 6)
    u = scale * np.sin(x)
    return PhysicsDataBundle.from_arrays({"axis:x": x, "field:u": u},
                                         fields=[Field.from_array("u", u, unit="m/s", axes=("x",))],
                                         axes=[AxisSpec("x", "m")], title=title, source="index fixture",
                                         license=license)


def test_the_index_finds_the_same_data_under_two_manifests(tmp_path):
    store = open_store("hdf5")
    store.write(_bundle("run a"), tmp_path / "a.h5")
    store.write(_bundle("run a, copied and retitled"), tmp_path / "b.h5")
    store.write(_bundle("run b", scale=2.0), tmp_path / "c.h5")
    index = DataIndex.scan(tmp_path)
    assert len(index.entries) == 3
    duplicates = index.duplicates()
    assert len(duplicates) == 1
    assert {e.path for e in duplicates[0]} == {"a.h5", "b.h5"}
    assert index.identical_files() == [], "the manifests differ, so the files are not identical"


def test_the_index_reports_a_broken_container_and_never_repairs_it(tmp_path):
    import h5py
    store = open_store("hdf5")
    store.write(_bundle("broken"), tmp_path / "grey.h5")
    with h5py.File(tmp_path / "grey.h5", "r+") as f:
        f["fields/u"][...] = f["fields/u"][...] + 1.0
    index = DataIndex.scan(tmp_path)
    assert len(index.corrupt()) == 1
    problems = index.corrupt()[0].problems
    assert any("digest mismatch" in p for p in problems)
    report = index.report()
    assert report["corrupt"][0]["path"] == "grey.h5"
    with h5py.File(tmp_path / "grey.h5", "r") as f:                        # untouched
        assert f["fields/u"].shape == (6,)


def test_a_near_duplicate_is_not_a_duplicate(tmp_path):
    store = open_store("bundle")
    store.write(_bundle("exact"), tmp_path / "a")
    store.write(_bundle("one ulp away", scale=1.0 + 1e-15), tmp_path / "b")
    store.write(_bundle("twice", scale=2.0), tmp_path / "c")
    index = DataIndex.scan(tmp_path)
    near = index.near_duplicates(tol=1e-9)
    assert [(a, b) for a, b, _ in near] == [("a", "b")]
    assert index.duplicates() == []


def test_coverage_counts_what_the_collection_is_missing(tmp_path):
    store = open_store("bundle")
    store.write(_bundle("plain"), tmp_path / "plain")
    store.write(_bundle("no licence", license="unknown"), tmp_path / "nol")
    index = DataIndex.scan(tmp_path)
    coverage = index.coverage()
    assert coverage["datasets"] == 2
    assert coverage["without_version"] == 2
    assert coverage["licence_problems"] == 1
    assert coverage["without_solver"] == 2


def test_scanning_a_container_directly_indexes_it(tmp_path):
    store = open_store("bundle")
    path = store.write(_bundle("single"), tmp_path / "one")
    index = DataIndex.scan(path)
    assert [e.path for e in index.entries] == ["."]
    assert index.entries[0].ok


def test_a_cheap_scan_reads_the_manifest_and_says_what_it_cannot_do(tmp_path):
    store = open_store("bundle")
    store.write(_bundle("cheap"), tmp_path / "one")
    index = DataIndex.scan(tmp_path, load_arrays=False)
    entry = index.entries[0]
    assert entry.id and entry.digest and entry.ok
    assert entry.content_digest == "", "the content digest needs the arrays, and a cheap scan does not read them"


def test_the_index_writes_itself_as_json(tmp_path):
    store = open_store("bundle")
    store.write(_bundle("one"), tmp_path / "one")
    index = DataIndex.scan(tmp_path)
    out = index.save(tmp_path / "dataindex.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["coverage"]["datasets"] == 1
    assert payload["datasets"][0]["license"] == "cc-by-4.0"


# ── 3. dataset version ─────────────────────────────────────────────────────────────────────────────────────
def test_a_version_travels_with_the_bundle_and_does_not_break_the_digest(tmp_path):
    bundle = _bundle("versioned")
    manifest = with_dataset_version(bundle.manifest, "1.2.0")
    stored = PhysicsDataBundle(manifest=manifest, arrays=bundle.arrays)
    assert dataset_version(stored.manifest) == "1.2.0"
    path = open_store("bundle").write(stored, tmp_path / "v")
    back = open_store("bundle").read(path)
    assert dataset_version(back.manifest) == "1.2.0"
    assert back.verify()["ok"], "adding a version must not invalidate the digest"


def test_versions_are_bumped_and_compared_in_order():
    assert bump_version("1.2.3") == "1.2.4"
    assert bump_version("1.2.3", "minor") == "1.3.0"
    assert bump_version("1.2.3", "major") == "2.0.0"
    assert compare_versions("1.2.3", "1.3.0") == -1
    assert compare_versions("1.2.3", "1.2.3") == 0
    assert compare_versions("2.0.0", "1.9.9") == 1
    with pytest.raises(ValueError, match="MAJOR.MINOR.PATCH"):
        bump_version("1.2")
    with pytest.raises(ValueError, match="MAJOR.MINOR.PATCH"):
        with_dataset_version(_bundle("x").manifest, "v1")


# ── 4. licence ─────────────────────────────────────────────────────────────────────────────────────────────
def test_a_licence_is_checked_against_the_identifiers_the_collection_knows():
    assert spdx_problem("cc-by-4.0") is None
    assert spdx_problem("MIT OR Apache-2.0") is None
    assert spdx_problem("LicenseRef-arcelormittal-internal") is None
    assert "not an SPDX identifier" in (spdx_problem("CC BY 4.0") or "")
    assert "blocks distribution" in (spdx_problem("unknown") or "")
    assert "empty" in (spdx_problem("") or "")


# ── 5. the bridge between the two Provenance ───────────────────────────────────────────────────────────────
def test_the_rich_provenance_becomes_the_minimal_record(tmp_path):
    openfoam_case(tmp_path / "case")
    rich = provenance_from_case(tmp_path / "case", license="cc-by-4.0", environ={"WM_PROJECT_VERSION": "2412"})
    record = from_manifest(rich, seed="deterministic")
    assert record["solver"] == "openfoam-icoFoam"
    assert record["solver_version"] == "2412"
    assert record["data_hash"].startswith("sha256:")
    assert problems(record, uses_a_mesh=True) == [], "the bridge must produce a complete record"


def test_the_bridge_does_not_invent_a_hash_for_a_bundle_with_no_inputs():
    from pinneapple_data.schema import Provenance
    record = from_manifest(Provenance(source="closed form", license="cc-by-4.0", solver="closed-form"))
    assert record["data_hash"] == ""
    assert any("data_hash" in p for p in problems(record, uses_a_mesh=False))
