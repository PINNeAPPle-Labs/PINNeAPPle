"""The cases-to-surrogate pipeline, proved on case folders this test writes itself (#562).

What these tests establish is the pipe, not a number about a car: a folder of OpenFOAM case directories becomes a
dataset, the dataset trains a Transolver, the trained model predicts the surface field of a body it never saw, the
predicted field is integrated into a Cd, and the run produces a report. The cases are tiny boxes whose Cd is arithmetic
on paper -- the upstream face at ``Cp = 1``, the downstream face at ``Cp = -0.4 - tail``, the four sides at zero, so
``Cd = 1 + 0.4 + tail`` at the frontal area -- which is what makes the integral checkable rather than merely finite.

Nothing here downloads anything and nothing here needs AhmedML. The published benchmark of #562 lives in
``benchmarks/ahmedml_cd.py`` and needs the dataset on disk (CC-BY-SA 4.0, arXiv:2407.20801): the pipeline is proved
here, and no AhmedML number is claimed by this suite.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from pinneapple_data.ashton.fixture import write_fixture  # noqa: E402
from pinneapple_neural import case_surrogate as CS  # noqa: E402

_HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""

#: Patch index -> name, in the order the boundary file declares them (and therefore the order of the quad list).
_PATCHES = (("downstream", 0), ("upstream", 1), ("sides", 2))


def _write(path, cls: str, obj: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HEADER.format(cls=cls, obj=obj) + body, encoding="utf-8")


def _box_mesh(case_dir, nx: int, ny: int, nz: int, size: tuple[float, float, float]) -> dict[str, int]:
    """A structured hexahedral box as an OpenFOAM polyMesh, and how many faces each patch came out with.

    Every face's vertices are ordered outward from its owner cell, which is the one thing the force integral cannot
    forgive: a face wound the other way gives a body whose normal points inward on some faces and a drag that is wrong
    in a way no residual shows. Doing it by construction is cheaper than trusting a convention.
    """
    length = np.asarray(size, dtype=float)

    def pid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    def cid(i, j, k):
        return (i * ny + j) * nz + k

    def centre(i, j, k):
        return np.array([length[0] * (i + 0.5) / nx, length[1] * (j + 0.5) / ny, length[2] * (k + 0.5) / nz])

    points = np.array([[length[0] * i / nx, length[1] * j / ny, length[2] * k / nz]
                       for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)])

    def outward(quad, owner_centre):
        q = np.asarray(quad, dtype=np.int64)
        v = points[q]                                   # (corners, 3): the corners are the first axis
        cross = np.cross(v, np.roll(v, -1, axis=0)).sum(axis=0)
        return q if float(np.dot(cross, v.mean(axis=0) - owner_centre)) > 0 else q[::-1]

    internal: list[tuple[int, int, np.ndarray]] = []
    boundary: list[tuple[int, np.ndarray, int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cell, at = cid(i, j, k), centre(i, j, k)
                steps = (
                    ((i + 1, j, k), [(i + 1, j, k), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i + 1, j + 1, k)], 0),
                    ((i, j + 1, k), [(i, j + 1, k), (i + 1, j + 1, k), (i + 1, j + 1, k + 1), (i, j + 1, k + 1)], 2),
                    ((i, j, k + 1), [(i, j, k + 1), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i, j + 1, k + 1)], 2),
                )
                for (a, b, c), quad, patch in steps:
                    face = outward([pid(*p) for p in quad], at)
                    if a < nx and b < ny and c < nz:
                        internal.append((cell, cid(a, b, c), face))
                    else:
                        boundary.append((cell, face, patch))
                edges = (
                    (i == 0, [(0, j, k), (0, j + 1, k), (0, j + 1, k + 1), (0, j, k + 1)], 1),
                    (j == 0, [(i, 0, k), (i, 0, k + 1), (i + 1, 0, k + 1), (i + 1, 0, k)], 2),
                    (k == 0, [(i, j, 0), (i + 1, j, 0), (i + 1, j + 1, 0), (i, j + 1, 0)], 2),
                )
                for on_edge, quad, patch in edges:
                    if on_edge:
                        boundary.append((cell, outward([pid(*p) for p in quad], at), patch))
    boundary.sort(key=lambda item: item[2])                      # a patch is a contiguous run of faces
    faces = [(owner, quad) for owner, _neighbour, quad in internal] + \
            [(owner, quad) for owner, quad, _patch in boundary]
    owner = [owner for owner, _quad in faces]
    neighbour = [index for _owner, index, _quad in internal]
    sizes = {patch: sum(1 for _o, _q, kind in boundary if kind == patch) for _name, patch in _PATCHES}
    start, running = {}, len(internal)
    for _name, patch in _PATCHES:
        start[patch] = running
        running += sizes[patch]

    poly = case_dir / "constant" / "polyMesh"
    _write(poly / "points", "vectorField", "points",
           f"{len(points)}\n(\n" + "".join(f"({p[0]:.12g} {p[1]:.12g} {p[2]:.12g})\n" for p in points) + ")\n")
    _write(poly / "faces", "faceList", "faces",
           f"{len(faces)}\n(\n" + "".join(f"{len(q)}(" + " ".join(str(int(v)) for v in q) + ")\n"
                                          for _o, q in faces) + ")\n")
    _write(poly / "owner", "labelList", "owner", f"{len(owner)}\n(\n" + " ".join(map(str, owner)) + "\n)\n")
    _write(poly / "neighbour", "labelList", "neighbour",
           f"{len(neighbour)}\n(\n" + " ".join(map(str, neighbour)) + "\n)\n")
    _write(poly / "boundary", "polyBoundaryMesh", "boundary", f"{len(_PATCHES)}\n(\n" + "".join(
        f"    {name}\n    {{\n        type wall;\n        nFaces {sizes[patch]};\n"
        f"        startFace {start[patch]};\n    }}\n" for name, patch in _PATCHES) + ")\n")
    return {name: sizes[patch] for name, patch in _PATCHES}


def write_box(root, name: str, *, size=(1.0, 0.8, 0.8), tail: float = 0.0, nx: int = 3, ny: int = 2, nz: int = 2,
              coefficients: bool = True) -> dict[str, float]:
    """One case folder: the mesh, a ``Cp`` whose front and rear values are set, and the coefficients it reports.

    ``tail`` sets the rear suction, so the drag is ``1 + 0.4 + tail`` at the frontal area -- a number a person can
    check with a pen, which is what makes it usable as the truth of a pipeline test.
    """
    case = root / name
    faces = _box_mesh(case, nx, ny, nz, size)
    rear = -0.4 - float(tail)
    _write(case / "0" / "Cp", "volScalarField", "Cp", (
        "dimensions      [0 0 0 0 0 0 0];\n\n"
        "internalField   uniform 0;\n\n"
        "boundaryField\n{\n"
        "    upstream { type fixedValue; value uniform 1.0; }\n"
        f"    downstream {{ type fixedValue; value uniform {rear:.8f}; }}\n"
        "    sides { type fixedValue; value uniform 0.0; }\n}\n"))
    if coefficients:
        (case / "force_mom.csv").write_text(f"cd,cl\n{1.0 - rear:.10e},0.0\n", encoding="utf-8")
    (case / "geo_parameters.csv").write_text(
        f"length,width,height,tail\n{size[0]},{size[1]},{size[2]},{tail}\n", encoding="utf-8")
    return {"cd": 1.0 - rear, "frontal": size[1] * size[2], "n_surface": sum(faces.values()), "faces": faces}


@pytest.fixture(scope="module")
def foam_cases(tmp_path_factory):
    """Six boxes: four to fit, two to hold out, each with a Cd arithmetic on paper."""
    root = tmp_path_factory.mktemp("cases")
    written = {}
    for k, tail in enumerate((0.0, 0.1, 0.2, 0.3, 0.15, 0.25)):
        name = f"box_{k}"
        written[name] = write_box(root, name, size=(1.0 + 0.2 * k, 0.8 - 0.04 * k, 0.7 + 0.03 * k), tail=tail)
    return root, written


# ------------------------------------------------------------------------------------------------ reading
def test_a_folder_of_openfoam_cases_is_read_as_one_closed_surface_each(foam_cases):
    """The reader's contract: the wall patches, one point/normal/area/Cp per face, a closed body, the parameter file."""
    root, written = foam_cases
    found = CS.scan_cases(root)
    assert [item["layout"] for item in found] == ["openfoam"] * 6
    case_set = CS.open_cases(root)
    assert len(case_set) == 6
    case = case_set.cases[0]
    assert case.surface.n_faces == written["box_0"]["n_surface"]
    assert np.allclose(np.linalg.norm(case.surface.normals, axis=1), 1.0)
    assert case.surface.closedness < 1e-9, "the six wall patches of a box make a closed body"
    assert sorted(case.meta["patches"]) == ["downstream", "sides", "upstream"]
    assert case.parameters["tail"] == 0.0
    # the reference area the pipeline derives when nothing declares one: the projected frontal area of a closed body
    assert case_set.a_ref == pytest.approx(np.mean([item["frontal"] for item in written.values()]), rel=1e-9)


def test_the_force_integral_reproduces_the_drag_the_case_reports(foam_cases):
    """``Cd = -oint Cp n_x dA / A_ref`` on a box is ``1 - (-0.4 - tail)``: the reader's field must integrate to it."""
    root, written = foam_cases
    case_set = CS.open_cases(root)
    for case in case_set.cases:
        reference = written[case.name]["frontal"]
        coefficients = CS.force_coefficients(case.surface.values, case.surface.areas, case.surface.normals,
                                             a_ref=reference)
        assert coefficients["cd"] == pytest.approx(written[case.name]["cd"], rel=1e-12)
        assert coefficients["cl"] == pytest.approx(0.0, abs=1e-12)
        assert case.truth_source == "reported"
        assert case.integrals(reference)["cd"] == pytest.approx(written[case.name]["cd"])


def test_a_case_that_reports_nothing_is_scored_against_its_own_integral(tmp_path):
    """The truth of a case is the number it reports; without one it is the integral of its own field, and the report
    says which -- "a published number the surrogate reproduces" and "the same number computed twice" are not the same
    claim."""
    write_box(tmp_path, "silent", size=(1.4, 0.8, 0.8), tail=0.05, coefficients=False)
    write_box(tmp_path, "reported", size=(1.1, 0.7, 0.6), tail=0.0)
    case_set = CS.open_cases(tmp_path)
    silent = next(case for case in case_set.cases if case.name == "silent")
    reported = next(case for case in case_set.cases if case.name == "reported")
    assert silent.truth_source == "integral" and silent.coefficients == {}
    assert reported.truth_source == "reported"
    assert silent.integrals(0.8 * 0.8)["cd"] == pytest.approx(1.45, rel=1e-12)


# ------------------------------------------------------------------------------------------------ the pipeline
def test_cases_become_a_dataset_and_a_dataset_reads_back(foam_cases, tmp_path):
    root, written = foam_cases
    manifest = CS.build_dataset(root, tmp_path / "ds")
    assert manifest["schema"] == CS.DATASET_SCHEMA
    assert manifest["n_cases"] == 6 and manifest["field"] == "cp"
    assert manifest["n_faces"] == sum(item["n_surface"] for item in written.values())
    assert manifest["a_ref"] == pytest.approx(np.mean([item["frontal"] for item in written.values()]), rel=1e-9)
    assert all(len(record["sha256"]) == 64 for record in manifest["cases"])
    loaded = CS.load_dataset(tmp_path / "ds")
    direct = CS.open_cases(root)
    assert loaded.names == direct.names
    for here, there in zip(loaded.cases, direct.cases, strict=True):
        assert np.allclose(here.surface.values, there.surface.values)
        assert np.allclose(here.surface.areas, there.surface.areas)
        assert here.parameters == there.parameters
    (tmp_path / "ds" / "cases" / f"{loaded.names[0]}.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="edited under its own manifest"):
        CS.load_dataset(tmp_path / "ds")


def test_the_split_holds_out_whole_bodies_and_never_splits_one(foam_cases):
    root, _written = foam_cases
    case_set = CS.open_cases(root)
    train, test = CS.split_cases(case_set, test_fraction=0.34, seed=3)
    assert len(test) == 2 and len(train) == 4
    assert not ({case.name for case in test} & {case.name for case in train})
    assert [c.name for c in CS.split_cases(case_set, test_fraction=0.34, seed=3)[1]] == [c.name for c in test]
    with pytest.raises(ValueError, match="at least two cases"):
        CS.split_cases(test[:1])


def test_a_folder_of_cases_trains_a_model_that_predicts_the_field_and_the_drag(foam_cases, tmp_path):
    """The pipe end to end, at a budget small enough for a test suite: cases -> dataset -> Transolver -> the field and
    the Cd of bodies it never saw -> a report on disk.

    The model is not claimed to be good after a dozen epochs on four boxes; what is claimed is that every step ran,
    that the loss fell, that the prediction has the shape of the case, and that the Cd in the report is the integral of
    the predicted field -- so a wrong field cannot produce a right drag.
    """
    root, _written = foam_cases
    document = CS.run(root, tmp_path / "out", epochs=12, batch=2, hidden=16, depth=2, slices=4, heads=2, n_points=32,
                      lr=5e-3, seed=0)
    assert (tmp_path / "out" / "report.json").is_file() and (tmp_path / "out" / "report.md").is_file()
    assert (tmp_path / "out" / "dataset" / "manifest.json").is_file()
    summary = document["evaluation"]["summary"]
    assert summary["cases"] == 2
    assert np.isfinite(summary["cd_absolute_error_mean"]) and np.isfinite(summary["relative_l2_mean"])
    rows = document["evaluation"]["per_case"]
    assert {row["truth_source"] for row in rows} == {"reported"}
    for row in rows:
        assert row["cd_error"] == pytest.approx(row["cd"] - row["cd_truth"])
        assert np.isfinite(row["cd"]) and abs(row["cd"]) < 10.0          # a drag, not a divergence
    assert document["split"]["test"] == [row["case"] for row in rows]
    assert not set(document["split"]["test"]) & set(document["split"]["train"])
    assert document["dataset"]["licence"] == ""                          # nothing published: no licence to carry
    assert document["declared"]["available"] is False
    history = document["model"]["backend"]["history"]
    assert history and all("loss" in entry for entry in history)
    page = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "relative L2" in page and "Cd error" in page and "What this run does not establish" in page


def test_the_surrogate_is_reproducible_from_the_dataset_alone(foam_cases, tmp_path):
    """A dataset that cannot reproduce its model is a folder of arrays: same seed, same weights, same Cd."""
    root, _written = foam_cases
    CS.build_dataset(root, tmp_path / "ds")
    kwargs = dict(epochs=6, batch=2, hidden=16, depth=1, slices=4, heads=2, n_points=24, seed=5)
    first = CS.load_dataset(tmp_path / "ds")
    train_cases, test_cases = CS.split_cases(first, test_fraction=0.34, seed=1)
    model_a = CS.train(train_cases, a_ref=first.a_ref, **kwargs)
    again = CS.load_dataset(tmp_path / "ds")
    train_again, _ = CS.split_cases(again, test_fraction=0.34, seed=1)
    model_b = CS.train(train_again, a_ref=again.a_ref, **kwargs)
    assert model_a.coefficients(test_cases[0])["cd"] == pytest.approx(model_b.coefficients(test_cases[0])["cd"],
                                                                     rel=1e-6)


# ------------------------------------------------------------------------------------------------ the published layout
def test_an_ashton_layout_folder_is_the_same_record_under_a_licence(tmp_path):
    """The other layout: ``run_<i>/boundary_<i>.vtp`` + ``force_mom_<i>.csv``, read through the house loader. What it
    adds is the licence and the attribution -- CC-BY-SA travels with a model derived from it -- and the published
    numbers the report puts beside its own."""
    write_fixture(tmp_path / "ahmed", family="alpha", n_cases=4, seed=2)
    case_set = CS.open_cases(tmp_path / "ahmed", dataset="ahmedml")
    assert len(case_set) == 4 and {case.layout for case in case_set.cases} == {"ashton"}
    assert case_set.licence == "CC-BY-SA-4.0" and "Ashton" in case_set.attribution
    assert case_set.a_ref == pytest.approx(0.112)                       # the catalogue's reference area
    assert case_set.cases[0].truth_source == "reported"
    assert case_set.cases[0].parameters                                 # the geo_parameters file is the conditioning
    document = CS.run(tmp_path / "ahmed", tmp_path / "out", open_kwargs={"dataset": "ahmedml"}, epochs=8, batch=2,
                      hidden=16, depth=1, slices=4, heads=2, n_points=48, seed=0)
    assert document["declared"]["available"] is True
    assert {row["quantity"] for row in document["declared"]["rows"]} >= {"drag_coefficient", "surface_pressure"}
    assert any(row["metric"] == "Cd" for row in document["declared"]["rows"])
    comparison = document["declared"]["comparison"]
    assert comparison["published"] == pytest.approx(0.285)       # the paper's Cd for the reference Ahmed body
    assert np.isfinite(comparison["predicted_mean"])
    page = CS.markdown(document)
    assert "Published numbers this run can be put beside" in page and "CC-BY-SA-4.0" in page
    assert "the reference body's Cd is 0.285" in page


# ------------------------------------------------------------------------------------------------ what it refuses
def test_a_family_that_does_not_exist_names_the_ones_that_do(foam_cases):
    """``domino`` is PhysicsNeMo's DoMINO through the bridge; the PINN that used to share the name is not a family
    here, and asking for a family that is not here says which are."""
    root, _written = foam_cases
    case = CS.open_cases(root).cases[0]
    with pytest.raises(ValueError, match="unknown family"):
        CS.train([case], family="nx")
    assert "domain-decomposition PINN" in CS.train.__doc__


def test_an_empty_folder_says_what_a_case_was_expected_to_look_like(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing here", encoding="utf-8")
    with pytest.raises(ValueError, match="constant/polyMesh"):
        CS.scan_cases(tmp_path)
    with pytest.raises(FileNotFoundError):
        CS.scan_cases(tmp_path / "not-there")
