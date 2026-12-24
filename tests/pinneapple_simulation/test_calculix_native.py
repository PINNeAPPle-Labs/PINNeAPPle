"""Generic checked CalculiX studies and native-deck fidelity; no surrogate fallback."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.calculix import (
    NativeCase,
    ThermalMaterial,
    TransientHeat,
    parse_native_frd,
    run_native_case,
    run_study,
)
from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable
from pinneapple_simulation.external_solvers.calculix.study import (
    Buckle,
    FEModel,
    Frequency,
    Heat,
    Material,
    Static,
)
from pinneapple_simulation.external_solvers.mesh_export import export_mesh

FIXTURE = Path(__file__).parents[1] / "fixtures" / "calculix_contact" / "fixture.frd"
REAL = pytest.mark.skipif(ccx_executable() is None, reason="native CalculiX executable required")


def box(nx=4, ny=1, nz=1, element="C3D8I", length=1.0, width=0.2, height=0.2):
    m = FEModel.from_box(length, width, height, nx, ny, nz, element)
    start = m.nodes_where(lambda X: X[:, 0] < 1e-9)
    end = m.nodes_where(lambda X: X[:, 0] > length - 1e-9)
    face = m.faces_where(lambda C: C[:, 0] > length - 1e-9)
    return m, start, end, face


def test_existing_contact_ascii_fixture_preserves_frames_and_components():
    f = parse_native_frd(FIXTURE.read_bytes())
    assert len(f.node_ids) == 54 and len(f.elements) == 16 and len(f.fields) == 16
    contacts = [block for block in f.fields if block.name == "CONTACT"]
    assert len(contacts) == 4
    assert contacts[0].components == ("COPEN", "CSLIP1", "CSLIP2", "CPRESS", "CSHEAR1", "CSHEAR2")
    assert contacts[0].abscissa == 0.25
    assert contacts[1].abscissa == 0.5
    d = f.field("DISP", 0)
    assert d.values.shape == (54, 3) and d.components == ("D1", "D2", "D3")
    np.testing.assert_array_equal(d.aligned(d.node_ids[::-1]), d.values[::-1])
    with pytest.raises(ValueError, match="missing node"):
        d.aligned(np.array([999999]))
    assert np.isnan(d.aligned(np.array([999999]), require_complete=False)).all()
    with pytest.raises(KeyError):
        f.field("ABSENT")


@pytest.mark.parametrize(
    "corruption",
    ["truncated", "duplicate", "unknown", "nan", "missing_component", "wrong_count", "binary"],
)
def test_parser_rejects_corrupted_native_frd(corruption):
    raw = FIXTURE.read_bytes()
    if corruption == "truncated":
        raw = raw.rsplit(b"9999", 1)[0]
    elif corruption == "binary":
        raw = raw.replace(b"CalculiX", b"CalculiX\x00", 1)
    else:
        lines = raw.decode().splitlines()
        idx = next(i for i, x in enumerate(lines) if x.startswith(" -4  DISP"))
        row = next(i for i in range(idx, len(lines)) if lines[i].startswith(" -1"))
        if corruption == "duplicate":
            lines[row + 1] = lines[row]
        elif corruption == "unknown":
            lines[row] = lines[row][:3] + f"{999999:10d}" + lines[row][13:]
        elif corruption == "nan":
            lines[row] = lines[row][:13] + f"{'NaN':>12}" + lines[row][25:]
        elif corruption == "missing_component":
            lines[row] = lines[row][:-12]
        elif corruption == "wrong_count":
            header = lines[idx - 1]
            lines[idx - 1] = header[:24] + f"{99:12d}" + header[36:]
        raw = ("\n".join(lines) + "\n").encode()
    with pytest.raises(ValueError):
        parse_native_frd(raw)


@pytest.mark.parametrize(
    "case",
    [
        NativeCase("*INCLUDE, INPUT=relative/mesh.inc\n", "SI"),
        NativeCase("*INCLUDE, INPUT=missing.inc\n", "SI"),
        NativeCase("*INCLUDE, INPUT=mesh.inc\n", "SI", {"mesh.inc": "*INCLUDE, INPUT=mesh.inc\n"}),
        NativeCase("*RESTART, READ\n", "SI"),
        NativeCase("*HEADING\n", "", {}),
        NativeCase("*HEADING\n", "SI", {"job.frd": "pretend result"}),
        NativeCase("*HEADING\n", "SI", {"../mesh.inc": "bad"}),
        NativeCase("*HEADING\n", "SI", job="../job"),
    ],
)
def test_undeclared_or_dangerous_file_references_fail_before_run(case, tmp_path):
    out = tmp_path / "must_not_exist"
    with pytest.raises(ValueError):
        run_native_case(case, out)
    assert not out.exists()


def test_native_backend_never_silently_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pinneapple_simulation.external_solvers.calculix.native.ccx_executable", lambda: None
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        run_native_case(NativeCase("*HEADING\n", "SI"), tmp_path / "unavailable")
    assert not (tmp_path / "unavailable").exists()
    with pytest.raises(ValueError, match="explicit docker image"):
        run_native_case(NativeCase("*HEADING\n", "SI"), tmp_path / "docker", backend="docker")


@pytest.mark.parametrize(
    "problem",
    [
        "bad_mesh",
        "bad_material",
        "invalid_node",
        "overlap",
        "bad_face",
        "zero_gravity",
        "heat_unanchored",
        "transient_no_capacity",
        "freq_no_density",
    ],
)
def test_typed_model_validates_before_execution(problem, tmp_path):
    m, root, tip, face = box()
    s = Static(fix=[(root, (1, 2, 3))], loads=[(tip, (100, 0, 0))])
    if problem == "bad_mesh":
        m.elements = m.elements.copy()
        m.elements[0, 0] = -1
    elif problem == "bad_material":
        m.material.nu = 0.5
    elif problem == "invalid_node":
        s.loads = [([0, 1000], (100, 0, 0))]
    elif problem == "overlap":
        s.prescribed = [(root, 1, 1.0)]
    elif problem == "bad_face":
        s.pressure = [((np.array([0]), np.array([7])), 1.0)]
    elif problem == "zero_gravity":
        s.gravity = (0, 0, 0)
    elif problem == "heat_unanchored":
        m.material.conductivity = 50
        s = Heat(body=100)
    elif problem == "transient_no_capacity":
        m.material.conductivity = 50
        s = TransientHeat(temperature=[(root, 300)])
    elif problem == "freq_no_density":
        m.material.density = None
        s = Frequency(2, fix=[(root, (1, 2, 3))])
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run_study(m, s, out, units="SI")
    assert not out.exists()


@REAL
@pytest.mark.parametrize(("E", "p", "element"), [(70e9, 500e3, "C3D8"), (210e9, 1e6, "C3D8I")])
def test_static_native_pressure_and_mesh_export(tmp_path, E, p, element):
    m, root, _, face = box(nx=5, ny=2, nz=2, element=element)
    m.material = Material("mat", E, 0.0)
    result = run_study(
        m, Static(fix=[(root, (1, 2, 3))], pressure=[(face, -p)]), tmp_path / "axial", units="SI"
    )
    u = result.array("DISP")
    np.testing.assert_allclose(u[:, 0], p / E * result.frd.coordinates[:, 0], rtol=2e-5, atol=1e-12)
    np.testing.assert_allclose(result.array("STRESS")[:, 0], p, rtol=6e-5)
    root_mask = result.frd.coordinates[:, 0] < 1e-9
    np.testing.assert_allclose(result.array("FORC")[root_mask, 0].sum(), -p * 0.2**2, rtol=2e-5)
    assert result.manifest["returncode"] == 0 and result.manifest["solver_version"]
    for filename, digest in result.manifest["input_sha256"].items():
        assert hashlib.sha256((result.workdir / filename).read_bytes()).hexdigest() == digest
    for filename, digest in result.manifest["artifact_sha256"].items():
        assert hashlib.sha256((result.workdir / filename).read_bytes()).hexdigest() == digest
    dataset = result.to_mesh_dataset({"DISP": -1, "STRESS": -1})
    assert len(dataset.cells) == len(m.elements)
    assert dataset.fields["STRESS"].units == "Pa"
    artifact = export_mesh(dataset, tmp_path / "export", format="structured_array")
    with np.load(artifact["data"]) as values:
        np.testing.assert_array_equal(values["field_DISP"], u)
    with pytest.raises(FileExistsError):
        run_study(m, Static(fix=[(root, (1, 2, 3))]), result.workdir, units="SI")


@REAL
def test_static_native_tetra_and_gravity(tmp_path):
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    m = FEModel(X, np.array([[0, 1, 2, 3]]), "C3D4", Material("mat", E=10e9, nu=0.0))
    f = 1000.0
    r = run_study(
        m,
        Static(fix=[([0, 2, 3], (1, 2, 3))], loads=[([1], (f, 0, 0))]),
        tmp_path / "tet",
        units="SI",
    )
    tip = np.argmax(r.frd.coordinates[:, 0])
    assert r.array("DISP")[tip, 0] == pytest.approx(f * 6 / m.material.E, rel=3e-5)
    assert r.to_mesh_dataset({"DISP": -1}).cells[0][0] == "tetra"
    m, root, _, _ = box(nx=20)
    m.material = Material("mat", E=70e9, nu=0.0, density=2700)
    r = run_study(
        m, Static(fix=[(root, (1, 2, 3))], gravity=(9.81, 0, 0)), tmp_path / "gravity", units="SI"
    )
    tip = r.frd.coordinates[:, 0] > 1 - 1e-9
    assert np.mean(r.array("DISP")[tip, 0]) == pytest.approx(2700 * 9.81 / (2 * 70e9), rel=3e-5)


@REAL
def test_steady_thermal_film_and_volumetric_source(tmp_path):
    m, root, _, face = box(nx=24)
    m.material = Material(conductivity=5.0)
    r = run_study(
        m,
        Heat(temperature=[(root, 300)], film=[(face, (350, 20))], body=100, initial=300),
        tmp_path / "thermal",
        units="SI",
    )
    x = r.frd.coordinates[:, 0]
    np.testing.assert_allclose(r.array("NDTEMP")[:, 0], 300 + 52 * x - 10 * x * x, atol=2e-3)
    assert r.field("FLUX").values.shape[1] == 3


@REAL
@pytest.mark.parametrize("diffusivity", [0.05, 0.1])
def test_transient_heat_independent_fourier_series_and_increments(tmp_path, diffusivity):
    # Dirichlet slab, initially cold: T=300+100[x+sum 2*(-1)^n/(n*pi)*sin(n*pi*x)*exp(-n^2*pi^2*a*t)].
    m, root, tip, _ = box(nx=40)
    m.material = ThermalMaterial(conductivity=diffusivity * 10000, density=1000, specific_heat=10)
    step = TransientHeat(
        temperature=[(root, 300), (tip, 400)],
        initial=300,
        period=1.0,
        initial_increment=0.01,
        min_increment=0.001,
        max_increment=0.02,
    )
    r = run_study(m, step, tmp_path / "transient", units="SI")
    records = [f for f in r.frd.fields if f.name == "NDTEMP"]
    assert len(records) > 20 and records[-1].abscissa == pytest.approx(1)
    assert all(a.abscissa < b.abscissa for a, b in zip(records, records[1:], strict=False))
    x = r.frd.coordinates[:, 0]
    for rec in (records[len(records) // 2], records[-1]):
        n = np.arange(1, 101)[:, None]
        truth = 300 + 100 * (
            x
            + np.sum(
                2
                * (-1.0) ** n
                / (n * np.pi)
                * np.sin(n * np.pi * x)
                * np.exp(-n * n * np.pi**2 * diffusivity * rec.abscissa),
                axis=0,
            )
        )
        rms = np.sqrt(np.mean((rec.aligned(r.frd.node_ids)[:, 0] - truth) ** 2))
        assert rms < 0.6, rms


@REAL
def test_frequency_and_buckling_against_slender_beam(tmp_path):
    m, root, tip, _ = box(nx=20, ny=2, nz=4, width=0.05, height=0.1)
    m.material = Material(E=210e9, nu=0.3, density=7850)
    f = run_study(m, Frequency(2, fix=[(root, (1, 2, 3))]), tmp_path / "modal", units="SI")
    moment = 0.1 * 0.05**3 / 12
    exact = 1.875104**2 / (2 * math.pi) * math.sqrt(210e9 * moment / (7850 * 0.05 * 0.1))
    assert f.modal_frequencies()[0] == pytest.approx(exact, rel=0.02)
    assert len([field for field in f.frd.fields if field.name == "DISP"]) == 2
    r = run_study(
        m,
        Buckle(1, fix=[(root, (1, 2, 3))], loads=[(tip, (-1.0, 0, 0))]),
        tmp_path / "buckle",
        units="SI",
    )
    exact = math.pi**2 * 210e9 * moment / 4
    assert r.buckling_factors()[0] == pytest.approx(exact, rel=0.03)
    with pytest.raises(ValueError, match="frequency table"):
        r.modal_frequencies()


@REAL
def test_native_multimaterial_multistep_include_and_sparse_ids(tmp_path):
    # Native keywords, not FEModel.deck's single material/single step approximation.
    m, root, tip, _ = box(nx=2, length=2, width=1, height=1, element="C3D8")
    ids = np.arange(len(m.nodes)) * 37 + 10001
    lines = ["*NODE, NSET=NALL"]
    lines.extend(f"{ids[i]}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(m.nodes))
    for i, e in enumerate(m.elements):
        lines.extend(
            [
                f"*ELEMENT, TYPE=C3D8, ELSET=REGION{i}",
                f"{100 * (i + 1)}, " + ", ".join(map(str, ids[e])),
            ]
        )
    deck = ["*HEADING", "two material bars", "*INCLUDE, INPUT=mesh.inc"]
    for i, E in enumerate((1e9, 2e9)):
        deck.extend(
            [
                f"*MATERIAL, NAME=M{i}",
                "*ELASTIC",
                f"{E}, 0",
                f"*SOLID SECTION, ELSET=REGION{i}, MATERIAL=M{i}",
            ]
        )
    deck.append("*BOUNDARY")
    deck.extend(f"{ids[n]}, 1, 3, 0" for n in root)
    for load in (1000, 2000):
        deck.extend(["*STEP", "*STATIC", "*CLOAD, OP=NEW"])
        deck.extend(f"{ids[n]}, 1, {load / len(tip)}" for n in tip)
        deck.extend(["*NODE FILE", "U, RF", "*EL FILE", "S", "*END STEP"])
    p = tmp_path / "bar.inp"
    p.write_text("\n".join(deck) + "\n")
    mesh = tmp_path / "mesh.inc"
    mesh.write_text("\n".join(lines) + "\n")
    case = NativeCase.from_path(
        p, units="SI", companions={"mesh.inc": mesh}, required_fields=("DISP", "STRESS")
    )
    r = run_native_case(case, tmp_path / "run")
    assert (r.workdir / p.name).read_bytes() == p.read_bytes()
    assert (r.workdir / "mesh.inc").read_bytes() == mesh.read_bytes()
    assert set(r.frd.node_ids) == set(ids)
    disps = [block for block in r.frd.fields if block.name == "DISP"]
    assert len(disps) == 2 and disps[0].pstep[-1] != disps[1].pstep[-1]
    at_tip = r.frd.coordinates[:, 0] > 2 - 1e-9
    for block, load in zip(disps, (1000, 2000), strict=True):
        exact = load * (1 / 1e9 + 1 / 2e9)
        np.testing.assert_allclose(block.aligned(r.frd.node_ids)[at_tip, 0], exact, rtol=3e-5)


@REAL
def test_required_missing_field_records_failure(tmp_path):
    m, root, tip, _ = box()
    case = NativeCase(
        m.deck(Static(fix=[(root, (1, 2, 3))], loads=[(tip, (1000, 0, 0))])),
        "SI",
        required_fields=("NO_SUCH_FIELD",),
    )
    out = tmp_path / "missing"
    with pytest.raises(ValueError, match="required result fields absent"):
        run_native_case(case, out)
    manifest = json.loads((out / "run.json").read_text())
    assert manifest["status"] == "failed" and (out / "solver.log").exists()
    assert "job.frd" in manifest["artifact_sha256"]


@REAL
def test_native_prescribed_displacement_and_elastoplastic_material(tmp_path):
    m, root, tip, _ = box(nx=4)
    m.material = Material(E=210e9, nu=0.0, plastic=[(100e6, 0.0), (110e6, 0.01)])
    r = run_study(
        m,
        Static(fix=[(root, (1, 2, 3))], prescribed=[(tip, 1, 0.01)]),
        tmp_path / "plastic",
        units="SI",
    )
    # Independent uniaxial bilinear-hardening idealization; small deviations
    # from transverse constraint near the root and finite native increments.
    exact = (100e6 + 1e9 * 0.01) / (1 + 1e9 / 210e9)
    assert np.median(r.array("STRESS")[:, 0]) == pytest.approx(exact, rel=0.01)
    at_tip = r.frd.coordinates[:, 0] > 1 - 1e-9
    np.testing.assert_allclose(r.array("DISP")[at_tip, 0], 0.01, atol=1e-7)
    assert len([field for field in r.frd.fields if field.name == "DISP"]) > 1
    assert np.isfinite(r.array("PE")).all()
