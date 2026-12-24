"""Parameterized native OpenFOAM tests; real execution when runtime is present."""
import shutil

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.openfoam import (
    BoundaryValue,
    BoxMesh,
    BoxNumerics,
    HeatBox,
    LaminarFlowBox,
    NativeField,
    NativeOpenFOAMConfig,
    run_native_openfoam,
    run_openfoam_box,
    write_openfoam_box,
)
from pinneapple_simulation.external_solvers.openfoam.native_case import _read_vol

_NATIVE = pytest.mark.skipif(
    not all(shutil.which(app) for app in ("blockMesh", "checkMesh", "postProcess", "simpleFoam", "icoFoam", "laplacianFoam")),
    reason="native OpenFOAM runtime not available",
)


def heat_box(*, nx=12, alpha=0.1, graded=False):
    mesh = BoxMesh((1, .5, .1), (nx, 4, 1), origin=(2, 3, 0),
                   empty_axis="z", grading=(1.5 if graded else 1, 1, 1))
    bc = {p: BoundaryValue("zeroGradient") for p in mesh.active_patches}
    bc["xmin"] = BoundaryValue("fixedValue", 300)
    bc["xmax"] = BoundaryValue("fixedValue", 350)
    return HeatBox(mesh, BoxNumerics(10, .1, 50), alpha, bc, 300)


def cavity_box(*, transient=False, viscosity=.01, velocity=.1):
    mesh = BoxMesh((1, 1, .1), (12, 12, 1), wall_patches=("xmin", "xmax", "ymin", "ymax"), empty_axis="z")
    u = {p: BoundaryValue("fixedValue", (0., 0., 0.)) for p in mesh.active_patches}
    u["ymax"] = BoundaryValue("fixedValue", (velocity, 0., 0.))
    p = {name: BoundaryValue("zeroGradient") for name in mesh.active_patches}
    numerics = BoxNumerics(.2, .01, 10) if transient else BoxNumerics(500, 1, 500)
    return LaminarFlowBox(mesh, numerics, viscosity, u, p, solver="icoFoam" if transient else "simpleFoam")


def test_invalid_configuration(tmp_path):
    with pytest.raises(ValueError, match="empty axis"):
        BoxMesh((1, 1, 1), (8, 8, 2), empty_axis="z")
    with pytest.raises(ValueError, match="write interval"):
        BoxNumerics(1, .1, 4)
    with pytest.raises(ValueError, match="application"):
        NativeOpenFOAMConfig("bash", (NativeField("T"),), 1, "time")
    with pytest.raises(ValueError, match="simple OpenFOAM name"):
        NativeField("../U")
    with pytest.raises(ValueError, match="trusted_case"):
        run_native_openfoam(tmp_path, NativeOpenFOAMConfig("laplacianFoam", (NativeField("T"),), 1, "time"))


def test_generated_native_case_non_destructive(tmp_path):
    source = tmp_path / "case"
    box = heat_box(graded=True)
    write_openfoam_box(source, box)
    mesh = (source / "system/blockMeshDict").read_text()
    assert "simpleGrading (1.5 1 1)" in mesh
    assert "zmin { type empty" in mesh
    assert "DT [0 2 -1 0 0 0 0] 0.1" in (source / "constant/transportProperties").read_text()
    with pytest.raises(ValueError, match="new or empty"):
        write_openfoam_box(source, box)
    with pytest.raises(ValueError, match="endTime"):
        run_native_openfoam(source, NativeOpenFOAMConfig("laplacianFoam", (NativeField("T"),), 1, "time"), trusted_case=True)


def test_strict_field(tmp_path):
    field = tmp_path / "T"
    head = "FoamFile { version 2.0; format ascii; class volScalarField; object T; }\ndimensions [0 0 0 1 0 0 0];\n"
    field.write_text(head + "internalField uniform 4;")
    arr, dims = _read_vol(field, 3)
    np.testing.assert_equal(arr, np.full((3, 1), 4.))
    assert dims == (0, 0, 0, 1, 0, 0, 0)
    field.write_text(head + "internalField uniform nan;")
    with pytest.raises(ValueError, match="non-finite"):
        _read_vol(field, 3)
    field.write_text(head + "internalField nonuniform List<scalar> 2 (1 2);")
    with pytest.raises(ValueError, match="cell count"):
        _read_vol(field, 3)


@_NATIVE
@pytest.mark.parametrize(("nx", "alpha", "graded"), [(12, .1, False), (18, .2, True)])
def test_native_heat_diffusion(nx, alpha, graded):
    out = run_openfoam_box(heat_box(nx=nx, alpha=alpha, graded=graded), sample_times="all")
    assert out.completed and out.steady_converged is None
    assert out.fields["T"].shape == (2, nx * 4, 1)
    np.testing.assert_allclose(out.times, [5, 10])
    exact = 300 + 50 * (out.cell_centres[:, 0] - 2)
    err = np.max(np.abs(exact - out.fields["T"][-1, :, 0]))
    assert err < .01
    assert out.dimensions["T"] == (0, 0, 0, 1, 0, 0, 0)
    assert out.provenance["input_sha256"] and out.provenance["output_sha256"]
    print(f"heat nx={nx} alpha={alpha} graded={graded} max error={err}")


@_NATIVE
def test_native_transient_cavity():
    out = run_openfoam_box(cavity_box(transient=True), sample_times="all")
    assert out.completed and out.steady_converged is None
    np.testing.assert_allclose(out.times, [.1, .2])
    assert out.fields["U"].shape == (2, 144, 3)
    # Lid motion is transmitted into the domain, not a zero placeholder.
    assert np.max(out.fields["U"][-1, :, 0]) > .01
    np.testing.assert_allclose(out.fields["U"][:, :, 2], 0, atol=1e-10)
    print("transient cavity max Ux", out.fields["U"][-1, :, 0].max())


@_NATIVE
def test_native_steady_cavity():
    out = run_openfoam_box(cavity_box())
    assert out.completed and out.steady_converged
    assert out.fields["U"].shape == (1, 144, 3)
    assert np.max(out.fields["U"][0, :, 0]) > .02
    assert np.min(out.fields["U"][0, :, 0]) < -.005
    print("steady cavity max/min Ux, iterations", out.fields["U"][0, :, 0].max(),
          out.fields["U"][0, :, 0].min(), out.times)


@_NATIVE
def test_native_3d_pressure_driven_channel():
    mesh = BoxMesh((1., .25, .3), (18, 6, 6), wall_patches=("ymin", "ymax", "zmin", "zmax"))
    u = {p: BoundaryValue("fixedValue", (0., 0., 0.)) for p in mesh.wall_patches}
    p = {name: BoundaryValue("zeroGradient") for name in mesh.wall_patches}
    u.update(xmin=BoundaryValue("zeroGradient"), xmax=BoundaryValue("zeroGradient"))
    p.update(xmin=BoundaryValue("fixedValue", .04), xmax=BoundaryValue("fixedValue", 0.))
    box = LaminarFlowBox(mesh, BoxNumerics(600, 1, 600, convection="upwind"), .02, u, p)
    out = run_openfoam_box(box)
    assert out.completed and out.steady_converged
    assert out.fields["U"].shape == (1, 648, 3)
    np.testing.assert_allclose(out.cell_volumes.sum(), .075, rtol=1e-10)
    assert out.fields["U"][0, :, 0].mean() > 0
    assert np.all(np.isfinite(out.fields["p"]))
    sample = out.to_upd(field_units={"U": "m/s", "p": "m^2/s^2"})
    assert sample.is_mesh() and sample.state["U"].shape == (648, 3)
    assert sample.schema["native_si_dimensions"]["p"] == (0, 2, -2, 0, 0, 0, 0)
    print("3D pressure driven mean Ux, iterations", out.fields["U"][0, :, 0].mean(), out.times)


@_NATIVE
def test_existing_mesh_native_binary_case(tmp_path):
    import subprocess
    source = tmp_path / "case"
    box = heat_box(nx=8)
    write_openfoam_box(source, box)
    path = source / "system/controlDict"
    path.write_text(path.read_text().replace("writeFormat ascii", "writeFormat binary"))
    subprocess.run(["blockMesh", "-case", str(source)], capture_output=True, check=True)
    # No solver or output writes into the source.
    before = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    cfg = NativeOpenFOAMConfig("laplacianFoam", (NativeField("T", 1, (0, 0, 0, 1, 0, 0, 0)),),
                               10, "time", mesh="existing")
    out = run_native_openfoam(source, cfg, trusted_case=True)
    after = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert before == after
    assert out.fields["T"].shape == (1, 32, 1)
    np.testing.assert_allclose(out.cell_volumes.sum(), .05, rtol=1e-10)
    assert out.provenance["mesh"] == "existing"


def test_tetrahedron_planar_geometry(tmp_path):
    from pinneapple_simulation.external_solvers.openfoam.planar_mesh import planar_cell_geometry
    def write(name, klass, content):
        (tmp_path / name).write_text(
            f"FoamFile {{format ascii; class {klass}; object {name};}}\n{content}\n")
    # Translated skew tetrahedron with outward-wound triangular faces.
    pts = [(3, 2, 1), (5, 2, 1), (4, 5, 1), (3, 2, 5)]
    write("points", "vectorField", "4 (" + " ".join("(" + " ".join(map(str, p)) + ")" for p in pts) + ")")
    write("faces", "faceList", "4 (3(0 2 1) 3(0 1 3) 3(0 3 2) 3(1 2 3))")
    write("owner", "labelList", "4 (0 0 0 0)")
    write("neighbour", "labelList", "0 ()")
    c, v = planar_cell_geometry(tmp_path, 1)
    np.testing.assert_allclose(c[0], np.array(pts).mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(v, [4.], rtol=1e-12)


@_NATIVE
@pytest.mark.skipif(not shutil.which("pimpleFoam"), reason="pimpleFoam not installed")
def test_pimple_transient_cavity():
    from dataclasses import replace
    box = cavity_box(transient=True, viscosity=.015, velocity=.15)
    box = replace(box, solver="pimpleFoam", numerics=replace(box.numerics, outer_correctors=2))
    out = run_openfoam_box(box, sample_times="all")
    np.testing.assert_allclose(out.times, [.1, .2])
    assert out.completed and out.steady_converged is None
    assert out.fields["U"][-1, :, 0].max() > .01
    print("pimpleFoam cavity max Ux", out.fields["U"][-1, :, 0].max())


@_NATIVE
@pytest.mark.skipif(not shutil.which("scalarTransportFoam"), reason="scalarTransportFoam not installed")
def test_prepared_scalar_advection_diffusion(tmp_path):
    from dataclasses import replace

    from pinneapple_simulation.external_solvers.openfoam.box_cases import U_DIM, _field
    source = tmp_path / "case"
    box = heat_box(nx=24, alpha=.2)
    box = replace(box, numerics=BoxNumerics(15, .1, 50))
    write_openfoam_box(source, box)
    # Prepared native case may use other stock application dictionaries.
    # Add prescribed uniform convection and its requested div scheme.
    control = source / "system/controlDict"
    control.write_text(control.read_text().replace("laplacianFoam", "scalarTransportFoam"))
    schemes = source / "system/fvSchemes"
    schemes.write_text(schemes.read_text().replace("default none;", "default none; div(phi,T) Gauss linear;"))
    solution = source / "system/fvSolution"
    solution.write_text(solution.read_text().replace("solver PCG; preconditioner DIC;", "solver PBiCGStab; preconditioner DILU;"))
    ubc = {name: BoundaryValue("fixedValue", (.1, 0., 0.)) for name in box.mesh.active_patches}
    (source / "0/U").write_text(_field(box.mesh, "U", U_DIM, (.1, 0., 0.), ubc))
    cfg = NativeOpenFOAMConfig("scalarTransportFoam", (NativeField("T", 1),), 15, "time")
    out = run_native_openfoam(source, cfg, trusted_case=True)
    peclet = .1 / .2
    x = out.cell_centres[:, 0] - 2
    exact = 300 + 50 * np.expm1(peclet * x) / np.expm1(peclet)
    err = np.max(np.abs(out.fields["T"][0, :, 0] - exact))
    print("scalarTransportFoam maximum error K", err)
    assert err < .02


@_NATIVE
def test_steady_nonconvergence_fails_closed():
    from dataclasses import replace

    from pinneapple_simulation.external_solvers.generic_contract import SimulationError
    box = cavity_box()
    box = replace(box, numerics=BoxNumerics(1, 1, 1, residual_control=1e-12))
    with pytest.raises(SimulationError, match="did not report convergence"):
        run_openfoam_box(box)


@_NATIVE
def test_mixed_boundary_heat_gradient():
    from dataclasses import replace
    box = heat_box(nx=16, alpha=.2)
    bc = dict(box.temperature)
    bc["xmax"] = BoundaryValue("fixedGradient", 10.)
    box = replace(box, temperature=bc, numerics=BoxNumerics(40, .2, 100))
    out = run_openfoam_box(box)
    exact = 300 + 10 * (out.cell_centres[:, 0] - 2)
    err = np.max(np.abs(out.fields["T"][0, :, 0] - exact))
    print("mixed heat BC max error K", err)
    assert err < .01
