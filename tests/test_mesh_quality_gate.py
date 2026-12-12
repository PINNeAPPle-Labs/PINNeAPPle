"""The mesh quality gate, the mesh-independence study and the hashed manifest (#2024).

The ``checkMesh`` logs under ``tests/fixtures/mesh`` are not written by hand: each is the tail of a real
``checkMesh`` (OpenFOAM v2606, macOS) run on a case built here with :class:`Caixa` + :func:`dict_blockmesh` --

* ``checkmesh_good.log`` -- an 8 x 8 x 8 box of unit cells: ``Mesh OK.``, non-orthogonality 0, skewness 0;
* ``checkmesh_aspect_ratio.log`` -- 100 cells of 10 x 0.005 x 0.005 m (aspect ratio 2000): ``***High aspect ratio
  cells found``, ``Failed 1 mesh checks.``;
* ``checkmesh_skew.log`` -- the same unit cube sheared by 10 m in x, which gives ``Max non-orthogonality = 84.29``
  with 200 severely non-orthogonal faces and ``***Max skewness = 10``.

They are committed as text so the parser is tested on what OpenFOAM actually prints without an OpenFOAM install;
``test_a_coarse_blockmesh_case_is_meshed_and_gated_live`` is the test that runs the real binaries when they exist.
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

from pinneapple_data.cae.quality import METRICS
from pinneapple_simulation.meshing import (
    DEFAULT_LIMITS,
    Caixa,
    Limit,
    MeshQualityError,
    MeshQualityGate,
    build_manifest,
    dict_blockmesh,
    file_record,
    load_manifest,
    manifest_digest,
    mesh_independence,
    physical_groups,
    report_from_checkmesh,
    report_from_gmsh,
    report_from_mesh,
    tem,
    verify_manifest,
    write_manifest,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "mesh")


def log(name: str) -> str:
    return os.path.join(FIXTURES, name)


# ---------------------------------------------------------------------------------- the limits are the library's
def test_the_default_limits_are_the_metric_table_not_a_second_opinion():
    """Every threshold the gate applies already exists in ``pinneapple_data.cae.quality.METRICS``, with its source."""
    for key in ("non_orthogonality", "skewness", "aspect_ratio", "scaled_jacobian", "element_skewness", "edge_ratio"):
        limit = DEFAULT_LIMITS[key]
        assert (limit.warn, limit.fail, limit.better) == (METRICS[key]["warn"], METRICS[key]["fail"],
                                                          METRICS[key]["better"]), key
        assert limit.source and limit.what, key


def test_the_element_quality_limit_is_the_one_generate_mesh_uses():
    """``minSICN`` is the one metric the table does not carry; the gate must not disagree with the mesher about it."""
    from pinneapple_design.geometry.mesh.generate import SICN_WARN

    assert DEFAULT_LIMITS["element_quality"].warn == SICN_WARN
    assert DEFAULT_LIMITS["element_quality"].better == "high"


# ---------------------------------------------------------------------------------- the gate decides
def test_a_healthy_checkmesh_report_passes():
    report = report_from_checkmesh(log("checkmesh_good.log"))
    decision = MeshQualityGate().check(report)
    assert decision.verdict == "pass", decision.explain()
    assert decision.ok and not decision.failed
    assert report["n_cells"] == 512 and report["n_nodes"] == 729
    assert report["checks"]["mesh_ok"] is True


def test_the_gate_fails_a_mesh_openfoam_rejected_even_when_the_maxima_look_small():
    """The aspect-ratio case: 2000 is above checkMesh's 1000, and checkMesh says so -- the gate must not overrule it."""
    report = report_from_checkmesh(log("checkmesh_aspect_ratio.log"))
    decision = MeshQualityGate().check(report)
    assert decision.verdict == "fail"
    failing = {f.metric for f in decision.failed}
    assert "failed_checks" in failing
    assert report["metrics"]["aspect_ratio"] == pytest.approx(2000.0)


def test_the_gate_fails_a_skewed_mesh_on_the_metric_itself():
    """The skewed box: 84.3 deg non-orthogonality and skewness 10 pass the library limits (85 and 20), so a gate
    written for a solver that tolerates less has to fail it on the metric, not only on checkMesh's verdict."""
    report = report_from_checkmesh(log("checkmesh_skew.log"))
    assert report["metrics"]["non_orthogonality"] == pytest.approx(84.2894, abs=1e-4)
    assert report["metrics"]["skewness"] == pytest.approx(10.0)
    loose = MeshQualityGate().check(report)
    assert "skewness" not in {f.metric for f in loose.failed}          # inside the library's own limits
    strict = MeshQualityGate({"skewness": Limit(warn=4.0, fail=8.0, better="low")}).check(report)
    assert strict.verdict == "fail"
    assert {"skewness", "failed_checks"} <= {f.metric for f in strict.failed}
    assert "[skewness] = 10" in strict.explain()


def test_require_raises_and_carries_every_finding():
    gate = MeshQualityGate()
    with pytest.raises(MeshQualityError) as exc:
        gate.require(report_from_checkmesh(log("checkmesh_aspect_ratio.log")))
    assert exc.value.decision.verdict == "fail"
    assert "aspect_ratio" in str(exc.value)
    ok = gate.require(report_from_checkmesh(log("checkmesh_good.log")))
    assert ok.ok


def test_an_empty_report_is_a_review_and_not_a_pass():
    """"Não sei" is not "está bom": a report with nothing measured cannot pass."""
    decision = MeshQualityGate().check({"mesher": "nothing", "metrics": {}})
    assert decision.verdict == "review"
    assert "no metric was measured" in decision.note
    assert decision.findings == ()


def test_a_required_metric_nobody_measured_is_a_review():
    report = report_from_checkmesh(log("checkmesh_good.log"))
    decision = MeshQualityGate(require=("watertight",)).check(report)
    assert decision.verdict == "review"
    assert "watertight" in decision.note
    # and a metric that is required *and* measured does not change a pass
    assert MeshQualityGate(require=("skewness",)).check(report).verdict == "pass"


def test_a_missing_boundary_tag_fails_the_gate():
    report = report_from_checkmesh(log("checkmesh_good.log"))
    assert report["boundary_tags"] == ["xmin_contorno", "xmax_contorno", "ymin_contorno", "ymax_contorno",
                                       "zmin_parede", "zmax_contorno"]
    passes = MeshQualityGate(require_tags=("zmin_parede",)).check(report)
    assert passes.verdict == "pass"
    fails = MeshQualityGate(require_tags=("inlet", "outlet")).check(report)
    assert fails.verdict == "fail"
    finding = next(f for f in fails.failed if f.metric == "boundary_tags")
    assert finding.value == report["boundary_tags"] and "missing ['inlet', 'outlet']" in finding.note


def test_from_snappy_agrees_with_the_dictionary():
    from pinneapple_simulation.meshing import Geometria, SnappyConfig

    cfg = SnappyConfig(geometrias=[Geometria("canal", "canal.stl")], qualidade={
        "maxNonOrtho": 60.0, "maxBoundarySkewness": 12.0, "maxInternalSkewness": 4.0})
    gate = MeshQualityGate.from_snappy(cfg)
    assert gate.limits["non_orthogonality"].fail == 60.0
    assert gate.limits["skewness"].fail == 12.0
    assert gate.limits["non_orthogonality"].warn < gate.limits["non_orthogonality"].fail
    skewed = report_from_checkmesh(log("checkmesh_skew.log"))
    assert "non_orthogonality" in {f.metric for f in gate.check(skewed).failed}   # 84.3 deg > 60
    with pytest.raises(ValueError):
        MeshQualityGate.from_snappy(SnappyConfig(geometrias=[Geometria("canal", "canal.stl")], qualidade={}))


# ---------------------------------------------------------------------------------- the reports
def test_a_text_that_is_not_a_checkmesh_log_is_refused():
    with pytest.raises(ValueError, match="not a checkMesh log"):
        report_from_checkmesh("blockMesh: wrote 512 cells")


def test_report_from_checkmesh_accepts_a_path_or_the_text(tmp_path):
    text = open(log("checkmesh_good.log")).read()
    assert report_from_checkmesh(text)["metrics"]["skewness"] == 0.0
    p = tmp_path / "log.checkMesh"
    p.write_text(text)
    assert report_from_checkmesh(p)["n_cells"] == 512


def test_physical_groups_are_read_from_the_msh_file(tmp_path):
    msh = tmp_path / "mesh.msh"
    msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n"
                   '2 1 "wall"\n1 2 "inlet"\n$EndPhysicalNames\n$Nodes\n')
    groups = physical_groups(msh)
    assert groups == [{"dim": 2, "tag": 1, "name": "wall"}, {"dim": 1, "tag": 2, "name": "inlet"}]
    msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n")
    assert physical_groups(msh) == []
    msh.write_text('$PhysicalNames\n1\nnot a group line\n$EndPhysicalNames\n')
    with pytest.raises(ValueError, match="expected"):
        physical_groups(msh)
    with pytest.raises(FileNotFoundError):
        physical_groups(tmp_path / "nope.msh")


# a closed two-tetrahedron solid: the six boundary triangles of the bipyramid below
_BIPYRAMID = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
_TETS = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
_BOUNDARY = np.array([[0, 1, 3], [0, 2, 3], [1, 2, 3], [0, 1, 4], [0, 2, 4], [1, 2, 4]])


def test_report_from_mesh_closes_a_volume_and_rates_its_elements():
    report = report_from_mesh(_BIPYRAMID, {"tetra": _TETS}, name="bipyramid")
    assert report["metrics"]["watertight"] is True
    assert report["metrics"]["scaled_jacobian"] > 0
    assert report["checks"]["dim"] == 3 and report["n_cells"] == 2
    assert MeshQualityGate().check(report).verdict == "pass"


def test_report_from_mesh_fails_an_inverted_element():
    """One tetrahedron wound the wrong way round is an inverted element: no solver accepts it, and the gate must not
    average it away with the healthy one next to it."""
    torn = np.array([[0, 2, 1, 4], [0, 1, 2, 3]])              # the first one is inverted
    report = report_from_mesh(_BIPYRAMID, {"tetra": torn}, name="inverted")
    assert report["metrics"]["scaled_jacobian"] < 0
    assert report["checks"]["inverted_elements"] == 1
    decision = MeshQualityGate().check(report)
    assert decision.verdict == "fail"
    assert [f.metric for f in decision.failed] == ["scaled_jacobian"]
    assert "[scaled_jacobian] = -" in decision.explain()


def test_report_from_mesh_fails_a_surface_with_a_hole():
    """A missing triangle is a hole: a volume meshed from it leaks, and the watertight check is what says so."""
    closed = report_from_mesh(_BIPYRAMID, {"triangle": _BOUNDARY}, name="shell")
    assert closed["metrics"]["watertight"] is True
    assert MeshQualityGate().check(closed).verdict == "pass"
    holed = report_from_mesh(_BIPYRAMID, {"triangle": _BOUNDARY[:-1]}, name="shell-with-a-hole")
    assert holed["metrics"]["watertight"] is False
    assert holed["checks"]["open_edges"] == 3
    decision = MeshQualityGate().check(holed)
    assert decision.verdict == "fail"
    assert [f.metric for f in decision.failed] == ["watertight"]


def test_report_from_mesh_does_not_ask_a_planar_mesh_to_be_watertight():
    """A 2-D flow mesh has an open boundary by construction; failing it for that would fail every one of them."""
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    report = report_from_mesh(pts, {"triangle": tri}, name="square")
    assert "watertight" not in report["metrics"]
    assert report["checks"]["planar"] is True
    assert MeshQualityGate().check(report).verdict == "pass"


def test_report_from_gmsh_is_built_from_a_real_generate_mesh(tmp_path):
    pytest.importorskip("gmsh")
    from pinneapple_design.geometry.mesh.generate import generate_mesh

    out = generate_mesh("cylinder", [0.5, 2.0], h=0.2, out_dir=str(tmp_path / "mesh"))
    report = report_from_gmsh(out, name="cylinder")
    assert report["mesher"] == "gmsh" and report["n_cells"] == out["n_elements"]
    assert report["metrics"]["element_quality"] == pytest.approx(out["sicn_min"])
    assert report["metrics"]["edge_ratio"] == pytest.approx(out["aspect_ratio_max"])
    decision = MeshQualityGate().check(report)
    assert decision.verdict != "fail", decision.explain()
    assert report["boundary_tags"] == []          # generate_mesh defines no physical groups, and the report says so
    with pytest.raises(ValueError):
        report_from_gmsh({"dim": 3})


def test_generate_mesh_defines_physical_groups_and_the_gate_reads_them(tmp_path):
    """The physical groups of the ``.msh`` are the mesh's boundary tags: a case that names a patch needs them there."""
    pytest.importorskip("gmsh")
    import gmsh

    from pinneapple_design.geometry.mesh.generate import generate_mesh

    out = generate_mesh("box", [1, 1, 1], h=0.5)
    msh = tmp_path / "named.msh"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("named")
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        for dim, tag in gmsh.model.getEntities(2):
            gmsh.model.addPhysicalGroup(dim, [tag], 10 + tag)
        gmsh.model.setPhysicalName(2, 11, "inlet")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(msh))
    finally:
        gmsh.finalize()
    report = report_from_gmsh(out, msh=msh)
    assert "inlet" in report["boundary_tags"]
    assert MeshQualityGate(require_tags=("inlet",)).check(report).verdict == "pass"
    assert MeshQualityGate(require_tags=("outlet",)).check(report).verdict == "fail"


# ---------------------------------------------------------------------------------- the mesh-independence study
_CONVERGED = [{"name": "coarse", "cells": 8_000, "value": 7.62}, {"name": "medium", "cells": 64_000, "value": 7.20},
              {"name": "fine", "cells": 512_000, "value": 7.05}]


def test_mesh_independence_says_a_converged_family_matches_the_gci():
    study = mesh_independence(_CONVERGED, tolerance=0.05)
    assert study["classification"] == "converged" and study["adequate"] is True
    assert study["razoes"] == [pytest.approx(2.0), pytest.approx(2.0)]     # cells 8x -> h halves
    assert study["extrapolated"] == pytest.approx(7.133, abs=0.01)
    assert study["p"] == pytest.approx(1.48, abs=0.02)
    assert study["gci"] == pytest.approx(0.0148, abs=0.002)
    assert [lvl["name"] for lvl in study["levels"]] == ["coarse", "medium", "fine"]


def test_the_tolerance_decides_whether_the_same_family_is_adequate():
    """The same three numbers are a converged study to 5 % and not one to 1 %: the tolerance is the caller's."""
    loose = mesh_independence(_CONVERGED, tolerance=0.05)
    tight = mesh_independence(_CONVERGED, tolerance=0.01)
    assert loose["adequate"] is True
    assert tight["adequate"] is False and tight["classification"] == "not_converged"
    assert "GCI 1.5 %" in tight["note"]


def test_mesh_independence_names_the_coarsest_mesh_inside_the_tolerance():
    study = mesh_independence(_CONVERGED, tolerance=0.02)
    assert study["recommended"]["name"] == "medium"       # 0.9 % from the extrapolated value; the coarse is 6.8 %
    assert study["recommended"]["cells"] == 64_000
    assert study["recommended"]["error"] <= 0.02
    none = mesh_independence(_CONVERGED, tolerance=0.001)
    assert none["recommended"]["name"] == "fine" and "no mesh is within" in none["recommended"]["note"]


def test_mesh_independence_flags_oscillation_instead_of_averaging_it():
    study = mesh_independence([{"name": "coarse", "cells": 1_000, "value": 7.4},
                               {"name": "medium", "cells": 8_000, "value": 7.5},
                               {"name": "fine", "cells": 64_000, "value": 7.0}], tolerance=0.05)
    assert study["classification"] == "oscillatory" and study["adequate"] is False
    assert study["extrapolated"] is None
    assert "go up and down" in study["note"]


def test_two_meshes_that_agree_are_indistinguishable_not_a_gci():
    study = mesh_independence([{"name": "coarse", "cells": 1_000, "value": 7.60},
                               {"name": "medium", "cells": 8_000, "value": 7.05},
                               {"name": "fine", "cells": 64_000, "value": 7.05}], tolerance=0.05)
    assert study["classification"] == "indistinguishable" and study["gci"] == 0.0


def test_mesh_independence_takes_the_razoes_of_the_refinement_plan(tmp_path):
    """``estudo_de_refino`` writes the three cases and states their ratios; those ratios are the ones the study uses."""
    from pinneapple_simulation.meshing import estudo_de_refino

    case = tmp_path / "caso"
    (case / "system").mkdir(parents=True)
    (case / "system" / "snappyHexMeshDict").write_text("refinementSurfaces\n{\n  canal { level (2 3); }\n}\n")
    plan = estudo_de_refino(case, niveis=(0, 1, 2), destino=tmp_path / "família")
    assert plan["razoes"] == [2.0, 2.0]
    study = mesh_independence([{"name": "malha_0", "cells": 1_000, "value": 7.62},
                               {"name": "malha_1", "cells": 8_000, "value": 7.20},
                               {"name": "malha_2", "cells": 64_000, "value": 7.05}],
                              tolerance=0.05, razoes=plan["razoes"])
    assert study["razoes"] == plan["razoes"]
    assert study["classification"] == "converged"


def test_levels_and_tolerances_are_validated():
    with pytest.raises(ValueError, match="at least three"):
        mesh_independence(_CONVERGED[:2])
    with pytest.raises(ValueError, match="tolerance"):
        mesh_independence(_CONVERGED, tolerance=1.5)
    with pytest.raises(ValueError, match="no 'value'"):
        mesh_independence([{"name": "a", "cells": 1}, {"name": "b", "cells": 2}, {"name": "c", "cells": 3}])
    with pytest.raises(ValueError, match="distinct"):
        mesh_independence([{"name": "a", "cells": 1_000, "value": 1}, {"name": "a", "cells": 2_000, "value": 2},
                           {"name": "c", "cells": 4_000, "value": 3}])
    with pytest.raises(ValueError, match="ratios"):
        mesh_independence(_CONVERGED, razoes=[2.0])


# ---------------------------------------------------------------------------------- the manifest
def _case(tmp_path):
    """A miniature mesher output: one input geometry, one output mesh."""
    (tmp_path / "box.step").write_text("ISO-10303-21;\n")
    (tmp_path / "mesh.msh").write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n")
    return tmp_path / "box.step", tmp_path / "mesh.msh"


def test_the_manifest_hashes_the_inputs_and_the_outputs(tmp_path):
    src, msh = _case(tmp_path)
    report = report_from_checkmesh(log("checkmesh_good.log"))
    manifest = build_manifest("unit-box", mesher="gmsh", inputs=[src], outputs=[msh],
                              parameters={"h": 0.1, "dim": 3}, report=report,
                              decision=MeshQualityGate().check(report),
                              roles={str(msh): "mesh"}, created="2026-12-11T00:00:00+00:00")
    assert manifest["manifest_version"] == 1 and manifest["created"] == "2026-12-11T00:00:00+00:00"
    assert manifest["inputs"][0]["sha256"].startswith("sha256:")
    assert manifest["outputs"][0]["role"] == "mesh" and manifest["outputs"][0]["bytes"] == len(msh.read_bytes())
    assert manifest["decision"]["verdict"] == "pass"
    assert manifest["provenance"]["solver"] == "gmsh" and manifest["provenance"]["seed"] == "deterministic"
    assert manifest["provenance"]["mesh"]["cells"] == 512
    assert verify_manifest(manifest) == []
    json.dumps(manifest)                     # it is JSON, with no numpy scalar left inside


def test_verify_manifest_notices_a_file_that_changed(tmp_path):
    src, msh = _case(tmp_path)
    manifest = build_manifest("unit-box", mesher="gmsh", inputs=[src], outputs=[msh])
    assert verify_manifest(manifest) == []
    msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\nextra\n")
    problems = verify_manifest(manifest)
    assert len(problems) == 1 and "changed since it was hashed" in problems[0]
    msh.unlink()
    assert "is gone" in verify_manifest(manifest)[0]


def test_the_digest_covers_the_whole_manifest(tmp_path):
    src, msh = _case(tmp_path)
    a = build_manifest("unit-box", mesher="gmsh", inputs=[src], outputs=[msh], parameters={"h": 0.1})
    b = build_manifest("unit-box", mesher="gmsh", inputs=[src], outputs=[msh], parameters={"h": 0.2})
    assert a["digest"] != b["digest"]
    assert manifest_digest(a) == a["digest"]
    edited = dict(a, mesher="snappyHexMesh")
    assert "the digest does not match" in " ".join(verify_manifest(edited))


def test_a_manifest_round_trips_and_a_foreign_json_is_refused(tmp_path):
    src, msh = _case(tmp_path)
    manifest = build_manifest("unit-box", mesher="gmsh", inputs=[src], outputs=[msh])
    path = write_manifest(manifest, tmp_path / "out" / "mesh.manifest.json")
    again = load_manifest(path)
    assert again == json.loads(json.dumps(manifest))
    assert verify_manifest(again) == []
    foreign = tmp_path / "not-a-manifest.json"
    foreign.write_text('{"hello": 1}')
    with pytest.raises(ValueError, match="not a mesh manifest"):
        load_manifest(foreign)
    newer = tmp_path / "newer.json"
    newer.write_text(json.dumps(dict(manifest, manifest_version=99)))
    assert "newer" in verify_manifest(load_manifest(newer))[0]


def test_file_record_refuses_a_file_that_is_not_there(tmp_path):
    with pytest.raises(FileNotFoundError):
        file_record(tmp_path / "nothing.step")


def test_a_missing_hierarchy_or_parameters_does_not_change_the_shape(tmp_path):
    src, msh = _case(tmp_path)
    manifest = build_manifest("unit-box", mesher="gmsh", inputs=[src], outputs=[msh],
                              hierarchy={"razoes": [2.0, 2.0], "casos": [{"nivel": 0}, {"nivel": 1}, {"nivel": 2}]})
    assert manifest["hierarchy"]["razoes"] == [2.0, 2.0]
    assert "report" not in manifest and "decision" not in manifest


# ---------------------------------------------------------------------------------- live, when OpenFOAM exists
@pytest.mark.skipif(not (tem("blockMesh") and tem("checkMesh")), reason="OpenFOAM is not installed here")
def test_a_coarse_blockmesh_case_is_meshed_and_gated_live(tmp_path):
    """The whole path on a real OpenFOAM: the dictionary written here, the binary, the log, the gate."""
    from pinneapple_simulation.meshing import bashrc_padrao

    case = tmp_path / "case"
    (case / "system").mkdir(parents=True)
    (case / "system" / "blockMeshDict").write_text(dict_blockmesh(Caixa((0, 1), (0, 1), (0, 1), 6, 6, 6)))
    (case / "system" / "controlDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "application checkMesh; startFrom startTime; startTime 0; stopAt endTime; endTime 0; deltaT 1;\n"
        "writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 6; writeCompression off;\n"
        "timeFormat general; timePrecision 6; runTimeModifiable true;\n")
    (case / "system" / "fvSchemes").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\n"
        "ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; }\n"
        "divSchemes { default none; } laplacianSchemes { default Gauss linear corrected; }\n"
        "interpolationSchemes { default linear; } snGradSchemes { default corrected; }\n")
    (case / "system" / "fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\nsolvers { }\n")
    pre = f'source "{bashrc_padrao()}" >/dev/null 2>&1; ' if bashrc_padrao() else ""
    for command in ("blockMesh", "checkMesh"):
        r = subprocess.run(["bash", "-c", f"{pre}cd {case} && {command} > log.{command} 2>&1"],
                           capture_output=True, text=True, timeout=300, check=False)
        assert r.returncode == 0, r.stderr
    report = report_from_checkmesh(case / "log.checkMesh", name="coarse-box")
    assert report["n_cells"] == 216 and report["checks"]["regions"] == 1
    assert report["boundary_tags"] == ["xmin_contorno", "xmax_contorno", "ymin_contorno", "ymax_contorno",
                                       "zmin_parede", "zmax_contorno"]
    assert MeshQualityGate(require_tags=("zmin_parede",)).check(report).verdict == "pass"
