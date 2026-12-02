"""Malha e qualidade: os três tipos, os nomes das fronteiras, o particionamento e o GCI contra a resposta exata.

Todo teste de malha aqui é contra uma conta que se escreve à mão: a caixa estruturada tem 20×12×8 células e 992 faces
de fronteira, a soma dos volumes é o volume do corpo, o GCI de uma solução que converge em ``h²`` tem de devolver ordem
2 e o valor exato. O que não tem conta exata — a malha não estruturada — é cobrado pelo que ela promete: fechada,
nomeada, com as células do tipo do solver.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_neural.lpm_case import cad, meshing, quality
from pinneapple_neural.lpm_case.case import MeshSpec


def _box_case(h: float = 0.05, kind: str = "structured"):
    return cad.auto_case(cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4)), name="caixa", material="air",
                         flow_axis=(1.0, 0.0, 0.0), mesh=MeshSpec(kind=kind, h_m=h))


# ------------------------------------------------------------------------------------- malha estruturada
def test_structured_box_has_the_expected_cell_count_and_patches():
    mesh = meshing.build(_box_case())
    assert mesh.n_cells == 20 * 12 * 8
    counts = {name: len(block.conn) for name, block in mesh.boundary_blocks}
    assert counts["inlet"] == 12 * 8 and counts["outlet"] == 12 * 8
    assert sorted(counts.values()) == [96, 96, 160, 160, 240, 240]
    assert sum(counts.values()) == 2 * (20 * 12 + 20 * 8 + 12 * 8)


def test_structured_mesh_volume_is_the_box_volume():
    mesh = meshing.build(_box_case())
    measures = quality.cell_measures(mesh)
    assert measures["volume"].sum() == pytest.approx(0.6 * 0.4, rel=1e-12)
    assert (measures["volume"] > 0).all()


def test_structured_mesh_refuses_a_body_that_is_not_a_box():
    cylinder = cad.auto_case(cad.cylinder_surface(0.3, 1.0, segments=16, stacks=2), name="cil", material="air")
    with pytest.raises(Exception, match="caixa"):
        meshing.build(cylinder, MeshSpec(kind="structured", h_m=0.1))


def test_structured_2d_mesh_has_quads_and_four_named_sides():
    rectangle = cad.auto_case(cad.rectangle_surface((0.0, 0.0), (1.0, 0.5)), name="canal", material="water",
                              flow_axis=(1.0, 0.0, 0.0))
    mesh = meshing.build(rectangle, MeshSpec(kind="structured", h_m=0.05))
    assert [block.type for block in mesh.blocks] == ["quad"]
    assert mesh.n_cells == 20 * 10
    assert sorted(name for name, _ in mesh.boundary_blocks) == ["inlet", "outlet", "wall", "wall_2"]
    counts = {name: len(block.conn) for name, block in mesh.boundary_blocks}
    assert counts["inlet"] == 10 and counts["outlet"] == 10
    assert counts["wall"] == 20 and counts["wall_2"] == 20


# ------------------------------------------------------------------------------------ malha não estruturada
def test_unstructured_cylinder_is_tetrahedral_and_named():
    cylinder = cad.auto_case(cad.cylinder_surface(0.3, 1.0, segments=24, stacks=2), name="cil", material="air",
                             flow_axis=(0.0, 0.0, 1.0))
    mesh = meshing.build(cylinder, MeshSpec(kind="unstructured", h_m=0.15))
    assert [block.type for block in mesh.blocks] == ["tetra"]
    assert mesh.n_cells > 100
    names = {name for name, _ in mesh.boundary_blocks}
    assert names == {"wall", "inlet", "outlet"}


def test_unstructured_2d_mesh_of_a_plate_with_hole_keeps_both_boundaries():
    plate = cad.auto_case(cad.plate_with_hole_surface(1.0, 0.6, 0.12, segments=32), name="placa", material="water",
                          flow_axis=(1.0, 0.0, 0.0))
    mesh = meshing.build(plate, MeshSpec(kind="unstructured", h_m=0.08))
    assert [block.type for block in mesh.blocks] == ["triangle"]
    patches = {name: len(block.conn) for name, block in mesh.boundary_blocks}
    # o furo é o trecho curvo do contorno: 32 segmentos contínuos, sem quina; as quatro arestas do retângulo são os
    # outros quatro trechos, dois deles virados para o escoamento
    assert max(patches.values()) == 32
    assert {"inlet", "outlet"} <= set(patches)


def test_hybrid_mesh_has_prisms_at_the_wall_and_tets_inside():
    cylinder = cad.auto_case(cad.cylinder_surface(0.3, 1.0, segments=20, stacks=2), name="cil", material="air",
                             flow_axis=(0.0, 0.0, 1.0))
    spec = MeshSpec(kind="hybrid", h_m=0.18, boundary_layer={"first_layer_m": 0.01, "n_layers": 2, "growth": 1.2})
    mesh = meshing.build(cylinder, spec)
    kinds = {block.type for block in mesh.blocks}
    assert "wedge" in kinds
    assert mesh.source["kind"] == "hybrid"
    assert mesh.source["boundary_layer"]["n_layers"] == 2


def test_an_open_surface_cannot_be_volume_meshed():
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.5, 0.25))
    keep = np.asarray([name != "z_max" for name in box.face_names])
    from pinneapple_neural.lpm_case.case import SurfaceMesh

    open_box = SurfaceMesh(box.vertices, box.triangles[keep], tuple(n for n, k in zip(box.face_names, keep, strict=True) if k))
    case = cad.auto_case(open_box, name="aberta", material="air")
    with pytest.raises(Exception, match="fechada"):
        meshing.build(case, MeshSpec(kind="unstructured", h_m=0.1))


# ----------------------------------------------------------------------------------------- conversão e refino
def test_convert_writes_a_readable_vtu(tmp_path):
    mesh = meshing.build(_box_case())
    path = meshing.convert(mesh, tmp_path / "caixa.vtu")
    import meshio

    data = meshio.read(str(path))
    assert data.points.shape[0] == mesh.n_points
    assert sum(len(block.data) for block in data.cells) == mesh.n_cells


def test_refine_divides_h_and_produces_more_cells():
    case = _box_case(h=0.1)
    coarse = meshing.build(case)
    fine, spec = meshing.refine(case, factor=2.0, level=1)
    assert spec.h_m == pytest.approx(0.05)
    assert fine.n_cells == coarse.n_cells * 8
    assert fine.source["refinement_level"] == 1


def test_refine_refuses_a_factor_that_does_not_refine():
    with pytest.raises(Exception, match="não refina"):
        meshing.refine(_box_case(), factor=1.0)


# -------------------------------------------------------------------------------------------- particionamento
def test_partition_balances_the_cells_and_counts_the_interface():
    mesh = meshing.build(_box_case())
    parts = meshing.partition(mesh, 4)
    assert sum(parts["counts"]) == mesh.n_cells
    assert parts["balance"] <= 1.2
    assert parts["empty_parts"] == 0
    assert parts["interface_nodes"] > 0


def test_partition_refuses_more_parts_than_cells():
    mesh = meshing.build(_box_case(h=0.5))
    with pytest.raises(Exception, match="partes"):
        meshing.partition(mesh, mesh.n_cells + 1)


def test_decompose_par_dict_says_the_number_of_subdomains():
    text = meshing.decompose_par_dict(8)
    assert "numberOfSubdomains 8;" in text
    assert "decomposeParDict" in text


# ------------------------------------------------------------------------------------------------- qualidade
def test_quality_of_a_structured_box_is_perfect_and_the_volume_is_the_body():
    mesh = meshing.build(_box_case())
    metrics = quality.assess(mesh)
    assert metrics["negative_volumes"] == 0
    assert metrics["degenerate"] == 0
    assert metrics["nonmanifold_faces"] == 0
    assert metrics["components"] == 1
    assert metrics["min_angle_deg"] == pytest.approx(90.0)
    assert metrics["volume_total"] == pytest.approx(0.24, rel=1e-12)
    assert quality.check(mesh)["ok"] is True


def test_an_inverted_element_has_negative_volume_and_is_refused():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mesh = Mesh(points=points, blocks=[CellBlock("tetra", np.array([[0, 1, 3, 2]]))])
    assert quality.cell_measures(mesh)["volume"][0] < 0
    report = quality.check(mesh)
    assert report["ok"] is False
    assert any("volume negativo" in reason for reason in report["reasons"])


def test_a_collapsed_element_is_degenerate():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1e-14, 0.0], [0.0, 0.0, 1.0]])
    mesh = Mesh(points=points, blocks=[CellBlock("tetra", np.array([[0, 1, 2, 3]]))])
    report = quality.check(mesh)
    assert report["ok"] is False
    assert any("ângulo mínimo" in reason or "aspecto" in reason for reason in report["reasons"])


def test_a_mesh_of_two_pieces_reports_two_components():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                       [3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    mesh = Mesh(points=points, blocks=[CellBlock("tetra", np.array([[0, 1, 2, 3], [4, 5, 6, 7]]))])
    assert quality.assess(mesh)["components"] == 2


# ---------------------------------------------------------------------------------------------------- o GCI
def test_gci_recovers_a_known_second_order_convergence():
    """f(h) = 1 + h²: a ordem observada é 2, o extrapolado é 1, e a faixa da malha fina é 1,24 %."""
    report = quality.gci([(0.4, 1.16), (0.2, 1.04), (0.1, 1.01)])
    assert report["p"] == pytest.approx(2.0, abs=1e-6)
    assert report["extrapolated"] == pytest.approx(1.0, abs=1e-9)
    assert report["gci_fine"] == pytest.approx(0.0124, abs=5e-4)
    assert report["asymptotic"] == pytest.approx(1.0, abs=0.05)
    assert report["note"] == ""


def test_gci_refuses_two_meshes_and_unequal_spacings():
    with pytest.raises(ValueError, match="três malhas"):
        quality.gci([(0.1, 1.0), (0.2, 1.1)])
    with pytest.raises(ValueError, match="distintos"):
        quality.gci([(0.1, 1.0), (0.1, 1.05), (0.2, 1.1)])


def test_a_non_monotone_sequence_has_no_order_and_says_so():
    report = quality.gci([(0.1, 1.01), (0.2, 1.16), (0.4, 1.04)])
    assert report["p"] is None
    assert "não é monótona" in report["note"]
    verdict = quality.mesh_independence([(0.1, 1.01), (0.2, 1.16), (0.4, 1.04)], tolerance=0.02)
    assert verdict["independent"] is False


def test_mesh_independence_passes_when_the_two_finest_agree():
    verdict = quality.mesh_independence([(0.1, 1.005), (0.2, 1.020), (0.4, 1.080)], tolerance=0.02)
    assert verdict["independent"] is True, verdict["reasons"]


# -------------------------------------------------------------------------------------------- exigência do solver
def test_solver_requirements_are_enforced_with_reasons():
    mesh = meshing.build(_box_case())
    assert meshing.check_for_solver(mesh, "openfoam")["ok"] is True
    hexahedral = meshing.build(_box_case())
    report = meshing.check_for_solver(hexahedral, "fenics")
    assert report["ok"] is False
    assert any("hexahedron" in reason for reason in report["reasons"])
    plate = cad.auto_case(cad.rectangle_surface((0.0, 0.0), (1.0, 0.5)), name="canal", material="water")
    quad = meshing.build(plate, MeshSpec(kind="structured", h_m=0.1))
    assert meshing.check_for_solver(quad, "calculix")["ok"] is False
