"""O vocabulário do caso: superfícies com nome, materiais, condições de contorno, identidade e importação de CAD.

O que estes testes cobram é o que a campanha não pode errar em silêncio: uma condição de contorno aplicada a uma
superfície que não a aceita, uma propriedade de material em unidade errada, dois pedidos do mesmo caso com números
diferentes (ou dois casos diferentes com o mesmo número). Cada um desses erros passa por um solver sem estourar e
produz um campo plausível.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_neural.lpm_case import cad
from pinneapple_neural.lpm_case.case import (
    CASE_SCHEMA,
    BoundaryCondition,
    CaseDefinition,
    Component,
    EdgeMesh,
    GeometryRejected,
    Material,
    Surface,
    identify,
    identify_edges,
)


# ------------------------------------------------------------------------------------------- geometria paramétrica
def test_box_is_closed_and_has_six_named_faces():
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.5, 0.25), n=3)
    assert box.edge_statistics()["watertight"] is True
    assert sorted(box.names()) == ["x_max", "x_min", "y_max", "y_min", "z_max", "z_min"]
    assert box.signed_volume() == pytest.approx(0.125, rel=1e-12)
    assert box.degenerate_faces() == 0


def test_cylinder_volume_is_the_analytic_one_and_the_faces_are_named():
    cylinder = cad.cylinder_surface(0.3, 1.0, segments=96, stacks=3)
    assert cylinder.edge_statistics()["watertight"] is True
    assert sorted(cylinder.names()) == ["wall", "z_max", "z_min"]
    assert cylinder.signed_volume() == pytest.approx(np.pi * 0.3 ** 2 * 1.0, rel=5e-3)


def test_sphere_is_watertight_and_close_to_its_volume():
    sphere = cad.sphere_surface(0.5, segments=64, rings=32)
    assert sphere.edge_statistics()["watertight"] is True
    assert sphere.edge_statistics()["shells"] == 1
    # a facetação erra para menos (o poliedro é inscrito), e a 64 × 32 o erro é 1,4 %: a esfera não é o corpo de
    # precisão da campanha, e o teste cobra o que ela promete, não o que ela não promete
    assert sphere.signed_volume() == pytest.approx(4.0 / 3.0 * np.pi * 0.125, rel=3e-2)


def test_extrusion_and_revolution_are_closed_bodies():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]])
    prism = cad.extrude_surface(square, 0.4)
    assert prism.edge_statistics()["watertight"] is True
    assert sorted(prism.names()) == ["side", "z_max", "z_min"]
    assert prism.signed_volume() == pytest.approx(0.2, rel=1e-12)
    revolved = cad.revolve_surface(np.array([[0.5, 0.0], [0.2, 1.0], [0.5, 1.5]]), segments=96)
    assert revolved.edge_statistics()["watertight"] is True


def test_plate_with_hole_has_two_loops_and_a_clockwise_hole():
    plate = cad.plate_with_hole_surface(2.0, 1.0, 0.2, segments=32)
    assert plate.edge_statistics()["closed"] is True
    assert plate.edge_statistics()["closed_loops"] == 2
    assert sorted(plate.names()) == ["hole", "outer"]
    # a normal do furo aponta para o centro dele — para o sólido, não para o vazio: é o que a ordem horária define
    hole = plate.face_normals()[plate.faces_of("hole")]
    centres = plate.centroids()[plate.faces_of("hole")]
    towards_centre = (hole[:, 0] * (1.0 - centres[:, 0])) + (hole[:, 1] * (0.5 - centres[:, 1]))
    assert np.all(towards_centre > 0)


def test_airfoil_closes_and_lists_upper_and_lower():
    airfoil = cad.airfoil_surface(1.0, 12.0, 2.0, 0.4, points=61)
    assert airfoil.edge_statistics()["closed"] is True
    assert sorted(airfoil.names()) == ["lower", "upper"]


def test_parametric_builders_refuse_impossible_limits():
    with pytest.raises(ValueError):
        cad.cylinder_surface(-0.5, 1.0)
    with pytest.raises(ValueError):
        cad.plate_with_hole_surface(1.0, 1.0, 0.8)
    with pytest.raises(ValueError):
        cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.0, 1.0))


# ------------------------------------------------------------------------------------- identificação de superfícies
def test_identify_finds_inlet_outlet_and_four_walls_on_a_box():
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4))
    found = identify(box, flow_axis=(1.0, 0.0, 0.0))
    report = found.pop("_report")
    assert report["patches"] == 6
    kinds = sorted(entry["kind"] for entry in found.values())
    assert kinds == ["inlet", "outlet", "wall", "wall", "wall", "wall"]
    inlet = next(entry for entry in found.values() if entry["kind"] == "inlet")
    assert inlet["normal"][0] == pytest.approx(-1.0)
    assert "baixa coordenada" in inlet["reason"]


def test_identify_marks_symmetry_planes_when_asked():
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4))
    found = identify(box, flow_axis=(1.0, 0.0, 0.0), symmetry_axes=(1,))
    kinds = [entry["kind"] for entry in found.values() if isinstance(entry, dict) and entry.get("kind")]
    assert kinds.count("symmetry") == 2


def test_identify_edges_names_the_four_sides_of_a_square():
    square = cad.rectangle_surface((0.0, 0.0), (1.0, 0.5))
    found = identify_edges(square.vertices, square.segments, flow_axis=(1.0, 0.0, 0.0))
    found.pop("_report")
    kinds = sorted(entry["kind"] for entry in found.values())
    assert kinds == ["inlet", "outlet", "wall", "wall"]


def test_identification_does_not_split_a_smooth_curved_surface():
    """A lateral de um cilindro é uma superfície só, mesmo com 48 facetas: o ângulo entre elas é 7,5°, não quina."""
    cylinder = cad.cylinder_surface(0.3, 1.0, segments=48, stacks=2)
    assert len(cylinder.patch_components()) == 3


# ----------------------------------------------------------------------------------------------------- o caso
def _box_case() -> CaseDefinition:
    return cad.auto_case(cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4)), name="caixa", material="air",
                         flow_axis=(1.0, 0.0, 0.0))


def test_auto_case_is_valid_and_gets_the_default_boundary_conditions():
    case = _box_case()
    assert case.validate() == []
    kinds = sorted((surface.kind, surface.bc.kind) for surface in case.surfaces.values())
    assert kinds == [("inlet", "velocity_inlet"), ("outlet", "pressure_outlet"), ("wall", "wall_no_slip"),
                     ("wall", "wall_no_slip"), ("wall", "wall_no_slip"), ("wall", "wall_no_slip")]
    assert case.materials["air"].properties["density_kg_m3"] == pytest.approx(1.204)


def test_a_boundary_condition_that_does_not_belong_to_the_surface_is_refused():
    case = _box_case()
    name = next(key for key, surface in case.surfaces.items() if surface.kind == "wall")
    case.surfaces[name] = Surface(name, "wall", BoundaryCondition("velocity_inlet", {"speed_m_s": 1.0}))
    reasons = case.validate()
    assert any("velocity_inlet não se aplica a uma superfície wall" in reason for reason in reasons)


def test_a_boundary_condition_missing_its_value_is_refused():
    case = _box_case()
    name = next(key for key, surface in case.surfaces.items() if surface.kind == "inlet")
    case.surfaces[name] = Surface(name, "inlet", BoundaryCondition("velocity_inlet", {}))
    assert any("exige speed_m_s" in reason for reason in case.validate())


def test_a_material_property_outside_its_physical_range_is_refused():
    case = _box_case()
    case.materials["air"] = Material("air", {"density_kg_m3": 1.204, "youngs_modulus_pa": 210.0})   # MPa lido como Pa
    reasons = case.validate()
    assert any("youngs_modulus_pa" in reason and "faixa física" in reason for reason in reasons)


def test_a_material_property_outside_the_vocabulary_is_refused():
    case = _box_case()
    case.materials["air"] = Material("air", {"density_kg_m3": 1.2, "viscosity_cp": 1.8})
    assert any("fora do vocabulário" in reason for reason in case.validate())


def test_a_case_without_a_component_has_nothing_to_assign_and_is_refused():
    case = _box_case()
    case.components = {}
    assert any("componente" in reason for reason in case.validate())


def test_a_component_pointing_at_an_unknown_material_is_refused():
    case = _box_case()
    case.components["body"] = Component("body", "unobtainium", tuple(sorted(case.surfaces)))
    assert any("material 'unobtainium'" in reason for reason in case.validate())


def test_the_case_id_is_content_addressed():
    first = _box_case()
    second = _box_case()
    second.name = "outro nome"
    assert first.case_id() == second.case_id()
    assert first.case_id() == _box_case().case_id()
    other = cad.auto_case(cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.41)), name="caixa", material="air",
                          flow_axis=(1.0, 0.0, 0.0))
    assert other.case_id() != first.case_id()


def test_the_case_round_trips_through_json_with_the_same_id(tmp_path):
    case = _box_case()
    path = case.write(tmp_path / "caso.json")
    loaded = CaseDefinition.read(path)
    assert loaded.case_id() == case.case_id()
    assert loaded.validate() == []
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == CASE_SCHEMA


def test_a_2d_case_round_trips_as_an_edge_mesh(tmp_path):
    plate = cad.auto_case(cad.plate_with_hole_surface(2.0, 1.0, 0.2), name="placa", material="water")
    path = plate.write(tmp_path / "placa.json")
    loaded = CaseDefinition.read(path)
    assert isinstance(loaded.geometry, EdgeMesh)
    assert loaded.case_id() == plate.case_id()
    assert loaded.validate() == []


def test_an_open_2d_contour_is_refused_by_the_case():
    plate = cad.plate_with_hole_surface(2.0, 1.0, 0.2)
    open_plate = EdgeMesh(plate.vertices, plate.segments[:-1], plate.segment_names[:-1], source="test:open")
    case = cad.auto_case(open_plate, name="aberta", material="water")
    assert any("contorno 2-D aberto" in reason for reason in case.validate())


def test_the_case_carries_the_identification_rationale_in_its_provenance():
    case = _box_case()
    assert "identification" in case.provenance
    assert case.provenance["raw_identification"]
    assert all("reason" not in key for key in case.provenance["raw_identification"])


# ------------------------------------------------------------------------------------------------- importação CAD
def test_stl_round_trip_preserves_size_and_closes_the_body(tmp_path):
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.5, 0.25), n=4)
    path = cad.save_cad(box, tmp_path / "caixa.stl")
    loaded = cad.import_cad(path)
    assert np.allclose(np.ptp(loaded.vertices, axis=0), [1.0, 0.5, 0.25], atol=1e-9)
    assert loaded.edge_statistics()["watertight"] is True
    assert loaded.dim == 3


def test_cad_scale_converts_millimetres_to_metres(tmp_path):
    box = cad.box_surface((0.0, 0.0, 0.0), (1000.0, 500.0, 250.0), n=2)
    path = cad.save_cad(box, tmp_path / "mm.stl")
    loaded = cad.import_cad(path, scale=1e-3)
    assert np.allclose(np.ptp(loaded.vertices, axis=0), [1.0, 0.5, 0.25], atol=1e-9)


def test_importing_a_missing_file_says_so():
    with pytest.raises(GeometryRejected, match="não existe"):
        cad.import_cad("/caminho/que/nao/existe.stl")


def test_step_is_read_through_the_occ_kernel(tmp_path):
    """O STEP é gerado aqui mesmo pelo kernel OCC do gmsh: o teste não depende de arquivo binário no repositório."""
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "caixa.step"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("test")
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 0.5, 0.25)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    loaded = cad.import_cad(path)
    assert np.allclose(np.ptp(loaded.vertices, axis=0), [1.0, 0.5, 0.25], atol=1e-6)
    assert loaded.edge_statistics()["watertight"] is True
    assert len(loaded.names()) == 6


def test_a_format_that_is_not_geometry_is_refused(tmp_path):
    path = tmp_path / "nota.txt"
    path.write_text("isto não é um corpo", encoding="utf-8")
    with pytest.raises(GeometryRejected, match="formato"):
        cad.import_cad(path)
