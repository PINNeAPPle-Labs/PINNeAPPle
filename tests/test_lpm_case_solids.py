"""As peças de um CAD: um componente (e um material) por sólido, e a interface entre eles.

Um STEP de montagem não é uma superfície: é um conjunto de sólidos, e o sólido é a unidade de material. O que estes
testes cobram: cada peça vira um componente com as suas faces, o material de cada uma é o que foi declarado, o volume
do CAD e o da tesselação concordam (é a mesma peça medida duas vezes), e as duas faces sobrepostas entre duas peças
são uma **interface** — não duas paredes viradas uma para a outra.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pinneapple_neural.lpm_case import cad
from pinneapple_neural.lpm_case.case import GeometryRejected, MeshSpec

gmsh = pytest.importorskip("gmsh", reason="as peças por sólido vêm do kernel OpenCASCADE do gmsh")


def _assembly(path: Path) -> Path:
    """Dois cubos de 1 m empilhados em z, com a face de contato duplicada na exportação do STEP."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("montagem")
        lower = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        upper = gmsh.model.occ.addBox(0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
        gmsh.model.occ.fragment([(3, lower)], [(3, upper)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@pytest.fixture()
def assembly(tmp_path: Path) -> cad.Solids:
    return cad.import_solids(_assembly(tmp_path / "montagem.step"))


def test_each_solid_becomes_a_part_with_its_own_faces(assembly):
    assert sorted(assembly.parts) == ["solid_1", "solid_2"]
    for part in assembly.parts.values():
        assert len(part["surfaces"]) == 6                       # o cubo tem seis faces
        assert len(part["faces"]) > 0
    assert len(assembly.names()) == 12
    assert sorted(assembly.names()) == sorted(
        name for part in assembly.parts.values() for name in part["surfaces"])


def test_the_cad_volume_and_the_tessellated_volume_agree(assembly):
    """A mesma peça medida duas vezes: o kernel do CAD e a superfície fechada. A diferença é a tesselação."""
    report = assembly.volume_error()
    for values in report.values():
        assert values["cad_m3"] == pytest.approx(1.0, rel=1e-9)
        assert values["surface_m3"] == pytest.approx(1.0, rel=1e-3)
        assert values["relative"] < 1e-3
        assert values["cad_m3"] == pytest.approx(values["surface_m3"], rel=1e-3)


def test_the_contact_face_is_detected_as_an_interface(assembly):
    """A face duplicada na exportação cai exatamente sobre a outra: é a interface, e não duas paredes."""
    shared = assembly.shared()
    assert len(shared) == 2
    pair = next(pair for pair in assembly.interfaces() if pair["kind"] == "face duplicada")
    assert pair["a"] != pair["b"]
    assert sorted(pair["parts"]) == ["solid_1", "solid_2"]
    assert pair["area_m2"] == pytest.approx(1.0, rel=1e-6)


def test_case_from_solids_gives_one_component_and_one_material_per_solid(assembly):
    case = cad.case_from_solids(assembly, name="montagem",
                                materials={"solid_1": "steel", "solid_2": "aluminium"},
                                mesh=MeshSpec(kind="unstructured", h_m=0.2), flow_axis=(1.0, 0.0, 0.0))
    assert case.validate() == []
    assert sorted(case.components) == ["solid_1", "solid_2"]
    assert case.components["solid_1"].material == "steel"
    assert case.components["solid_2"].material == "aluminium"
    assert set(case.materials) == {"steel", "aluminium"}
    interfaces = [name for name, surface in case.surfaces.items() if surface.kind == "interface"]
    assert sorted(interfaces) == assembly.shared()
    for name in interfaces:
        assert case.surfaces[name].component == ""              # a interface não é de uma peça só
    kinds = {name: surface.kind for name, surface in case.surfaces.items() if name not in interfaces}
    assert "inlet" in kinds.values() and "outlet" in kinds.values()
    # 12 faces − 2 de interface = 10: duas entradas (−x), duas saídas (+x) e seis paredes
    assert sum(1 for kind in kinds.values() if kind == "wall") == 6


def test_case_from_solids_accepts_the_boundary_conditions_declared_by_the_engineer(assembly):
    surfaces = {name: ("wall", cad.BoundaryCondition("adiabatic")) for name in assembly.names()}
    surfaces["surface_1"] = ("wall", cad.BoundaryCondition("fixed_temperature", {"temperature_k": 400.0}))
    surfaces["surface_7"] = ("wall", cad.BoundaryCondition("heat_flux", {"heat_flux_w_m2": 1.0e5}))
    case = cad.case_from_solids(assembly, name="painel", surfaces=surfaces,
                                materials={"solid_1": "steel", "solid_2": "copper"},
                                mesh=MeshSpec(kind="unstructured", h_m=0.2))
    assert case.validate() == []
    assert case.surfaces["surface_1"].bc.kind == "fixed_temperature"
    assert case.surfaces["surface_7"].bc.values["heat_flux_w_m2"] == 1.0e5


def test_an_unknown_material_is_refused_with_the_part_name(assembly):
    with pytest.raises(GeometryRejected, match="solid_2"):
        cad.case_from_solids(assembly, materials={"solid_2": "adamantium"})


def test_a_surface_mesh_without_solids_is_one_part_called_body(tmp_path):
    """Um STL não carrega sólidos: a verdade sobre ele é uma peça só, e o caso diz isso em vez de inventar duas."""
    stl = cad.save_cad(cad.box_surface((0.0, 0.0, 0.0), (0.5, 0.4, 0.3)), tmp_path / "peca.stl")
    solids = cad.import_solids(stl)
    assert list(solids.parts) == ["body"]
    assert len(solids.parts["body"]["surfaces"]) >= 1
    assert solids.shared() == []
    assert solids.volume_error()["body"]["cad_m3"] is None


def test_import_cad_still_returns_the_bare_surface(assembly, tmp_path):
    """A porta antiga continua igual: quem só quer a superfície não passa a receber um objeto novo."""
    mesh = cad.import_cad(_assembly(tmp_path / "outra.step"))
    assert isinstance(mesh, cad.SurfaceMesh)
    assert len(mesh.triangles) > 0
