"""O caso multirregião: dois sólidos que trocam calor por uma interface pareada, e a temperatura que fecha dos dois lados.

O acoplamento é o que separa "dois sólidos" de "dois sólidos que se conhecem". Um caso mal pareado **roda**: as duas
regiões convergem, cada uma com o seu campo suave, e a interface devolve dois valores diferentes — ou o mesmo valor
errado. Por isso a prova é a temperatura da interface lida nos dois lados, contra a resistência térmica em série, que
tem solução fechada.
"""
from __future__ import annotations

import pytest

from pinneapple_neural.lpm_case import cad, meshing, openfoam
from pinneapple_neural.lpm_case.case import BoundaryCondition, GeometryRejected, MeshSpec

requires_openfoam = pytest.mark.skipif(not openfoam.openfoam_available(),
                                       reason="OpenFOAM não instalado nesta máquina")

K_STEEL, K_COPPER, L, HOT, COLD = 45.0, 400.0, 0.5, 400.0, 300.0


def _two_solids(h: float = 0.05):
    """Aço (k=45) e cobre (k=400) de 0,5 m em série: 400 K numa ponta, 300 K na outra.

    A geometria é uma montagem de verdade — dois caixotes fundidos pelo kernel, com a face comum como interface. É o
    caminho que o :func:`~.cad.import_solids` percorre, e é ele que dá o par de superfícies que o acoplamento pareia.
    """
    gmsh = pytest.importorskip("gmsh", reason="o STEP de montagem precisa do kernel OpenCASCADE do gmsh")
    import tempfile
    from pathlib import Path

    path = str(Path(tempfile.mkdtemp(prefix="lpm-conj-")) / "serie.step")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("serie")
        left = gmsh.model.occ.addBox(0.0, 0.0, 0.0, L, 0.2, 0.2)
        right = gmsh.model.occ.addBox(L, 0.0, 0.0, L, 0.2, 0.2)
        gmsh.model.occ.fragment([(3, left)], [(3, right)])
        gmsh.model.occ.synchronize()
        gmsh.write(path)
    finally:
        gmsh.finalize()
    solids = cad.import_solids(path)
    parts = sorted(solids.parts)
    signature = solids._signature()
    low = min(signature, key=lambda name: signature[name]["centroid"][0])
    high = max(signature, key=lambda name: signature[name]["centroid"][0])
    surfaces = {name: ("wall", BoundaryCondition("adiabatic")) for name in solids.names()}
    surfaces[low] = ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": HOT}))
    surfaces[high] = ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": COLD}))
    case = cad.case_from_solids(solids, name="serie", surfaces=surfaces,
                                materials={parts[0]: "steel", parts[1]: "copper"},
                                mesh=MeshSpec(kind="structured", h_m=h))
    return case, parts


def _exact_interface() -> tuple[float, float]:
    """A temperatura da interface e o fluxo, pela resistência térmica em série."""
    resistance = L / K_STEEL + L / K_COPPER
    flux = (HOT - COLD) / resistance
    return HOT - flux * (L / K_STEEL), flux


def test_the_two_regions_are_written_with_the_paired_mapped_patches():
    """Cada lado leva ``mappedWall`` com ``sampleRegion``/``samplePatch`` do outro — o que faz o acoplamento existir."""
    case, parts = _two_solids(h=0.1)
    regions = meshing.build_regions(case)
    assert sorted(regions) == parts
    # sem ``pairs``: o par sai da procedência que o ``import_solids`` gravou — é o caminho que o caso real usa
    report = openfoam.write_conjugate_case(case, regions, "/tmp/lpm-conj-test-escrita")
    assert report["interfaces"] and report["interfaces"][0]["parts"] == parts
    assert report["interfaces"][0]["area_mismatch"] == pytest.approx(0.0, abs=1e-9)
    assert report["solver"] == "chtMultiRegionSimpleFoam"
    root = openfoam.Path(report["directory"])
    properties = (root / "constant" / "regionProperties").read_text(encoding="utf-8")
    assert "fluid" in properties and "solid" in properties
    assert (root / "constant" / "g").is_file()                            # a gravidade, que o solver exige
    for region in parts:
        assert (root / "constant" / region / "polyMesh" / "points").is_file()
        assert (root / "constant" / region / "thermophysicalProperties").is_file()
        assert (root / "0" / region / "T").is_file()
        field = (root / "0" / region / "T").read_text(encoding="utf-8")
        boundary = (root / "constant" / region / "polyMesh" / "boundary").read_text(encoding="utf-8")
        # o patch pareado é um `mappedWall` no polyMesh (diz de onde ler o outro lado) e um BC acoplado no campo
        assert "mappedWall" in boundary
        assert "sampleRegion" in boundary and "samplePatch" in boundary
        assert f"sampleRegion    {parts[0] if region != parts[0] else parts[1]};" in boundary
        assert "CoupledMixed" in field and "solid_" in field


def test_a_case_without_an_interface_is_refused():
    """Sem interface não há acoplamento: o multirregião resolveria duas peças que não se conhecem."""
    geometry = cad.box_surface((0.0, 0.0, 0.0), (0.4, 0.2, 0.2))
    surfaces = {name: ("wall", BoundaryCondition("adiabatic")) for name in geometry.names()}
    case = cad.case_from_geometry(geometry, name="solido", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=0.1))
    regions = meshing.build_regions(case)
    with pytest.raises(GeometryRejected, match="interface"):
        openfoam.write_conjugate_case(case, regions, "/tmp/lpm-conj-test-sem-interface")


def test_a_pair_that_names_surfaces_outside_the_case_is_refused():
    """Um par que não diz de que peça é cada lado não vira acoplamento: o escritor recusa em vez de adivinhar."""
    case, _parts = _two_solids(h=0.1)
    regions = meshing.build_regions(case)
    with pytest.raises(GeometryRejected, match="peças"):
        openfoam.write_conjugate_case(case, regions, "/tmp/lpm-conj-test-par", pairs=[("nao_existe", "tampouco")])


@requires_openfoam
def test_the_interface_temperature_closes_on_both_sides_and_matches_the_series_resistance():
    """A prova do acoplamento: as duas faces da interface são o mesmo ponto físico.

    O caso roda no ``chtMultiRegionSimpleFoam`` e a interface é lida nos dois lados. O que se compara é a temperatura
    — um par desalinhado, um ``samplePatch`` errado ou um ``kappaMethod`` trocado movem esse número, e as duas
    leituras deixam de coincidir. O fluxo medido nos dois lados fecha a 0,3 %, que é a precisão prática do
    acoplamento segregado: o número que se publica é a temperatura.
    """
    case, parts = _two_solids(h=0.05)
    regions = meshing.build_regions(case)
    report = openfoam.write_conjugate_case(case, regions, "/tmp/lpm-conj-test-corrida", end_time=200)
    execution = openfoam.run(report["directory"], solver="chtMultiRegionSimpleFoam",
                             regions=sorted(regions), timeout=600)
    assert execution["converged"]
    result = openfoam.read_conjugate_result(report["directory"])
    sides = {}
    for region, entry in result["regions"].items():
        for name, patch in entry["patches"].items():
            if "_to_" in name:
                sides[region] = patch["mean"]
    assert len(sides) == 2
    values = list(sides.values())
    assert values[0] == pytest.approx(values[1], rel=1e-8)                 # os dois lados, o mesmo valor
    exact, _flux = _exact_interface()
    assert values[0] == pytest.approx(exact, rel=1e-3)                      # 310,11 K pela série
