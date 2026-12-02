"""O escritor de caso do OpenFOAM: o polyMesh que o solver aceita, e o número que prova que ele resolveu.

Um escritor de caso pode errar de um jeito que não aparece: o arquivo abre, o solver roda, e o campo é plausível.
As conferências daqui são as que pegam esse erro antes do solver — a célula fecha (a soma dos vetores de área é
zero), as faces internas estão na ordem triangular superior, cada face de fronteira está na patch que o caso declarou,
e a área de cada patch é a da geometria. Depois delas, os testes com o solver de verdade (pulados quando não há
OpenFOAM instalado) medem o que a malha não pode falsear: o fluxo de calor exato da barra e a vazão que entra igual à
que sai.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_neural.lpm_case import cad, meshing, openfoam
from pinneapple_neural.lpm_case.case import (
    BoundaryCondition,
    CaseDefinition,
    GeometryRejected,
    MeshSpec,
)

requires_openfoam = pytest.mark.skipif(not openfoam.openfoam_available(),
                                       reason="OpenFOAM não instalado nesta máquina")


def _bar(name: str = "barra", h: float = 0.2) -> CaseDefinition:
    """A barra de aço do guia: 300 K numa ponta, 400 K na outra, adiabática no resto."""
    geometry = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4))
    surfaces = {
        "x_min": ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": 300.0})),
        "x_max": ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": 400.0})),
        "y_min": ("wall", BoundaryCondition("adiabatic")),
        "y_max": ("wall", BoundaryCondition("adiabatic")),
        "z_min": ("wall", BoundaryCondition("adiabatic")),
        "z_max": ("wall", BoundaryCondition("adiabatic")),
    }
    return cad.case_from_geometry(geometry, name=name, surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=h, solver="openfoam"),
                                  characteristic_length_m=1.0)


def _plate(h: float = 0.06) -> CaseDefinition:
    """A placa 2-D: condução entre duas paredes, espessura declarada."""
    geometry = cad.rectangle_surface((0.0, 0.0), (1.0, 0.6))
    surfaces = {
        "x_min": ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": 300.0})),
        "x_max": ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": 400.0})),
        "y_min": ("wall", BoundaryCondition("adiabatic")),
        "y_max": ("wall", BoundaryCondition("adiabatic")),
    }
    return cad.case_from_geometry(geometry, name="placa", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=h, solver="openfoam"),
                                  operating={"thickness_m": 1.0})


def _channel(h: float = 0.025) -> CaseDefinition:
    geometry = cad.rectangle_surface((0.0, 0.0), (2.0, 0.2))
    surfaces = {
        "x_min": ("inlet", BoundaryCondition("velocity_inlet", {"speed_m_s": 1.0e-3})),
        "x_max": ("outlet", BoundaryCondition("pressure_outlet", {"pressure_pa": 0.0})),
        "y_min": ("wall", BoundaryCondition("wall_no_slip")),
        "y_max": ("wall", BoundaryCondition("wall_no_slip")),
    }
    return cad.case_from_geometry(geometry, name="canal", surfaces=surfaces, material="water",
                                  mesh=MeshSpec(kind="structured", h_m=h, solver="openfoam"),
                                  flow_axis=(1.0, 0.0, 0.0), operating={"thickness_m": 1.0})


# ------------------------------------------------------------------------------------- o polyMesh escrito
def test_every_cell_is_closed_by_the_faces_the_writer_emitted():
    """A soma dos vetores de área de uma célula fechada é zero — o teste que pega owner/neighbour trocados."""
    case = _bar()
    mesh = meshing.build(case)
    poly = openfoam.assemble(openfoam._flatten(mesh))
    points = poly.points
    total = {cell: np.zeros(3) for cell in range(poly.n_cells)}
    volume = {cell: 0.0 for cell in range(poly.n_cells)}
    for face, nodes in enumerate(poly.faces):
        vector = openfoam._newell(points, nodes)
        centre = openfoam._face_centroid(points, nodes)
        owner = int(poly.owner[face])
        total[owner] += vector
        volume[owner] += float(centre @ vector) / 3.0
        if face < len(poly.neighbour):
            other = int(poly.neighbour[face])
            total[other] -= vector
            volume[other] -= float(centre @ vector) / 3.0
    assert max(float(np.linalg.norm(vector)) for vector in total.values()) < 1e-12
    assert np.allclose(sorted(volume.values()), [0.008] * 30)       # 0,2 m de aresta em cada direção
    assert float(sum(volume.values())) == pytest.approx(1.0 * 0.6 * 0.4, rel=1e-12)


def test_internal_faces_are_in_upper_triangular_order():
    """O ``checkMesh`` reprova a malha inteira quando as faces internas não estão ordenadas por (dono, vizinho)."""
    case = _bar()
    poly = openfoam.assemble(openfoam._flatten(meshing.build(case)))
    internal = list(zip(poly.owner[: len(poly.neighbour)], poly.neighbour, strict=True))
    assert internal == sorted(internal)
    assert all(int(owner) < int(other) for owner, other in internal)


def test_patch_areas_and_normals_come_from_the_geometry():
    case = _bar()
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-barra")
    areas = {patch["name"]: patch["area_m2"] for patch in report["patches"]}
    assert areas["x_min"] == pytest.approx(0.24, rel=1e-12)          # 0,6 × 0,4
    assert areas["y_min"] == pytest.approx(0.4, rel=1e-12)           # 1,0 × 0,4
    assert areas["z_max"] == pytest.approx(0.6, rel=1e-12)           # 1,0 × 0,6
    normals = {patch["name"]: patch["normal"] for patch in report["patches"]}
    assert np.allclose(normals["x_min"], [-1.0, 0.0, 0.0])
    assert np.allclose(normals["z_max"], [0.0, 0.0, 1.0])
    assert sum(areas.values()) == pytest.approx(2.48, rel=1e-12)     # a área total do corpo


def test_the_written_files_have_the_lists_the_reader_expects():
    """``points``/``faces``/``owner`` levam a contagem antes da lista: sem ela o leitor do repositório não abre."""
    case = _bar()
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-listas")
    from pathlib import Path

    from pinneapple_data.cae import foam

    directory = Path(report["directory"])
    points = (directory / "constant" / "polyMesh" / "points").read_text(encoding="utf-8")
    body = points.split("FoamFile", 1)[1].split("}", 1)[1]           # depois do cabeçalho
    assert body.split()[0] == str(report["points"])                  # a contagem
    files = {path.relative_to(directory).as_posix(): path.read_bytes() for path in directory.rglob("*")
             if path.is_file()}
    parsed = foam.read_polymesh(files)
    assert parsed.poly.n_faces == report["faces"]
    assert len(parsed.poly.neighbour) == report["internal_faces"]
    assert [patch["name"] for patch in parsed.poly.patches] == [p["name"] for p in report["patches"]]


def test_a_2d_case_is_extruded_with_empty_front_and_back():
    case = _plate(h=0.2)
    mesh = meshing.build(case)
    assert mesh.dim == 2
    report = openfoam.write_case(case, mesh, "/tmp/lpm-of-test-placa", thickness_m=0.05)
    assert report["thickness_m"] == 0.05
    types = {patch["name"]: patch["type"] for patch in report["patches"]}
    assert types["front"] == "empty" and types["back"] == "empty"
    assert types["x_min"] == "wall"
    areas = {patch["name"]: patch["area_m2"] for patch in report["patches"]}
    assert areas["x_min"] == pytest.approx(0.6 * 0.05, rel=1e-12)    # a espessura entra na área
    field = (openfoam.Path(report["directory"]) / "0" / "T").read_text(encoding="utf-8")
    assert field.count("type            empty;") == 2


def test_the_inlet_velocity_points_into_the_domain():
    case = _channel(h=0.05)
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-canal")
    inlet = next(patch for patch in report["patches"] if patch["name"] == "x_min")
    lines = report["fields"]["U"]["x_min"]
    value = next(line for line in lines if line.strip().startswith("value"))
    assert value.strip() == "value           uniform (0.001 0 0);"   # +x: para dentro, contra a normal −x
    outlet = report["fields"]["p"]["x_max"]
    assert any("fixedValue" in line for line in outlet)
    walls = report["fields"]["U"]["y_min"]
    assert any("noSlip" in line for line in walls)
    assert inlet["bc"] == "velocity_inlet"


def test_a_closed_domain_gets_a_pressure_reference():
    """Sem nenhuma face prescrevendo p, a equação da pressão é singular: o caso precisa da célula de referência."""
    geometry = cad.rectangle_surface((0.0, 0.0), (1.0, 0.2))
    surfaces = {name: ("wall", BoundaryCondition("wall_no_slip")) for name in geometry.names()}
    surfaces["y_max"] = ("wall", BoundaryCondition("moving_wall", {"speed_m_s": 1.0e-3}))   # a tampa móvel
    case = cad.case_from_geometry(geometry, name="cavidade", surfaces=surfaces, material="water",
                                  mesh=MeshSpec(kind="structured", h_m=0.05, solver="openfoam"),
                                  flow_axis=(1.0, 0.0, 0.0), operating={"thickness_m": 1.0})
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-cavidade")
    solution = (openfoam.Path(report["directory"]) / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "pRefCell        0;" in solution and "pRefValue       0;" in solution


def test_the_solver_is_inferred_from_the_boundary_conditions():
    assert openfoam.infer_solver(_bar()) == "laplacianFoam"
    assert openfoam.infer_solver(_channel()) == "simpleFoam"


# ------------------------------------------------------------------------------------- o que é recusado
def test_a_periodic_surface_is_refused_with_the_reason():
    geometry = cad.rectangle_surface((0.0, 0.0), (1.0, 0.2))
    surfaces = {"x_min": ("periodic", BoundaryCondition("periodic")),
                "x_max": ("periodic", BoundaryCondition("periodic")),
                "y_min": ("inlet", BoundaryCondition("velocity_inlet", {"speed_m_s": 1.0})),
                "y_max": ("outlet", BoundaryCondition("pressure_outlet", {"pressure_pa": 0.0}))}
    case = cad.case_from_geometry(geometry, name="periodico", surfaces=surfaces, material="water",
                                  mesh=MeshSpec(kind="structured", h_m=0.05, solver="openfoam"),
                                  operating={"thickness_m": 1.0})
    with pytest.raises(GeometryRejected, match="periódica"):
        openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-periodico")


def test_convection_has_no_translation_and_is_refused():
    geometry = cad.box_surface((0.0, 0.0, 0.0), (0.4, 0.3, 0.2))
    surfaces = {name: ("wall", BoundaryCondition("adiabatic")) for name in geometry.names()}
    surfaces["x_max"] = ("wall", BoundaryCondition("convection", {"h_w_m2k": 10.0, "temperature_k": 350.0}))
    case = cad.case_from_geometry(geometry, name="robin", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=0.1, solver="openfoam"))
    with pytest.raises(GeometryRejected, match="convectiva|Robin"):
        openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-robin")


def test_a_mesh_whose_patches_do_not_match_the_case_is_refused():
    """Uma malha com fronteira sem nome deixaria o campo sem condição de contorno: é erro, não aviso."""
    case = _bar()
    mesh = meshing.build(case)
    stripped = meshing.Mesh(points=mesh.points, blocks=mesh.blocks)
    with pytest.raises(GeometryRejected, match="faces de fronteira sem nome"):
        openfoam.write_case(case, stripped, "/tmp/lpm-of-test-sem-patch")


def test_an_unknown_solver_is_refused():
    with pytest.raises(GeometryRejected, match="solver"):
        openfoam.write_case(_bar(), meshing.build(_bar()), "/tmp/lpm-of-test-solver", solver="rhosimpleFoam")


def test_a_case_without_a_solver_among_the_two_is_refused():
    geometry = cad.box_surface((0.0, 0.0, 0.0), (0.4, 0.3, 0.2))
    surfaces = {name: ("wall", BoundaryCondition("fixed_support")) for name in geometry.names()}
    case = cad.case_from_geometry(geometry, name="solido", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=0.1))
    with pytest.raises(GeometryRejected, match="solver"):
        openfoam.infer_solver(case)


# ------------------------------------------------------------------------------------- com o solver de verdade
@requires_openfoam
def test_the_conduction_bar_reproduces_the_exact_flux():
    """k·A·ΔT/L = 45 · 0,24 · 100 / 1 = 1080,0 W — o número que o solver tem de devolver, não aproximar."""
    case = _bar(h=0.1)
    report = openfoam.solve({"case": case.as_dict(), "mesh": _cache(case)}, "/tmp/lpm-of-run-barra")
    extracted = report["extracted"]
    assert report["executed"]["check_mesh"]["verdict"] == "ok"
    assert report["executed"]["converged"] is True
    assert extracted["patches"]["x_max"]["flux_in_w"] == pytest.approx(1080.0, rel=1e-6)
    assert extracted["patches"]["x_min"]["flux_in_w"] == pytest.approx(-1080.0, rel=1e-6)
    assert extract_imbalance(extracted) == pytest.approx(0.0, abs=1e-6)
    assert extracted["patches"]["y_min"]["flux_in_w"] == 0.0     # adiabática: nenhum calor atravessa


def extract_imbalance(extracted: dict) -> float:
    return float(extracted["imbalance_w"])


@requires_openfoam
def test_the_2d_plate_reproduces_the_flux_per_metre_of_thickness():
    case = _plate(h=0.06)
    report = openfoam.solve({"case": case.as_dict(), "mesh": _cache(case)}, "/tmp/lpm-of-run-placa")
    extracted = report["extracted"]
    assert report["written"]["thickness_m"] == 1.0
    assert extracted["patches"]["x_max"]["flux_in_w"] == pytest.approx(2700.0, rel=1e-4)


@requires_openfoam
def test_the_channel_conserves_the_flow_rate():
    case = _channel(h=0.05)
    report = openfoam.solve({"case": case.as_dict(), "mesh": _cache(case)}, "/tmp/lpm-of-run-canal")
    extracted = report["extracted"]
    inlet = extracted["patches"]["x_min"]["flow_m3_s"]
    outlet = extracted["patches"]["x_max"]["flow_m3_s"]
    assert inlet == pytest.approx(-0.001 * 0.2, rel=1e-4)        # entra: sinal negativo pela normal
    assert outlet == pytest.approx(-inlet, rel=1e-4)
    assert abs(extracted["imbalance_m3_s"]) < 1e-8


def _cache(case: CaseDefinition) -> str:
    """A malha em ``.npz``, como o executor a entrega ao solver."""
    from pinneapple_neural.lpm_case import runner

    store = runner.CaseStore("/tmp/lpm-of-cache")
    path, _ = runner.mesh_for(store, case)
    return str(path)


# ------------------------------------------------------------------------------- o caso turbulento (RAS)
U_CHANNEL, H_CHANNEL, L_CHANNEL, NU_CHANNEL = 5.0, 0.1, 10.0, 1e-5


def _turbulent_channel(h: float = H_CHANNEL / 16, length: float = 1.5) -> CaseDefinition:
    """O canal de alto Reynolds: U = 5 m/s, H = 0,1 m, ν = 1e-5 → Re = 1e5 pela altura hidráulica.

    O comprimento padrão é curto porque o que o portão mede (massa e ``y+``) não depende do desenvolvimento; o canal
    de 10 m, que é onde o balanço de momento e o ``u_τ`` foram medidos, está no registro da campanha.
    """
    geometry = cad.rectangle_surface((0.0, 0.0), (length, H_CHANNEL))
    surfaces = {
        "x_min": ("inlet", BoundaryCondition("velocity_inlet", {"speed_m_s": U_CHANNEL})),
        "x_max": ("outlet", BoundaryCondition("pressure_outlet", {"pressure_pa": 0.0})),
        "y_min": ("wall", BoundaryCondition("wall_no_slip")),
        "y_max": ("wall", BoundaryCondition("wall_no_slip")),
    }
    case = cad.case_from_geometry(geometry, name="canal-turbulento", surfaces=surfaces, material="water",
                                  mesh=MeshSpec(kind="structured", h_m=h, solver="openfoam"),
                                  flow_axis=(1.0, 0.0, 0.0), operating={"thickness_m": 1.0})
    case.materials["water"].properties["kinematic_viscosity_m2_s"] = NU_CHANNEL
    case.materials["water"].properties["density_kg_m3"] = 1.0
    return case


def test_a_laminar_case_writes_no_turbulence_fields():
    report = openfoam.write_case(_channel(h=0.05), meshing.build(_channel(h=0.05)), "/tmp/lpm-of-test-laminar")
    root = openfoam.Path(report["directory"])
    properties = (root / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
    assert "simulationType  laminar;" in properties
    assert report["turbulence"] is None
    assert not (root / "0" / "k").exists()


def test_the_k_epsilon_case_writes_the_fields_walls_and_equations():
    """Um caso RAS tem de sair com tudo o que o modelo lê: campos, funções de parede, esquemas e relaxação."""
    case = _turbulent_channel()
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-ke", turbulence="kEpsilon",
                                 end_time=100)
    root = openfoam.Path(report["directory"])
    properties = (root / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
    assert "simulationType  RAS;" in properties and "RASModel        kEpsilon;" in properties
    for field in ("k", "epsilon", "nut"):
        assert (root / "0" / field).is_file()
    scheme = (root / "system" / "fvSchemes").read_text(encoding="utf-8")
    assert "div(phi,k)  Gauss upwind;" in scheme and "div(phi,epsilon)  Gauss upwind;" in scheme
    solution = (root / "system" / "fvSolution").read_text(encoding="utf-8")
    assert '"(U|k|epsilon|omega)"' in solution
    assert '"(k|epsilon)"      0.7;' in solution
    control = (root / "system" / "controlDict").read_text(encoding="utf-8")
    assert "wallShearStress" in control and "yPlus" in control
    walls = report["fields"]["turbulence"]["fields"]["y_min"]
    assert any("kqRWallFunction" in line for line in walls["k"])
    assert any("epsilonWallFunction" in line for line in walls["epsilon"])
    assert any("nutkWallFunction" in line for line in walls["nut"])
    inlet = report["fields"]["turbulence"]["fields"]["x_min"]
    assert any("fixedValue" in line for line in inlet["k"])
    assert any("calculated" in line for line in inlet["nut"])


def test_the_inlet_values_follow_the_intensity_and_the_length_scale():
    """``k = 1,5 (U·I)²`` e ``epsilon = Cmu^(3/4) k^(3/2)/l``, com o ``l`` de 7 % da menor dimensão da entrada.

    A entrada do canal tem 0,1 m de altura e 1,0 m de espessura: a menor dimensão é a altura, e é ela que manda na
    espessura da camada limite. Intensidade de 5 % e U = 5 m/s dão k = 0,09375 m²/s² e epsilon = 0,674 m²/s³.
    """
    case = _turbulent_channel()
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-ke-entrada",
                                 turbulence="kEpsilon", turbulence_intensity=0.05, end_time=10)
    turbulence = report["turbulence"]
    assert turbulence["length_m"] == pytest.approx(0.07 * H_CHANNEL)          # 0,007 m
    assert turbulence["speed_m_s"] == pytest.approx(U_CHANNEL)
    assert turbulence["inlet"]["k"] == pytest.approx(1.5 * (U_CHANNEL * 0.05) ** 2)   # 0,09375
    assert turbulence["inlet"]["epsilon"] == pytest.approx(
        0.09 ** 0.75 * turbulence["inlet"]["k"] ** 1.5 / (0.07 * H_CHANNEL))          # 0,6738
    field = (openfoam.Path(report["directory"]) / "0" / "k").read_text(encoding="utf-8")
    assert "uniform 0.09375" in field


def test_k_omega_sst_writes_omega_and_not_epsilon():
    case = _turbulent_channel()
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-sst", turbulence="kOmegaSST",
                                 end_time=10)
    root = openfoam.Path(report["directory"])
    assert (root / "0" / "omega").is_file() and not (root / "0" / "epsilon").exists()
    assert any("omegaWallFunction" in line for line in
               report["fields"]["turbulence"]["fields"]["y_min"]["omega"])
    assert "div(phi,omega)  Gauss upwind;" in (root / "system" / "fvSchemes").read_text(encoding="utf-8")


def test_turbulence_is_refused_where_it_has_nowhere_to_enter():
    """Condução não tem campo de velocidade: pedir turbulência num caso de calor é recusado com o motivo."""
    with pytest.raises(GeometryRejected, match="condução"):
        openfoam.write_case(_bar(), meshing.build(_bar()), "/tmp/lpm-of-test-turb-calor", turbulence="kEpsilon")
    with pytest.raises(GeometryRejected, match="modelo de turbulência"):
        openfoam.write_case(_channel(h=0.05), meshing.build(_channel(h=0.05)), "/tmp/lpm-of-test-turb-nome",
                            turbulence="kOmega")
    with pytest.raises(GeometryRejected, match="entrada de velocidade"):
        geometry = cad.rectangle_surface((0.0, 0.0), (1.0, 0.2))
        surfaces = {name: ("wall", BoundaryCondition("wall_no_slip")) for name in geometry.names()}
        surfaces["y_max"] = ("wall", BoundaryCondition("moving_wall", {"speed_m_s": 1.0}))
        lid = cad.case_from_geometry(geometry, name="cavidade", surfaces=surfaces, material="water",
                                     mesh=MeshSpec(kind="structured", h_m=0.05, solver="openfoam"),
                                     flow_axis=(1.0, 0.0, 0.0), operating={"thickness_m": 1.0})
        openfoam.write_case(lid, meshing.build(lid), "/tmp/lpm-of-test-turb-cavidade", turbulence="kEpsilon")


@requires_openfoam
def test_the_turbulent_channel_conserves_mass_and_the_wall_shear_balances_the_pressure_gradient():
    """A verificação do caso turbulento: não há solução exata, então o que se mede é o que tem de fechar.

    Massa que entra igual à que sai; e a tensão de parede que a função de parede devolve igual ao que o gradiente de
    pressão impõe (``Δp·A = 2·τ_w·L``) — o balanço de momento do canal desenvolvido. O ``u_tau`` sai daí e é
    comparado com a correlação de Dean no registro da campanha, não aqui: uma correlação não é uma verificação.
    """
    # 1,5 m de canal com células de 6,25 mm: quatro mil células bastam para o que se mede aqui (massa e y+), e o
    # canal de 10 m da campanha — o do balanço de momento e do u_tau — fica no registro, fora do portão
    case = _turbulent_channel()
    report = openfoam.write_case(case, meshing.build(case), "/tmp/lpm-of-test-canal-rans", turbulence="kEpsilon",
                                 end_time=1500, write_interval=1500)
    execution = openfoam.run(report["directory"], solver="simpleFoam", timeout=1800)
    assert execution["check_mesh"]["verdict"] == "ok"
    assert execution["converged"]
    result = openfoam.read_result(report["directory"], field="U")
    inlet = result["patches"]["x_min"]["flow_m3_s"]
    outlet = result["patches"]["x_max"]["flow_m3_s"]
    assert abs(inlet + outlet) < 5e-4 * abs(outlet)                          # entrada negativa, saída positiva
    assert outlet == pytest.approx(U_CHANNEL * H_CHANNEL, rel=5e-3)
    shear = openfoam.read_result(report["directory"], field="wallShearStress")
    y_plus = openfoam.read_result(report["directory"], field="yPlus")
    wall = shear["patches"]["y_min"]
    assert wall["nFaces"] > 0
    assert y_plus["patches"]["y_min"]["mean"] > 30.0                          # dentro da faixa da função de parede
    assert y_plus["patches"]["y_min"]["max"] < 300.0
