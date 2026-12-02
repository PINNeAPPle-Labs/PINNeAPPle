"""The whole catalogue: every design space draws, builds and answers, and the answer is the physics it claims.

The parametrized test is the gate that makes adding a family safe — a family that cannot produce a field, or produces
a constant one, fails here before it reaches a dataset. The named tests check a handful of references against something
outside themselves: the Kirsch factor of three, the three times the load the hole's edge carries; the skin depth of
copper at the frequency the field decays by; the Stefan problem's solid fraction; the plug-flow reactor's first-order
conversion. A model fitted to a wrong reference trains perfectly and means nothing, so the reference is what is
checked first.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from pinneapple_neural.lpm_families_solver import calculix_available, openfoam_available
from pinneapple_neural.lpm_pipeline import build, draw, families
from pinneapple_neural.lpm_real_reservoir import dataset_root as reservoir_root
from pinneapple_neural.lpm_shift_wing import compact_path as shift_wing_path

CATALOGUE = families()
NAMES = sorted(CATALOGUE)
#: as famílias cuja referência é um solver ou a campanha de outro: sem o binário ou sem o dado não há campo a conferir,
#: e o teste tem de dizer isso em vez de falhar — o catálogo continua válido numa máquina sem OpenFOAM, sem CalculiX e
#: sem o dataset do reservatório
SOLVER = {"pp_channelbump": openfoam_available(), "pp_contact2d": calculix_available(),
          "pp_cavity_ghia": openfoam_available(),
          # o aerofólio RANS custa ~100 s por caso: o portão dele roda com PINNEAPPLE_SLOW_GATES=1, e fora disso a
          # família continua coberta por tests/test_lpm_airfoil_cfd.py, que confere a geometria sem resolver nada
          "pp_airfoil_cfd": openfoam_available() and bool(os.environ.get("PINNEAPPLE_SLOW_GATES")),
          "pp_reservoir_opm": (reservoir_root() / "dataset.npz").is_file(),
          "pp_shift_wing": shift_wing_path().is_file()}
PARAMS = [pytest.param(name, marks=pytest.mark.skipif(not SOLVER[name], reason="a referência desta família não está "
                                                                              "disponível nesta máquina"))
          if name in SOLVER else name for name in NAMES]
#: the families whose outline follows the design, so their point count is a property of the design and not a constant
LEGACY = {"pp_fin", "pp_airfoil", "pp_nozzle", "pp_exchanger", "pp_bracket", "pp_airfoil_rans"}


@pytest.mark.parametrize("name", PARAMS)
def test_every_family_in_the_catalogue_draws_builds_and_answers(name):
    family = CATALOGUE[name]
    specs = family.specs()[:1] if family.specs() is not None else draw(family, 1, 1, seed=3)
    design = build(family, specs[0])
    points, target = design.points.numpy(), design.target.numpy()
    # the five 2-D families of the first release declare an approximate point count while their outline changes with
    # the design; everything added since declares exactly what it returns, and this test is what keeps that true
    if name not in LEGACY:
        assert points.shape == (family.n_points, family.dim), f"{name}: the geometry is not the one it declares"
    assert points.shape[1] == family.dim
    assert target.shape == (points.shape[0], family.n_fields)
    assert np.all(np.isfinite(points)) and np.all(np.isfinite(target)), f"{name}: non-finite in the design"
    assert float(target.std()) > 1e-9, f"{name}: the field does not vary, so there is nothing to learn"
    assert family.reference.name and family.reference.citation and len(family.reference.assumptions) >= 3
    assert family.tolerance > 0.0
    assert len(family.field_scale) == family.n_fields


@pytest.mark.parametrize("name", PARAMS)
def test_every_family_refuses_a_design_it_cannot_represent(name):
    """``validate`` returns a sentence or nothing — and the two cannot be confused, which is why it is not a bool."""
    family = CATALOGUE[name]
    specs = family.specs()[:1] if family.specs() is not None else draw(family, 1, 1, seed=7)
    verdict = family.validate(specs[0])
    assert isinstance(verdict, str)
    assert not verdict, f"{name} rejects a design it just drew: {verdict}"


# --------------------------------------------------------------------------------------- the references, spot-checked
def test_the_plate_carries_three_times_the_load_at_the_hole():
    """Kirsch: three at the edge facing the load, minus one at ninety degrees. It is the number every stress-
    concentration chart starts from, and it does not come from this family."""
    from pinneapple_neural.lpm_families_programme import Plate

    family = Plate()
    spec = family.draw_one = None
    from pinneapple_neural.lpm_pipeline import DesignSpec

    spec = DesignSpec({"hole_mm": 20.0, "plate_width_mm": 200.0, "thickness_mm": 5.0}, {"tension_mpa": 100.0})
    points, _ = family.points_and_normals(spec)
    stress = family.field(spec)[:, 0]
    radius = np.linalg.norm(points, axis=1)
    edge = np.isclose(radius, radius.min())
    angle = np.arctan2(points[edge, 1], points[edge, 0])
    on_axis = stress[edge][np.argmin(np.abs(angle))]
    at_pole = stress[edge][np.argmin(np.abs(angle - 0.5 * math.pi))]
    assert at_pole == pytest.approx(300.0, rel=0.02)      # three times the load, on the axis across it
    assert on_axis == pytest.approx(-100.0, rel=0.02)     # and a compression along it



def test_the_eddy_current_decays_exponentially_over_the_skin_depth():
    """J(z) = J0 exp(-z/delta) with delta = sqrt(2/(omega mu sigma)): the profile, not one sampled point, is what the
    family has to reproduce."""
    from pinneapple_neural.lpm_families_programme import EddyCurrent
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = EddyCurrent()
    spec = DesignSpec({"thickness_mm": 20.0, "conductivity_ms_m": 58.0, "relative_mu": 1.0},
                      {"frequency_khz": 10.0, "surface_density_a_mm2": 1.0})
    sigma, mu, omega = 58e6, 4e-7 * math.pi, 2 * math.pi * 1e4
    depth = math.sqrt(2.0 / (omega * mu * sigma))
    points, _ = family.points_and_normals(spec)
    expected = np.exp(-points[:, 0] / depth)
    assert np.allclose(family.field(spec)[:, 0], expected, atol=1e-6)
    assert depth == pytest.approx(0.66e-3, rel=0.05)                 # copper at 10 kHz: the number in every table


def test_the_reactor_conversion_follows_the_first_order_law():
    """1 - exp(-k t) along the tube, with the rate at the inlet: the family's own field at the outlet."""
    from pinneapple_neural.lpm_families_advanced import Reactor
    from pinneapple_neural.lpm_families_programme import P1_FAMILIES  # noqa: F401  (the module imports cleanly)
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = Reactor()
    spec = DesignSpec({"length_m": 10.0, "rate_constant_per_s": 0.5, "tube_mm": 50.0},
                      {"residence_s": 4.0, "inlet_temp_c": 200.0, "adiabatic_rise_k": 0.0})
    field = family.field(spec)[:, 0]
    assert float(field.max()) == pytest.approx(1.0 - math.exp(-0.5 * 4.0), rel=0.02)


def test_the_billet_has_its_core_colder_than_its_skin_and_equalises_with_time():
    """The two ends of the series a furnace engineer uses: a steep profile early, a flat one once the heat has
    arrived. Both are properties of the Bessel solution, not of this family."""
    from pinneapple_neural.lpm_families_programme import Billet
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = Billet()
    geometry = {"diameter_mm": 200.0, "conductivity_w_mk": 30.0}
    early = DesignSpec(geometry, {"surface_temp_c": 1200.0, "core_temp_c": 20.0, "time_s": 200.0})
    late = DesignSpec(geometry, {"surface_temp_c": 1200.0, "core_temp_c": 20.0, "time_s": 650.0})
    assert not family.validate(early) and not family.validate(late)
    radius = np.linalg.norm(family.points_and_normals(early)[0], axis=1)
    centre, skin = radius < 1e-9, np.isclose(radius, radius.max())
    profile = family.field(early)[:, 0]
    assert float(profile[centre].mean()) < float(profile[skin].mean())
    assert float(family.field(late)[:, 0].std()) < float(profile.std())      # the gradient dies with time
    assert float(family.field(late).max()) == pytest.approx(1200.0, abs=5.0)


def test_the_separator_lets_big_droplets_go_and_keeps_the_small_ones():
    """Carryover falls with droplet size and rises with gas flow: the two directions a separator's cut diameter has."""
    from pinneapple_neural.lpm_families_advanced import Separator
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = Separator()
    geometry = {"vessel_m": 4.0, "diameter_m": 1.5, "nozzle_mm": 150.0}
    small = family.field(DesignSpec(geometry, {"gas_flow_m3h": 4000.0, "droplet_um": 30.0,
                                               "density_ratio": 0.001}))
    large = family.field(DesignSpec(geometry, {"gas_flow_m3h": 4000.0, "droplet_um": 300.0,
                                               "density_ratio": 0.001}))
    fast = family.field(DesignSpec(geometry, {"gas_flow_m3h": 12000.0, "droplet_um": 30.0,
                                              "density_ratio": 0.001}))
    assert float(large.mean()) < float(small.mean())
    assert float(fast.mean()) > float(small.mean())


def test_the_five_that_publish_their_data_carry_the_licence_with_them():
    """A family over somebody else's corpus has to say whose it is and under what terms, in the card."""
    published = [family for family in CATALOGUE.values() if family.reference.provenance]
    assert published, "the catalogue is supposed to contain at least the two published campaigns"
    for family in published:
        assert family.reference.licence, f"{family.name} comes from {family.reference.provenance} with no licence"


def test_every_equation_is_latex_that_compiles():
    """A equação vai para o PDF composta, não escrita: uma que não compila é um quadrado no lugar de um símbolo.

    O mathtext do matplotlib é quem compõe, e ele recusa em silêncio o que não entende — por isso o teste desenha
    cada linha aqui, onde a falha aparece com o nome da família, e não no PDF, onde apareceria como um espaço em
    branco que ninguém confere.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from benchmarks.lpm_campaign import families_by_name
    from pinneapple_neural.lpm_equations import EQUATIONS

    assert set(EQUATIONS) == set(families_by_name()), "toda família tem de declarar a física que resolve"
    for family, lines in EQUATIONS.items():
        assert lines and all("$" not in line for line in lines)     # quem renderiza envolve em $
        for line in lines:
            figure = plt.figure(figsize=(0.01, 0.01))
            try:
                figure.text(0.0, 0.0, f"${line}$", fontsize=9)
                figure.canvas.draw()
            except Exception as exc:                                # noqa: BLE001 - é o teste que reporta
                pytest.fail(f"{family}: a equação não compila em mathtext ({exc})")
            finally:
                plt.close(figure)


# ------------------------------------------------------------------------------ a malha, quando a família sabe a sua
def _boundary_edges(faces: np.ndarray) -> int:
    """Arestas que só um triângulo usa: zero é uma superfície fechada, e o número é onde ela está aberta."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum())


@pytest.mark.parametrize("name, open_edges", [
    # fechados: a caixa dupla do suporte, a esfera da antena, a chapa do dissipador com as sete aletas, o espelho
    # de tubos com os nove furos passantes
    ("pp_bracket3d", 0), ("pp_antenna", 0), ("pp_fin3d", 0), ("pp_exchanger3d", 0),
    # abertos onde o corpo é aberto: o bocal na garganta e na saída (8 + 8), a válvula nos dois bocais, a pilha e o
    # tubo de erosão cortados nas pontas, a camisa do moinho nas duas bocas, as duas cascas da asa e as quatro do avião
    ("pp_nozzle3d", 16), ("pp_valve", 20), ("pp_offshore", 24), ("pp_pipeerosion", 24), ("pp_mill", 64),
    ("pp_wing3d", 160), ("pp_aircraft", 320),
])
def test_a_family_that_knows_its_body_hands_over_a_mesh_and_not_only_points(name, open_edges):
    """O corpo que a família escreve — duas caixas, um cone, uma esfera, uma asa — é uma malha, e o render usa ela.

    O teste cobra as quatro propriedades que fazem a diferença numa figura: os vértices são finitos, os índices existem,
    a superfície é o que a geometria é (fechada onde o corpo é fechado, aberta nas pontas onde ele é aberto) e as faces
    apontam para fora — um corpo com as normais para dentro não é o mesmo corpo, e isso não aparece na imagem.
    """
    from benchmarks.lpm_campaign import families_by_name
    from pinneapple_neural.lpm_meshes import signed_volume

    family = families_by_name()[name]
    spec = family.specs()[0] if family.specs() is not None else draw(family, 1, 1, seed=11)[0]
    mesh = family.geometry_mesh(spec)
    assert mesh is not None, f"{name} deveria saber a própria malha"
    vertices, faces = np.asarray(mesh[0], float), np.asarray(mesh[1], np.int64)
    assert vertices.ndim == 2 and vertices.shape[1] == 3 and np.all(np.isfinite(vertices))
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert faces.min() >= 0 and faces.max() < len(vertices)
    assert len(faces) > 50
    assert _boundary_edges(faces) == open_edges, f"{name}: arestas de borda fora do esperado"
    assert signed_volume(vertices, faces) > 0.0, f"{name}: a malha aponta para dentro do corpo"


def test_the_fin_heat_sink_mesh_is_the_base_plus_the_fins_and_nothing_else():
    """A caixa que a família escreve tem volume analítico: a chapa mais ``n`` aletas é uma conta, não uma expectativa.

    É o teste que teria pego a malha que faltava: o dissipador era uma nuvem de 950 pontos e o volume dele não era
    verificável; agora a malha é o corpo, e o corpo tem uma fórmula.
    """
    from benchmarks.lpm_campaign import families_by_name
    from pinneapple_neural.lpm_meshes import signed_volume

    family = families_by_name()["pp_fin3d"]
    spec = family.specs()[0] if family.specs() is not None else draw(family, 1, 1, seed=11)[0]
    vertices, faces = family.geometry_mesh(spec)
    base, fins = family._boxes(spec)
    solid = float(np.prod(base[1] - base[0]) + sum(np.prod(hi - lo) for lo, hi in fins))
    assert signed_volume(vertices, faces) == pytest.approx(solid, rel=1e-6)


def test_the_remaining_families_say_they_have_no_mesh_instead_of_inventing_one():
    """O gancho é opcional e o silêncio dele é explícito: quem não escreve o corpo devolve ``None``.

    ``pp_car`` é o caso real: o Ahmed body é gerado por um solver de contorno e a campanha guarda os pontos na
    superfície, não as faces, então ele continua sendo desenhado pela nuvem — e a legenda diz isso.
    """
    from benchmarks.lpm_campaign import families_by_name

    meshed = {"pp_bracket3d", "pp_nozzle3d", "pp_antenna", "pp_fin3d", "pp_exchanger3d", "pp_wing3d",
              "pp_aircraft", "pp_valve", "pp_offshore", "pp_mill", "pp_pipeerosion"}
    for name, family in families_by_name().items():
        if name in meshed:
            continue
        if name in SOLVER and not SOLVER[name]:
            continue                     # sem o dado da referência não há projeto a construir (ver SOLVER acima)
        spec = None if family.specs() is None else family.specs()[:1]
        drawn = draw(family, 1, 1, seed=13)[0] if spec is None else spec[0]
        assert family.geometry_mesh(drawn) is None, f"{name} inventou uma malha que não tem"
    assert "pp_car" not in meshed                            # e o caso real está coberto, não esquecido


# ------------------------------------------------------- Space & Propulsion e Multiphysics: a referência, por fora
def test_the_thermal_shield_surface_temperature_is_the_closed_form_and_the_energy_is_what_went_in():
    """``T(0) = T₀ + 2q''√(αt/π)/k`` e ``ρc∫(T−T₀)dx = q''t``: as duas fechadas, conferidas contra o campo.

    A primeira pegou um erro de ``√(αt/π)`` escrito como ``√(t/(πα))`` — um fator de α, invisível num gráfico e
    grosseiro no portão de contorno. A segunda é a conservação: a solução de fluxo constante guarda exatamente o
    calor que entrou, e nenhum outro perfil guarda.
    """
    import math

    from pinneapple_neural.lpm_families_space import ThermalShield
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = ThermalShield()
    spec = DesignSpec({"thickness_mm": 60.0, "conductivity_w_mk": 0.8, "density_kg_m3": 700.0,
                       "specific_heat_j_kgk": 1200.0, "nose_radius_m": 0.6},
                      {"speed_km_s": 3.0, "freestream_density_kg_m3": 1.0e-4, "initial_temp_k": 300.0,
                       "time_s": 40.0})
    assert not family.validate(spec)
    points, _ = family.points_and_normals(spec)
    field = family.field(spec)
    alpha = 0.8 / (700.0 * 1200.0)
    flux = 1.83e-4 * math.sqrt(1.0e-4 / 0.6) * 3000.0 ** 3
    surface = 300.0 + 2.0 * flux * math.sqrt(alpha * 40.0 / math.pi) / 0.8
    assert field[0, 0] == pytest.approx(surface, rel=1e-9)
    assert field[-1, 0] - field[0, 0] < 0.0                       # o fundo está mais frio que a face
    absorbed = family.field_integral(spec, points, field)
    # o trapézio em 96 pontos custa 0,1 %: o portão de conservação compara previsão e alvo *na mesma quadratura*,
    # então o viés se cancela e o que sobra é o do modelo — aqui a conta é contra a fechada, com a folga da regra
    assert absorbed == pytest.approx(flux * 40.0, rel=3e-3)


def test_the_cryogenic_tank_warms_outwards_and_carries_the_same_heat_at_every_radius():
    """Um casco esférico em regime permanente: ``Q = 4πk r² dT/dr`` é o mesmo número em toda seção, e T sobe para fora.

    O sinal já esteve trocado e o campo dava −235 K — um número finito, um resíduo de Laplace impecável e um corpo
    impossível. Este teste é o que separa os dois casos.
    """
    from pinneapple_neural.lpm_families_space import CryoTank
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = CryoTank()
    spec = DesignSpec({"insulation_mm": 80.0, "tank_radius_m": 1.2, "conductivity_w_mk": 0.02},
                      {"ambient_k": 300.0, "cryo_k": 20.0, "convection_w_m2k": 10.0})
    points, _ = family.points_and_normals(spec)
    field = family.field(spec)
    assert np.all(np.diff(field[:, 0]) > 0.0), "a temperatura tem de crescer de dentro para fora"
    assert field[0, 0] == pytest.approx(20.0) and 20.0 < field[-1, 0] < 300.0
    carrier = family.field_integral(spec, points, field)
    assert carrier == pytest.approx(family.engineering_metrics(spec, points, field)["heat_leak_w"], rel=2e-2)


def test_the_radiator_root_is_the_hot_end_and_the_panel_radiates_what_it_receives():
    """O calor entra na raiz: a raiz é o ponto mais quente, e o que as duas faces irradiam é o que entrou."""
    from pinneapple_neural.lpm_families_space import SpacecraftThermal
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = SpacecraftThermal()
    spec = DesignSpec({"panel_length_m": 1.0, "panel_width_m": 1.0, "thickness_mm": 4.0,
                       "conductivity_w_mk": 250.0, "emissivity": 0.85},
                      {"dissipation_w": 600.0, "solar_flux_w_m2": 400.0, "absorptivity": 0.2, "sink_k": 200.0})
    points, _ = family.points_and_normals(spec)
    field = family.field(spec)
    assert np.argmax(field[:, 0]) == 0, "a raiz é o ponto mais quente"
    assert np.all(np.diff(field[:, 0]) <= 1e-9)
    inflow = 600.0 + 0.2 * 400.0 * 1.0 * 1.0
    # 2 % é o trapézio na raiz, onde o gradiente é grande: o portão compara previsão e alvo na mesma quadratura
    assert family.field_integral(spec, points, field) == pytest.approx(inflow, rel=3e-2)


def test_the_sloshing_frequency_is_the_handbook_one_for_a_unit_tank():
    """R = 1 m e h = 2 m: ω = √(gk tanh kh) com k = 1,8412 dá 0,676 Hz — o número que se confere numa tabela."""
    import math

    from pinneapple_neural.lpm_families_space import Slosh
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = Slosh()
    spec = DesignSpec({"tank_radius_m": 1.0, "fill_fraction": 1.0}, {"amplitude_m": 0.01})
    assert not family.validate(spec)
    wavenumber = 1.8411837813406593
    omega = math.sqrt(9.80665 * wavenumber * math.tanh(wavenumber * 2.0)) / (2.0 * math.pi)
    points, _ = family.points_and_normals(spec)
    metrics = family.engineering_metrics(spec, points, family.field(spec))
    assert metrics["omega_hz"] == pytest.approx(omega, rel=1e-9)
    assert metrics["omega_hz"] == pytest.approx(0.676, rel=2e-3)


def test_the_recuperator_keeps_both_inlets_and_hands_over_the_same_heat_on_both_sides():
    """Num trocador sem perdas, o calor que a corrente quente perde é o que a fria ganha — e as entradas são dadas."""
    from pinneapple_neural.lpm_families_multiphysics import ConjugateHeat
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = ConjugateHeat()
    spec = DesignSpec({"length_m": 0.8, "wall_thickness_mm": 2.0, "wall_conductivity_w_mk": 180.0,
                       "channel_height_mm": 4.0},
                      {"hot_inlet_c": 600.0, "cold_inlet_c": 80.0, "hot_velocity_m_s": 8.0,
                       "cold_velocity_m_s": 8.0})
    assert not family.validate(spec)
    points, _ = family.points_and_normals(spec)
    field = family.field(spec)
    hot, cold, wall = field[:, 0], field[:, 1], field[:, 2]
    assert hot[0] == pytest.approx(600.0) and cold[-1] == pytest.approx(80.0)
    _, _, capacity_hot, capacity_cold = family._properties(spec)
    given = capacity_hot * (hot[0] - hot[-1])
    taken = capacity_cold * (cold[0] - cold[-1])
    assert given > 0.0 and taken == pytest.approx(given, rel=0.2)   # 20 % vai para a condução axial da parede
    assert wall[0] > cold[0] and wall[-1] < hot[-1]


def test_the_wing_is_clamped_at_the_root_and_free_at_the_tip():
    """Flecha nula e torção máxima no engaste; nenhuma torção na ponta livre. A ordem é a da viga, não a do desenho."""
    from pinneapple_neural.lpm_families_multiphysics import Aeroelastic
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = Aeroelastic()
    spec = DesignSpec({"span_m": 12.0, "chord_m": 1.5, "ei_n_m2": 6.0e7, "gj_n_m2": 4.0e5, "ea_offset": 0.08},
                      {"speed_fraction": 0.5, "alpha_deg": 6.0, "air_density_kg_m3": 1.1})
    assert not family.validate(spec)
    field = family.field(spec)
    deflection, twist = field[:, 0], field[:, 1]
    assert deflection[0] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(deflection) >= 0.0), "a flecha cresce da raiz para a ponta"
    assert twist[-1] == pytest.approx(0.0, abs=1e-9), "a ponta é livre: não há torção ali"
    assert twist[0] < 0.0, "a carga atrás do eixo elástico torce a asa para baixo"
    points, _ = family.points_and_normals(spec)
    speeds = family.engineering_metrics(spec, points, field)
    assert speeds["margin"] == pytest.approx(0.5)


def test_the_consolidation_starts_at_the_full_load_and_drains_from_the_top():
    """``u(z,0) = p₀`` no interior, ``u(0,t) = 0`` no dreno, e menos pressão quanto mais tempo passa."""
    from pinneapple_neural.lpm_families_multiphysics import Poroelastic
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = Poroelastic()
    geometry = {"layer_m": 6.0, "cv_m2_s": 1.0e-7, "mv_1_per_mpa": 0.2}
    early = DesignSpec(geometry, {"load_kpa": 200.0, "time_days": 10.0})
    late = DesignSpec(geometry, {"load_kpa": 200.0, "time_days": 200.0})
    assert not family.validate(early) and not family.validate(late)
    start, stop = family.field(early)[:, 0], family.field(late)[:, 0]
    assert start[0] == pytest.approx(0.0) and stop[0] == pytest.approx(0.0)
    assert start[len(start) // 2] > stop[len(stop) // 2] > 0.0
    points, _ = family.points_and_normals(early)
    assert family.engineering_metrics(early, points, start)["degree_of_consolidation"] < \
        family.engineering_metrics(late, points, stop)["degree_of_consolidation"]


def test_the_restrained_plate_carries_no_net_force_and_a_nonzero_moment():
    """A tensão térmica é self-equilibrada: ``∫σ dz = 0`` e ``∫σ(z−t/2)dz ≠ 0`` — é o momento que a distribuição carrega."""
    from pinneapple_neural.lpm_families_multiphysics import ThermalStress
    from pinneapple_neural.lpm_pipeline import DesignSpec

    family = ThermalStress()
    spec = DesignSpec({"thickness_mm": 25.0, "youngs_gpa": 200.0, "alpha_1e6_per_k": 12.0, "poisson": 0.3,
                       "gradient_curve": 0.3},
                      {"delta_t_k": 150.0})
    assert not family.validate(spec)
    points, _ = family.points_and_normals(spec)
    field = family.field(spec)[:, 0]
    zeta = np.linspace(0.0, 1.0, len(field))
    assert np.trapezoid(field, zeta) == pytest.approx(0.0, abs=2.0)          # a força resultante é nula
    assert abs(family.field_integral(spec, points, field[:, None])) > 1.0    # o momento não é
    boundary = family.field_boundaries(spec, points)[0]
    assert float(field[0]) == pytest.approx(boundary[2], rel=1e-12)
