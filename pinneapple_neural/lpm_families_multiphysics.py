"""A coleção Multiphysics: quatro espaços de projeto em que dois fenômenos se acoplam, e o campo é o acoplamento.

Um modelo multifísico não é um modelo que prevê duas grandezas: é um modelo em que a segunda existe por causa da
primeira. As quatro famílias aqui são escolhidas para que essa dependência seja *medível* — cada uma declara uma
quantidade que só fecha se o acoplamento estiver certo:

| Família | Acoplamento | Campo | Referência |
|---|---|---|---|
| ``pp_cht`` | convecção + condução na parede | T quente, fria e da parede ao longo do trocador (°C) | trocador de calor em contracorrente com condução axial na parede, resolvido como um sistema linear acoplado |
| ``pp_aeroelastic`` | aerodinâmica + elasticidade | flecha (m) e torção (°) ao longo da envergadura | carga elíptica de Hunsaker sobre Euler-Bernoulli e torção de Saint-Venant, com a velocidade de divergência |
| ``pp_poroelastic`` | escoamento em meio poroso + deformação | excesso de pressão intersticial (kPa) no perfil | consolidação 1-D de Terzaghi, série exata de Fourier |
| ``pp_thermalstress`` | temperatura + elasticidade | tensão normal (MPa) na espessura | tensão térmica de Timoshenko-Goodier para placa restringida com gradiente na espessura |

Os portões do VeriPhysics que estas famílias respondem são os do acoplamento, não os de um campo só: o balanço de
energia entre as duas correntes (:meth:`ConjugateHeat.field_integral`), a continuidade da interface quente-parede-fria
(:meth:`ConjugateHeat.field_residual`), o equilíbrio de momento da tensão térmica (:meth:`ThermalStress.field_integral`)
e o momento fletor que a carga aerodinâmica produz (:meth:`Aeroelastic.field_residual`).
"""
from __future__ import annotations

import math

import numpy as np

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["P4_FAMILIES", "Aeroelastic", "ConjugateHeat", "Poroelastic", "ThermalStress"]

#: ar a 500 K, a temperatura de filme de um recuperador de forno: uma propriedade para as duas correntes
RHO_GAS, CP_GAS, MU_GAS, K_GAS, PR_GAS = 0.697, 1030.0, 2.70e-5, 0.0407, 0.68
NU_LAMINAR_PLATE = 7.54          # placas paralelas, parede a temperatura constante, regime desenvolvido


def _profile(n: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    """``n`` pontos ao longo de um perfil 1-D de ``length`` metros, com normais fora do corpo."""
    s = np.linspace(0.0, length, n)
    return np.stack([s, np.zeros_like(s)], axis=1), np.tile(np.array([0.0, 1.0]), (n, 1))


# ====================================================================================== pp_cht: transferência conjugada
class ConjugateHeat(FieldFamily):
    """Recuperador em contracorrente: as duas correntes e a parede que as acopla, resolvidas juntas.

    A referência é o sistema de três equações que um trocador compacto realmente obedece: a corrente quente cede
    calor à parede, a fria o recebe, e a parede conduz **axialmente** — é essa condução que faz o problema ser
    conjugado e não duas aletas independentes. As três são resolvidas como um sistema linear de 3N incógnitas, e é
    por isso que ``implements`` é ``"solver"``. O que ela não contém: a entrada térmica de cada canal (o regime é
    desenvolvido, Nu = 7,54), a queda de pressão, a radiação da carcaça e a mudança de propriedades com a temperatura
    — as propriedades do gás são as de 500 K, uma para as duas correntes.
    """

    name = "pp_cht"
    title = "Recuperador conjugado: as duas correntes e a parede, com condução axial na parede"
    domain = "multiphysics / transferência de calor conjugada, trocador de calor compacto"
    dim = 2
    field_names = ("t_hot_c", "t_cold_c", "t_wall_c")
    field_units = ("degC", "degC", "degC")
    field_scale = (400.0, 400.0, 400.0)
    characteristic_length_m = 1.0
    n_points = 64
    tolerance = 0.05
    equations = EQUATIONS["pp_cht"]
    geometry_params = {"length_m": (0.2, 1.5)}
    geometry_features = {"wall_thickness_mm": (0.5, 4.0), "wall_conductivity_w_mk": (15.0, 400.0),
                         "channel_height_mm": (1.0, 10.0)}
    operating_params = {"hot_inlet_c": (350.0, 900.0), "cold_inlet_c": (20.0, 150.0),
                        "hot_velocity_m_s": (1.0, 20.0), "cold_velocity_m_s": (1.0, 20.0)}
    reference = Reference(
        name="counterflow recuperator solved as a coupled three-equation boundary-value problem",
        citation=("Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 8 (laminar Nu for parallel "
                  "plates), ch. 11 (effectiveness, wall conduction); Shah & Sekulić, Fundamentals of Heat Exchanger "
                  "Design (2003) ch. 4 and 12 (axial wall conduction in compact exchangers)"),
        assumptions=("regime laminar desenvolvido nos dois canais: Nu = 7,54, sem comprimento de entrada",
                     "contracorrente pura, com as duas entradas nas pontas opostas",
                     "propriedades do gás constantes, as do ar a 500 K, iguais nas duas correntes",
                     "parede com condução axial e sem gradiente na espessura; carcaça adiabática e sem radiação"),
        implements="solver",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    def validate(self, spec: DesignSpec) -> str:
        if float(spec.operating["hot_inlet_c"]) <= float(spec.operating["cold_inlet_c"]):
            return "a corrente quente não está mais quente que a fria"
        if float(spec.geometry["length_m"]) <= 0.0 or float(spec.geometry["channel_height_mm"]) <= 0.0:
            return "geometria sem comprimento ou sem canal"
        return ""

    # -- referência ----------------------------------------------------------------------------------------------
    def _properties(self, spec: DesignSpec) -> tuple[float, float, float, float]:
        """``(h_hot, h_cold, C_hot, C_cold)`` por metro de largura: o filme e a capacidade das duas correntes."""
        height = float(spec.geometry["channel_height_mm"]) * 1e-3
        hydraulic = 2.0 * height
        film = NU_LAMINAR_PLATE * K_GAS / hydraulic                     # W/m2K
        capacity_hot = RHO_GAS * float(spec.operating["hot_velocity_m_s"]) * height * CP_GAS
        capacity_cold = RHO_GAS * float(spec.operating["cold_velocity_m_s"]) * height * CP_GAS
        return film, film, capacity_hot, capacity_cold

    def _solve(self, spec: DesignSpec) -> np.ndarray:
        """As três temperaturas nos nós, de um sistema linear de 3N — o acoplamento resolvido, não iterado."""
        nodes = self.n_points
        length = float(spec.geometry["length_m"])
        spacing = length / (nodes - 1)
        film_h, film_c, cap_h, cap_c = self._properties(spec)
        wall = float(spec.geometry["wall_conductivity_w_mk"]) * float(spec.geometry["wall_thickness_mm"]) * 1e-3
        hot_in, cold_in = float(spec.operating["hot_inlet_c"]), float(spec.operating["cold_inlet_c"])

        size = 3 * nodes
        matrix = np.zeros((size, size))
        right = np.zeros(size)
        h0, c0, w0 = 0, nodes, 2 * nodes

        for i in range(nodes):
            # corrente quente: entra em x = 0
            row = h0 + i
            if i == 0:
                matrix[row, h0] = 1.0
                right[row] = hot_in
            elif i == nodes - 1:
                matrix[row, h0 + i] = cap_h / spacing + film_h
                matrix[row, h0 + i - 1] = -cap_h / spacing
                matrix[row, w0 + i] = -film_h
            else:
                matrix[row, h0 + i + 1] = cap_h / (2.0 * spacing)
                matrix[row, h0 + i - 1] = -cap_h / (2.0 * spacing)
                matrix[row, h0 + i] = film_h
                matrix[row, w0 + i] = -film_h
            # corrente fria: entra em x = L (contracorrente)
            row = c0 + i
            if i == nodes - 1:
                matrix[row, c0 + i] = 1.0
                right[row] = cold_in
            elif i == 0:
                matrix[row, c0 + i + 1] = cap_c / spacing
                matrix[row, c0 + i] = -cap_c / spacing - film_c
                matrix[row, w0 + i] = film_c
            else:
                matrix[row, c0 + i + 1] = cap_c / (2.0 * spacing)
                matrix[row, c0 + i - 1] = -cap_c / (2.0 * spacing)
                matrix[row, c0 + i] = -film_c
                matrix[row, w0 + i] = film_c
            # parede: condução axial + o que entra de cada lado
            row = w0 + i
            if i == 0:
                matrix[row, w0] = 1.0
                matrix[row, w0 + 1] = -1.0
            elif i == nodes - 1:
                matrix[row, w0 + i] = 1.0
                matrix[row, w0 + i - 1] = -1.0
            else:
                matrix[row, w0 + i + 1] = wall / spacing ** 2
                matrix[row, w0 + i - 1] = wall / spacing ** 2
                matrix[row, w0 + i] = -2.0 * wall / spacing ** 2 - film_h - film_c
                matrix[row, h0 + i] = film_h
                matrix[row, c0 + i] = film_c

        solution = np.linalg.solve(matrix, right)
        return np.stack([solution[h0:h0 + nodes], solution[c0:c0 + nodes], solution[w0:w0 + nodes]], axis=1)

    # -- geometria e campo ---------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _profile(self.n_points, float(spec.geometry["length_m"]))

    def field(self, spec: DesignSpec) -> np.ndarray:
        return self._solve(spec)

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """O calor que a corrente quente entrega, em W por metro de largura: ``C_h(T_h(0) − T_h(L))``.

        É o que tem de fechar com o lado frio num trocador sem perdas. A conta é feita sobre a **previsão**, com as
        duas pontas do campo previsto — então um modelo que erra a queda de temperatura ao longo do canal erra aqui,
        mesmo que acerte a forma.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1, 3)[: len(points)]
        _, _, capacity_hot, _ = self._properties(spec)
        return float(capacity_hot * (values[0, 0] - values[-1, 0]))

    def field_boundaries(self, spec: DesignSpec, points: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """As duas entradas são dadas: a quente em x = 0 no canal 0, a fria em x = L no canal 1.

        A máscara é por ponto **e** por canal — uma máscara só por ponto cobraria a temperatura de entrada da parede,
        que não é dada por ninguém, e o portão mediria outra coisa.
        """
        hot = np.zeros((len(points), 3), dtype=bool)
        cold = np.zeros((len(points), 3), dtype=bool)
        hot[0, 0] = True
        cold[-1, 1] = True
        return [("entrada quente", hot, float(spec.operating["hot_inlet_c"])),
                ("entrada fria", cold, float(spec.operating["cold_inlet_c"]))]

    def field_residual(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> np.ndarray | None:
        """O balanço da corrente quente, ``C_h dT_h/dx + h(T_h − T_w) = 0``, normalizado pelo termo convectivo.

        Não é a equação do calor no fluido: é o balanço de energia de uma corrente com a parede, que é a forma que
        sobra depois de integrar na seção. Um modelo que acerta as duas pontas e inventa o meio erra aqui.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1, 3)[: len(points)]
        x = np.linspace(0.0, float(spec.geometry["length_m"]), len(values))
        film_h, _, capacity_hot, _ = self._properties(spec)
        gradient = np.gradient(values[:, 0], x)
        conduction = capacity_hot * gradient
        exchange = film_h * (values[:, 0] - values[:, 2])
        residual = conduction + exchange
        scale = max(float(np.max(np.abs(exchange))), 1e-12)
        return np.abs(residual) / scale

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A efetividade e o calor trocado — os dois números pelos quais um trocador é escolhido."""
        values = np.asarray(field, dtype=np.float64).reshape(-1, 3)[: len(points)]
        _, _, capacity_hot, _ = self._properties(spec)
        heat = capacity_hot * (values[0, 0] - values[-1, 0])
        hot_in, cold_in = float(spec.operating["hot_inlet_c"]), float(spec.operating["cold_inlet_c"])
        effectiveness = (values[0, 0] - values[-1, 0]) / max(hot_in - cold_in, 1e-9)
        return {"effectiveness": float(effectiveness), "q_per_width_w_m": float(heat),
                "wall_peak_c": float(values[:, 2].max())}


# ================================================================================== pp_aeroelastic: asa flexível
class Aeroelastic(FieldFamily):
    """Asa flexível: a flecha e a torção que a carga aerodinâmica produz, e a velocidade em que ela diverge.

    A referência é o acoplamento clássico de uma asa reta: a carga elíptica de Hunsaker (a que minimiza o arrasto
    induzido) sobre uma viga de Euler-Bernoulli e uma torção de Saint-Venant em série, com a velocidade de divergência
    do modelo de faixa. O que ela não contém: a resposta dinâmica (flutter, que precisa de massa e de fase), o
    empenamento da seção, a não linearidade geométrica de flechas grandes e a variação do centro aerodinâmico com Mach
    — o regime é subsônico incompressível e o escoamento é o preso.
    """

    name = "pp_aeroelastic"
    title = "Asa flexível: flecha e torção sob carga elíptica, e a margem até a divergência"
    domain = "multiphysics / aeroelasticidade, asa reta subsônica"
    dim = 2
    field_names = ("deflection_m", "twist_deg")
    field_units = ("m", "deg")
    field_scale = (0.1, 0.3)
    characteristic_length_m = 5.0
    n_points = 96
    tolerance = 0.06
    equations = EQUATIONS["pp_aeroelastic"]
    geometry_params = {"span_m": (3.0, 25.0)}
    geometry_features = {"chord_m": (0.3, 2.5), "ei_n_m2": (5.0e6, 3.0e8), "gj_n_m2": (2.0e5, 2.0e6),
                         "ea_offset": (0.02, 0.10)}
    operating_params = {"speed_fraction": (0.10, 0.55), "alpha_deg": (0.0, 10.0), "air_density_kg_m3": (0.8, 1.25)}
    reference = Reference(
        name="elliptic (Hunsaker) spanload on an Euler-Bernoulli beam with Saint-Venant torsion and strip divergence",
        citation=("Hunsaker (1937), A general method for determining the airfoil characteristics of monoplanes, and "
                  "the elliptic spanload of lifting-line theory; Bisplinghoff, Ashley & Halfman, Aeroelasticity "
                  "(1955) ch. 3 (beam-rod wing) e ch. 4 (divergence); Timoshenko & Gere, Mechanics of Materials"),
        assumptions=("asa reta de planta elíptica: a carga é elíptica e o Cl é o da seção, 2πα",
                     "viga de Euler-Bernoulli com EI constante e torção de Saint-Venant com GJ constante",
                     "modelo de faixa para a torção: o escoamento é 2-D em cada estação (sem correção de ponta)",
                     "regime incompressível e escoamento preso; a velocidade é dada como fração da de divergência, "
                     "e a resposta dinâmica (flutter) não entra"),
        implements="analytic",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    def validate(self, spec: DesignSpec) -> str:
        if float(spec.operating["speed_fraction"]) <= 0.0:
            return "velocidade não positiva"
        if float(spec.geometry["span_m"]) <= 0.0 or float(spec.geometry["chord_m"]) <= 0.0:
            return "asa sem envergadura ou sem corda"
        return ""

    # -- a referência --------------------------------------------------------------------------------------------
    def _divergence_speed(self, spec: DesignSpec) -> float:
        """``U_D = √(2q_D/ρ)`` com ``q_D = π²GJ/(4b²c²e·a)``, ``a = 2π`` — a divergência da asa em faixa."""
        span = float(spec.geometry["span_m"])
        chord = float(spec.geometry["chord_m"])
        offset = float(spec.geometry["ea_offset"])
        stiffness = float(spec.geometry["gj_n_m2"])
        density = float(spec.operating["air_density_kg_m3"])
        dynamic = math.pi ** 2 * stiffness / (4.0 * span ** 2 * chord ** 2 * offset * 2.0 * math.pi)
        return math.sqrt(2.0 * dynamic / density)

    def _speed(self, spec: DesignSpec) -> float:
        return float(spec.operating["speed_fraction"]) * self._divergence_speed(spec)

    def _spanload(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """``y`` e ``L'(y)`` numa malha fina: a elíptica de Hunsaker para a planta elíptica de corda ``c(y)``."""
        span = float(spec.geometry["span_m"])
        chord = float(spec.geometry["chord_m"])
        alpha = math.radians(float(spec.operating["alpha_deg"]))
        speed = self._speed(spec)
        density = float(spec.operating["air_density_kg_m3"])
        stations = np.linspace(0.0, span / 2.0, 400)
        shape = np.sqrt(np.clip(1.0 - (2.0 * stations / span) ** 2, 0.0, None))
        lift = 0.5 * density * speed ** 2 * chord * 2.0 * math.pi * alpha * shape
        return stations, lift

    def _integrals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``w(y)``, ``θ(y)`` e o momento fletor ``M(y)``, tudo por quadratura na malha fina."""
        stations, lift = self._spanload(spec)
        half = float(spec.geometry["span_m"]) / 2.0
        chord = float(spec.geometry["chord_m"])
        offset = float(spec.geometry["ea_offset"])
        ei = float(spec.geometry["ei_n_m2"])
        gj = float(spec.geometry["gj_n_m2"])
        torque = lift * offset * chord

        # M(y) = ∫_y^{b/2} L'(s)(s - y) ds  e  T(y) = ∫_y^{b/2} τ(s)(s - y) ds
        from_last = np.zeros_like(stations)
        moment = np.zeros_like(stations)
        twist = np.zeros_like(stations)
        for i in range(len(stations) - 2, -1, -1):
            ds = stations[i + 1] - stations[i]
            from_last[i] = from_last[i + 1] + 0.5 * ds * (lift[i + 1] * (half - stations[i + 1])
                                                          + lift[i] * (half - stations[i]))
            moment[i] = from_last[i]
            twist[i] = twist[i + 1] + 0.5 * ds * (torque[i + 1] * (half - stations[i + 1])
                                                  + torque[i] * (half - stations[i]))
        deflection = np.zeros_like(stations)
        slope = np.zeros_like(stations)
        for i in range(1, len(stations)):
            ds = stations[i] - stations[i - 1]
            slope[i] = slope[i - 1] + 0.5 * ds * (moment[i] + moment[i - 1]) / ei
            deflection[i] = deflection[i - 1] + 0.5 * ds * (slope[i] + slope[i - 1])
        return deflection, -twist / gj, moment

    # -- geometria e campo ---------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _profile(self.n_points, float(spec.geometry["span_m"]))

    def field(self, spec: DesignSpec) -> np.ndarray:
        stations, lift = self._spanload(spec)
        deflection, twist, _ = self._integrals(spec)
        y = self.points_and_normals(spec)[0][:, 0]
        return np.stack([np.interp(y, stations, deflection),
                         np.degrees(np.interp(y, stations, twist))], axis=1)

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_residual(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> np.ndarray | None:
        """``EI w'' = M(y)``: a curvatura da flecha tem de carregar o momento da carga elíptica, ponto a ponto.

        É o que separa "uma curva suave" de "a forma da viga". O resíduo é dividido pelo momento máximo, então um
        modelo que erra a flecha por um fator constante aparece mesmo que a forma esteja certa.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1, 2)[: len(points)]
        y = np.linspace(0.0, float(spec.geometry["span_m"]), len(values))
        _, _, moment = self._integrals(spec)
        stations, _ = self._spanload(spec)
        curvature = np.gradient(np.gradient(values[:, 0], y), y)
        predicted = float(spec.geometry["ei_n_m2"]) * curvature
        expected = np.interp(y, stations, moment)
        scale = max(float(np.max(np.abs(expected))), 1e-12)
        return np.abs(predicted - expected) / scale

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A ponta e a margem até a divergência — o que decide se a asa voa ou vira."""
        values = np.asarray(field, dtype=np.float64).reshape(-1, 2)[: len(points)]
        divergence = self._divergence_speed(spec)
        return {"tip_deflection_m": float(values[-1, 0]), "root_twist_deg": float(values[0, 1]),
                "divergence_speed_m_s": divergence, "speed_m_s": self._speed(spec),
                "margin": float(self._speed(spec) / max(divergence, 1e-9))}


# =================================================================================== pp_poroelastic: consolidação
class Poroelastic(FieldFamily):
    """Consolidação de um solo saturado: o excesso de pressão intersticial que se dissipa com o tempo.

    A referência é a de Terzaghi: a carga aplicada é transferida à água no instante zero e migra para o esqueleto à
    medida que o excesso de pressão drena, em uma série de Fourier exata. O que ela não contém: a deformação lateral
    (é 1-D), a permeabilidade que varia com o índice de vazios, o fluido não newtoniano e o carregamento no tempo — a
    carga é um degrau aplicado em t = 0 e o dreno é só o topo.
    """

    name = "pp_poroelastic"
    title = "Consolidação 1-D: excesso de pressão intersticial no perfil com o tempo"
    domain = "geotechnics / consolidação de solo saturado, poroelasticidade de Terzaghi"
    dim = 2
    field_names = ("excess_pressure_kpa",)
    field_units = ("kPa",)
    field_scale = (200.0,)
    characteristic_length_m = 5.0
    n_points = 96
    tolerance = 0.06
    equations = EQUATIONS["pp_poroelastic"]
    geometry_params = {"layer_m": (2.0, 15.0)}
    geometry_features = {"cv_m2_s": (3.0e-8, 3.0e-7), "mv_1_per_mpa": (0.05, 1.0)}
    operating_params = {"load_kpa": (50.0, 600.0), "time_days": (10.0, 300.0)}
    reference = Reference(
        name="Terzaghi 1-D consolidation with single drainage (exact Fourier series)",
        citation=("Terzaghi (1943), Theoretical Soil Mechanics, ch. 13; Craig's Soil Mechanics (8th ed., 2012) §3.3 "
                  "and §4.1; Verruijt, Computational Geomechanics (1995) ch. 5"),
        assumptions=("deformação unidimensional: a coluna de solo é lateralmente confinada",
                     "solo saturado e homogêneo, com cv e mv constantes durante a consolidação",
                     "carga aplicada como degrau em t = 0 — sem construção por etapas nem carregamento cíclico",
                     "drenagem só pelo topo (dreno único); o fundo é impermeável"),
        implements="analytic",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    def validate(self, spec: DesignSpec) -> str:
        if float(spec.geometry["layer_m"]) <= 0.0:
            return "camada sem espessura"
        if float(spec.operating["load_kpa"]) <= 0.0:
            return "carga não positiva"
        factor = self._time_factor(spec)
        if factor < 1.0e-4:
            return f"Tv = {factor:.2e} baixo demais: a série precisa de mais de mil termos e o campo é a carga inteira"
        if factor > 0.5:
            return f"Tv = {factor:.2f} acima de 0,5: a consolidação já terminou e o campo é zero em todo o perfil"
        # a deformação específica mv·Δσ: acima de 10 % não é consolidação, é ruptura do solo
        strain = float(spec.geometry["mv_1_per_mpa"]) / 1e6 * float(spec.operating["load_kpa"]) * 1e3
        if strain > 0.10:
            return f"deformação específica mv·Δσ = {strain:.1%} acima de 10 %: o solo romperia antes de consolidar"
        return ""

    # -- a referência --------------------------------------------------------------------------------------------
    def _terms(self, spec: DesignSpec) -> int:
        """Quantos termos ímpares a série precisa: ``m_max ≈ 4/√Tv``, com o teto que mantém a série honesta."""
        tv = self._time_factor(spec)
        return int(min(999, 2 + 4.0 / math.sqrt(max(tv, 1e-12))))

    def _time_factor(self, spec: DesignSpec) -> float:
        height = float(spec.geometry["layer_m"])
        return float(spec.geometry["cv_m2_s"]) * float(spec.operating["time_days"]) * 86400.0 / height ** 2

    def _depth(self, spec: DesignSpec) -> np.ndarray:
        return np.linspace(0.0, float(spec.geometry["layer_m"]), self.n_points)

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _profile(self.n_points, float(spec.geometry["layer_m"]))

    def field(self, spec: DesignSpec) -> np.ndarray:
        height = float(spec.geometry["layer_m"])
        pressure = float(spec.operating["load_kpa"])
        depth = self._depth(spec)
        factor = self._time_factor(spec)
        values = np.zeros_like(depth)
        for m in range(1, self._terms(spec) + 1, 2):
            values += (4.0 * pressure / (m * math.pi)) * np.sin(m * math.pi * depth / (2.0 * height)) \
                * math.exp(-(m * math.pi) ** 2 * factor / 4.0)
        return values[:, None]

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """A pressão que ainda não drenou, ``∫u dz`` em kPa·m — a água que resta no perfil.

        É a conservação desta família: a integral da previsão tem de ser a da referência na mesma quadratura, e um
        modelo que acerta a forma e erra a quantidade de água restante falha aqui.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        return float(np.trapezoid(values, self._depth(spec)))

    def field_boundaries(self, spec: DesignSpec, points: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """O topo é drenado: a pressão ali é exatamente zero, em qualquer tempo e em qualquer projeto."""
        mask = np.zeros((len(points), 1), dtype=bool)
        mask[0, 0] = True
        return [("topo drenado (u = 0)", mask, 0.0)]

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O grau de consolidação e o recalque acumulado — os dois números de um projeto de fundação."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        pressure = float(spec.operating["load_kpa"])
        height = float(spec.geometry["layer_m"])
        remaining = float(np.trapezoid(values, self._depth(spec))) / height
        degree = 1.0 - remaining / max(pressure, 1e-9)
        compressibility = float(spec.geometry["mv_1_per_mpa"]) / 1e6      # 1/Pa
        return {"degree_of_consolidation": float(degree),
                "remaining_pressure_kpa": float(remaining),
                "settlement_mm": float(compressibility * pressure * 1e3 * height * degree * 1e3)}


# =================================================================================== pp_thermalstress: termoelástico
class ThermalStress(FieldFamily):
    """Tensão térmica numa placa restringida: o que um gradiente de temperatura faz quando a placa não pode dilatar.

    A referência é a de Timoshenko-Goodier: com a deformação no plano impedida, a tensão em cada ponto é proporcional
    à diferença entre a temperatura local e a média na espessura, ``σ = Eα/(1−ν)(T_m − T)``. O que ela não contém: a
    plasticidade e a fluência (a tensão é elástica e pode passar do escoamento), a trinca e o dano, a dependência de E
    e α com a temperatura, e a flexão livre da placa — o caso é o de restrição total no plano.
    """

    name = "pp_thermalstress"
    title = "Tensão térmica de placa restringida: tensão normal na espessura sob gradiente de temperatura"
    domain = "multiphysics / termoelasticidade, tensão térmica em componente restringido"
    dim = 2
    field_names = ("sigma_mpa",)
    field_units = ("MPa",)
    field_scale = (100.0,)
    characteristic_length_m = 0.05
    n_points = 96
    tolerance = 0.05
    equations = EQUATIONS["pp_thermalstress"]
    geometry_params = {"thickness_mm": (5.0, 120.0)}
    geometry_features = {"youngs_gpa": (70.0, 210.0), "alpha_1e6_per_k": (10.0, 24.0), "poisson": (0.25, 0.35),
                         "gradient_curve": (0.0, 0.4)}
    operating_params = {"delta_t_k": (20.0, 300.0)}
    reference = Reference(
        name="Timoshenko-Goodier thermal stress in a fully restrained plate with a through-thickness gradient",
        citation=("Timoshenko & Goodier, Theory of Elasticity (3rd ed., 1970) §13 and §16; Noda, Hetnarski & "
                  "Tanigawa, Thermal Stresses (2nd ed., 2003) ch. 3; Roark's Formulas for Stress and Strain, "
                  "table 15.1"),
        assumptions=("elasticidade linear, com E, α e ν constantes na espessura",
                     "restrição total no plano: a placa não dilata nem flexiona livremente",
                     "gradiente unidimensional na espessura, em regime permanente",
                     "sem plasticidade, fluência, trinca nem tensão residual de fabricação"),
        implements="analytic",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    def validate(self, spec: DesignSpec) -> str:
        if float(spec.geometry["thickness_mm"]) <= 0.0:
            return "placa sem espessura"
        return ""

    # -- a referência --------------------------------------------------------------------------------------------
    def _zeta(self, spec: DesignSpec) -> np.ndarray:
        return np.linspace(0.0, 1.0, self.n_points)

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _profile(self.n_points, float(spec.geometry["thickness_mm"]) * 1e-3)

    def _temperature(self, spec: DesignSpec) -> np.ndarray:
        """``T(ζ) = T_m + ΔT(ζ − ½) + cΔT sin(πζ)``, a distribuição na espessura, adimensional em ΔT."""
        curve = float(spec.geometry["gradient_curve"])
        zeta = self._zeta(spec)
        return (zeta - 0.5) + curve * np.sin(math.pi * zeta)

    def field(self, spec: DesignSpec) -> np.ndarray:
        curve = float(spec.geometry["gradient_curve"])
        delta = float(spec.operating["delta_t_k"])
        modulus = float(spec.geometry["youngs_gpa"]) * 1e9
        alpha = float(spec.geometry["alpha_1e6_per_k"]) * 1e-6
        poisson = float(spec.geometry["poisson"])
        # a média da distribuição na espessura: ∫(ζ−½)dζ = 0 e ∫c·sin(πζ)dζ = 2c/π
        mean = curve * 2.0 / math.pi
        stress = modulus * alpha * delta / (1.0 - poisson) * (mean - self._temperature(spec))
        return (stress / 1e6)[:, None]

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """O momento térmico por unidade de largura, ``∫σ(ζ)(ζ−½)t dζ``, em N.

        A força axial resultante é nula por construção — a placa restringida não tem carga externa —, então o que se
        conserva e se mede é o momento: é ele que a distribuição self-equilibrada carrega, e é ele que um modelo com
        a forma errada erra.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        zeta = self._zeta(spec)
        thickness = float(spec.geometry["thickness_mm"]) * 1e-3
        return float(np.trapezoid(values * 1e6 * (zeta - 0.5) * thickness, zeta))

    def field_boundaries(self, spec: DesignSpec, points: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """A face de referência (ζ = 0) tem tensão dada pela média da distribuição, que é fechada."""
        curve = float(spec.geometry["gradient_curve"])
        delta = float(spec.operating["delta_t_k"])
        modulus = float(spec.geometry["youngs_gpa"]) * 1e9
        alpha = float(spec.geometry["alpha_1e6_per_k"]) * 1e-6
        poisson = float(spec.geometry["poisson"])
        mean = curve * 2.0 / math.pi
        stress = modulus * alpha * delta / (1.0 - poisson) * (mean + 0.5) / 1e6
        mask = np.zeros((len(points), 1), dtype=bool)
        mask[0, 0] = True
        return [("face fria (ζ = 0)", mask, stress)]

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A tensão de superfície e o pico — a tensão que racha o componente é a da superfície, não a média."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        return {"sigma_face_mpa": float(values[0]), "sigma_back_mpa": float(values[-1]),
                "sigma_peak_mpa": float(np.max(np.abs(values)))}


P4_FAMILIES = (ConjugateHeat, Aeroelastic, Poroelastic, ThermalStress)
