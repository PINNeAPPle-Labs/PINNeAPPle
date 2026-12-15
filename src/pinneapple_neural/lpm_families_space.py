"""A coleção Space & Propulsion: quatro espaços de projeto de um veículo lançador, cada um com a sua referência.

O foguete inteiro não é uma família; os subsistemas são. Cada classe aqui responde a uma pergunta que se faz antes de
abrir um solver de aero-termo-estrutura, e responde com o modelo com que essa pergunta é respondida de fato:

| Família | Vertical | Campo | Referência |
|---|---|---|---|
| ``pp_thermalshield`` | proteção térmica na reentrada | T(K) na espessura do escudo | Sutton-Graves para o fluxo de estagnação + condução 1-D transiente (solução de similaridade exata) |
| ``pp_cryotank`` | isolamento de tanque criogênico | T(K) na espessura do isolamento | condução radial esférica em série com a convecção externa (rede de resistências) |
| ``pp_spacethermal`` | painel radiador de satélite | T(K) ao longo do painel | aleta 1-D com sumidouro radiativo (equação não linear, resolvida por linearização secante) |
| ``pp_slosh`` | sloshing de propelente | η(m) na superfície livre | ondas lineares em tanque cilíndrico: ω² = gk tanh(kh) com k = ε/R (Faltinsen) |

Três das quatro declaram as quatro perguntas do VeriPhysics: a energia absorvida (:meth:`ThermalShield.field_integral`),
o valor exato no contorno (:meth:`ThermalShield.field_boundaries`) e a equação que o campo obedece
(:meth:`ThermalShield.field_residual`). O que cada referência **não** contém está escrito no seu
:class:`~.lpm_pipeline.Reference`, e o cartão de cada rodada repete isso.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import j1

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["P3_FAMILIES", "CryoTank", "Slosh", "SpacecraftThermal", "ThermalShield"]

SIGMA_SB = 5.670374419e-8          # W/m2/K4
G = 9.80665                        # m/s2
SUTTON_GRAVES = 1.83e-4            # o coeficiente para o ar, em unidades SI (Sutton & Graves 1971)


def _profile(n: int, length: float, *, origin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` pontos ao longo de um perfil 1-D de ``length`` metros, com normais fora do corpo.

    É a geometria que as famílias de subsistema usam: o corpo é uma linha (a espessura do escudo, o raio do
    isolamento, o comprimento do painel), e o que muda entre dois projetos é o quanto essa linha é longa.
    """
    s = np.linspace(origin, origin + length, n)
    points = np.stack([s, np.zeros_like(s)], axis=1)
    normals = np.tile(np.array([0.0, 1.0]), (n, 1))
    return points, normals


def _ierfc(z: np.ndarray) -> np.ndarray:
    """``ierfc(z) = ∫_z^∞ erfc(u) du = exp(-z²)/√π - z·erfc(z)``, a função da solução de fluxo constante."""
    from math import erfc as _erfc_scalar

    erfc = np.vectorize(_erfc_scalar)(z)
    return np.exp(-z * z) / math.sqrt(math.pi) - z * erfc


# ================================================================================== pp_thermalshield: reentrada
class ThermalShield(FieldFamily):
    """Escudo térmico de uma cápsula: a temperatura através da espessura no instante em que o fluxo é máximo.

    A referência é a de um engenheiro de TPS: o fluxo de calor no ponto de estagnação vem de Sutton-Graves
    (``q'' = C√(ρ/R_n)V³``) e entra num sólido semi-infinito, cuja resposta a um fluxo constante é exata,
    ``T = T₀ + (2q''/k)√(αt)·ierfc(x/(2√(αt)))``. O que ela não contém: a recessão da superfície (ablação), a
    dependência do fluxo com o tempo (a entrada aqui é um degrau no valor de pico), a radiação da superfície quente e a
    curvatura do corpo — o perfil é plano, e a distância é medida da face aquecida para dentro.

    A validade do semi-infinito é medida, não presumida: :meth:`validate` recusa um projeto em que a frente térmica
    já chegou ao fundo do escudo, porque ali a resposta verdadeira (com condição de fundo adiabático) deixa de ser a
    que esta família escreve.
    """

    name = "pp_thermalshield"
    title = "Escudo térmico: temperatura na espessura sob o fluxo de estagnação de reentrada"
    domain = "space / proteção térmica, aero-aquecimento de reentrada"
    dim = 2
    field_names = ("temperature_k",)
    field_units = ("K",)
    field_scale = (1000.0,)
    characteristic_length_m = 0.05
    n_points = 96
    tolerance = 0.05
    equations = EQUATIONS["pp_thermalshield"]
    #: só a espessura muda a geometria; o resto é física do material e da trajetória, que condiciona o modelo
    geometry_params = {"thickness_mm": (20.0, 80.0)}
    geometry_features = {"conductivity_w_mk": (0.2, 2.0), "density_kg_m3": (300.0, 1600.0),
                         "specific_heat_j_kgk": (900.0, 1600.0), "nose_radius_m": (0.2, 1.5)}
    operating_params = {"speed_km_s": (1.0, 6.0), "freestream_density_kg_m3": (2.0e-5, 3.0e-4),
                        "initial_temp_k": (280.0, 320.0), "time_s": (5.0, 120.0)}
    reference = Reference(
        name="Sutton-Graves stagnation heating into a semi-infinite solid (exact similarity solution)",
        citation=("Sutton & Graves (1971), A general stagnation-point convective-heating equation for arbitrary gas "
                  "mixtures, NASA TR R-376; Carslaw & Jaeger, Conduction of Heat in Solids (2nd ed., 1959) §2.5 "
                  "(constant-flux surface) e §13.1 (ierfc)"),
        assumptions=("o fluxo de calor é o de pico no ponto de estagnação, aplicado como degrau e mantido",
                     "sólido semi-infinito: a frente térmica não sente o fundo do escudo (medido em validate)",
                     "propriedades constantes com a temperatura; nenhuma mudança de fase nem ablação",
                     "radiação da superfície quente e o fator de correção de entalpia não entram; a curvatura do corpo "
                     "entra só pelo raio do nariz dentro de Sutton-Graves"),
        implements="analytic",
    )

    # -- desenho -------------------------------------------------------------------------------------------------
    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    # -- referência ----------------------------------------------------------------------------------------------
    def _heat_flux(self, spec: DesignSpec) -> float:
        """``q'' = C√(ρ/R_n)·V³`` no ponto de estagnação, em W/m²."""
        velocity = float(spec.operating["speed_km_s"]) * 1000.0
        density = float(spec.operating["freestream_density_kg_m3"])
        radius = float(spec.geometry["nose_radius_m"])
        return SUTTON_GRAVES * math.sqrt(density / radius) * velocity ** 3

    def _diffusivity(self, spec: DesignSpec) -> float:
        return (float(spec.geometry["conductivity_w_mk"])
                / (float(spec.geometry["density_kg_m3"]) * float(spec.geometry["specific_heat_j_kgk"])))

    def _depth(self, spec: DesignSpec) -> np.ndarray:
        """A coordenada adimensional ``z = x/(2√(αt))`` nos mesmos pontos que :meth:`points_and_normals` escreve."""
        points, _ = self.points_and_normals(spec)
        alpha, time = self._diffusivity(spec), float(spec.operating["time_s"])
        return points[:, 0] / (2.0 * math.sqrt(alpha * time))

    def _validate(self, geometry: dict[str, float], operating: dict[str, float]) -> str:
        spec = DesignSpec(geometry, operating)
        alpha, time = self._diffusivity(spec), float(operating["time_s"])
        reach = math.sqrt(alpha * time)
        thickness = float(geometry["thickness_mm"]) * 1e-3
        if thickness <= 0.0:
            return "espessura não positiva"
        if thickness / (2.0 * reach) < 2.0:
            return (f"a frente térmica √(αt) = {reach * 1e3:.1f} mm chega ao fundo de um escudo de "
                    f"{thickness * 1e3:.1f} mm: o semi-infinito não vale")
        rise = 2.0 * self._heat_flux(spec) * math.sqrt(time / math.pi) / math.sqrt(
            float(geometry["conductivity_w_mk"]) * float(geometry["density_kg_m3"])
            * float(geometry["specific_heat_j_kgk"]))
        if rise > 2500.0:
            return (f"a superfície subiria {rise:.0f} K: acima de 2500 K ela rerradia e ablaciona, e a condução "
                    f"pura não é o modelo do corpo")
        return ""

    def validate(self, spec: DesignSpec) -> str:
        """Recusa o projeto em que a referência deixa de ser o corpo, com a razão escrita.

        Dois limites, ambos físicos: a frente térmica não pode chegar ao fundo (senão a solução verdadeira tem
        condição de fundo e esta não), e a superfície não pode passar de 2500 K (senão ela rerradia e ablaciona, e o
        que entra no sólido não é mais o fluxo de estagnação). O pipeline re-sorteia o ponto em vez de corrigi-lo.
        """
        return self._validate(dict(spec.geometry), dict(spec.operating))

    # -- geometria e campo ---------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _profile(self.n_points, float(spec.geometry["thickness_mm"]) * 1e-3)

    def field(self, spec: DesignSpec) -> np.ndarray:
        geometry = spec.geometry
        flux = self._heat_flux(spec)
        alpha, time = self._diffusivity(spec), float(spec.operating["time_s"])
        amplitude = 2.0 * flux / float(geometry["conductivity_w_mk"]) * math.sqrt(alpha * time)
        return (float(spec.operating["initial_temp_k"]) + amplitude * _ierfc(self._depth(spec)))[:, None]

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """A energia absorvida por metro quadrado, ``ρc∫(T−T₀)dx``, em J/m².

        É a conservação desta família e ela é exata na solução: a integral de ierfc dá ``q''·t``, todo o calor que
        entrou. Um modelo que acerta a forma do perfil e erra o conteúdo de energia falha aqui mesmo com L2 baixo.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        x = np.linspace(0.0, float(spec.geometry["thickness_mm"]) * 1e-3, len(values))
        rho_cp = float(spec.geometry["density_kg_m3"]) * float(spec.geometry["specific_heat_j_kgk"])
        return float(rho_cp * np.trapezoid(values - float(spec.operating["initial_temp_k"]), x))

    def field_boundaries(self, spec: DesignSpec, points: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """A temperatura da face aquecida, que a solução de fluxo constante dá fechada: ``T₀ + 2q''√(αt/π)/k``."""
        flux = self._heat_flux(spec)
        alpha, time = self._diffusivity(spec), float(spec.operating["time_s"])
        surface = float(spec.operating["initial_temp_k"]) + 2.0 * flux * math.sqrt(alpha * time / math.pi) \
            / float(spec.geometry["conductivity_w_mk"])
        mask = np.zeros((len(points), 1), dtype=bool)
        mask[0, 0] = True
        return [("face aquecida", mask, surface)]

    def field_residual(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> np.ndarray | None:
        """A equação de similaridade ``d²U/dη² + 2η dU/dη − 2U = 0`` com ``U = T − T₀`` e ``η = x/(2√(αt))``.

        Não é a equação do calor no tempo: é a forma que ela assume quando o campo é ``√t·F(η)``, que é a solução de
        fluxo constante. O resíduo é medido em unidades do próprio termo dominante, então um campo na forma errada
        aparece mesmo que os números estejam na faixa certa.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        eta = self._depth(spec)
        temperature = values - float(spec.operating["initial_temp_k"])
        first = np.gradient(temperature, eta)
        second = np.gradient(first, eta)
        residual = second + 2.0 * eta * first - 2.0 * temperature
        scale = max(float(np.max(np.abs(second))), float(np.max(np.abs(2.0 * eta * first))),
                    float(np.max(np.abs(2.0 * temperature))), 1e-12)
        return np.abs(residual) / scale

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O que se lê de um escudo: o fluxo de pico, a carga térmica e até onde o calor chegou."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        alpha = self._diffusivity(spec)
        time = float(spec.operating["time_s"])
        flux = self._heat_flux(spec)
        return {"q_stag_mw_m2": flux / 1e6,
                "heat_load_mj_m2": flux * time / 1e6,
                "penetration_mm": math.sqrt(alpha * time) * 1e3,
                "surface_rise_k": float(values[0] - float(spec.operating["initial_temp_k"]))}


# ======================================================================================= pp_cryotank: criogenia
class CryoTank(FieldFamily):
    """Isolamento de um tanque criogênico: a temperatura através do isolamento e o calor que chega ao propelente.

    A referência é a rede de resistências de um casco esférico: condução radial no isolamento em série com a convecção
    externa, ambas fechadas. O que ela não contém: a radiação entre as camadas (aqui o isolamento é um sólido efetivo,
    não MLI), o degrau de temperatura na parede metálica interna, a estratificação do líquido e o boil-off acoplado —
    a vazão de evaporação é calculada do calor, e não realimenta o campo.
    """

    name = "pp_cryotank"
    title = "Tanque criogênico: temperatura no isolamento e calor que chega ao propelente"
    domain = "space / termodinâmica, isolamento de tanque criogênico"
    dim = 2
    field_names = ("temperature_k",)
    field_units = ("K",)
    field_scale = (200.0,)
    characteristic_length_m = 0.2
    n_points = 96
    tolerance = 0.05
    equations = EQUATIONS["pp_cryotank"]
    geometry_params = {"insulation_mm": (20.0, 150.0)}
    geometry_features = {"tank_radius_m": (0.8, 3.0), "conductivity_w_mk": (2.0e-4, 0.03)}
    operating_params = {"ambient_k": (250.0, 320.0), "cryo_k": (20.0, 110.0), "convection_w_m2k": (3.0, 25.0)}
    reference = Reference(
        name="stehende radial conduction through a spherical shell in series with external convection",
        citation=("Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3 (radial systems, resistances); "
                  "Barron, Cryogenic Systems (2nd ed., 1985) ch. 4 for the boil-off calculation"),
        assumptions=("regime permanente: o tanque já está em equilíbrio com a carga térmica",
                     "casco esférico: uma direção radial, sem os pés, as linhas e a torre de fixação",
                     "isolamento como sólido efetivo com k constante: radiação entre camadas e MLI não entram",
                     "a resistência de película interna é desprezada (o líquido em ebulição mantém a parede na "
                     "temperatura de saturação) e o calor latente é o do LH2, 446 kJ/kg"),
        implements="analytic",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    # -- referência ----------------------------------------------------------------------------------------------
    def _radii(self, spec: DesignSpec) -> tuple[float, float]:
        inner = float(spec.geometry["tank_radius_m"])
        return inner, inner + float(spec.geometry["insulation_mm"]) * 1e-3

    def _heat(self, spec: DesignSpec) -> float:
        """O calor que atravessa o casco, em W: a queda total dividida pela soma das duas resistências."""
        inner, outer = self._radii(spec)
        conductivity = float(spec.geometry["conductivity_w_mk"])
        film = float(spec.operating["convection_w_m2k"])
        conduction = (outer - inner) / (4.0 * math.pi * conductivity * inner * outer)
        convection = 1.0 / (film * 4.0 * math.pi * outer * outer)
        return (float(spec.operating["ambient_k"]) - float(spec.operating["cryo_k"])) / (conduction + convection)

    def validate(self, spec: DesignSpec) -> str:
        inner, outer = self._radii(spec)
        if inner <= 0.0 or outer <= inner:
            return "o isolamento não tem espessura positiva"
        if float(spec.operating["ambient_k"]) <= float(spec.operating["cryo_k"]):
            return "o ambiente não está mais quente que o propelente: não há calor a bloquear"
        return ""

    # -- geometria e campo ---------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        inner, outer = self._radii(spec)
        return _profile(self.n_points, outer - inner, origin=inner)

    def field(self, spec: DesignSpec) -> np.ndarray:
        inner, _ = self._radii(spec)
        heat = self._heat(spec)
        conductivity = float(spec.geometry["conductivity_w_mk"])
        radius = self.points_and_normals(spec)[0][:, 0]
        temperature = float(spec.operating["cryo_k"]) + heat / (4.0 * math.pi * conductivity) * (1.0 / inner - 1.0 / radius)
        return temperature[:, None]

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """O calor que atravessa o isolamento, calculado do **gradiente do próprio campo**, em W.

        Em regime permanente e sem geração, ``Q = −k·4πr²·dT/dr`` é o mesmo em toda seção: é isso que o portão cobra
        da previsão. Um campo com a forma certa e a inclinação errada passa no L2 e falha aqui.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        radius = np.linspace(*self._radii(spec), len(values))
        gradient = np.gradient(values, radius)
        conductivity = float(spec.geometry["conductivity_w_mk"])
        flow = conductivity * 4.0 * math.pi * radius ** 2 * gradient
        return float(np.mean(flow[len(flow) // 4: 3 * len(flow) // 4]))

    def field_boundaries(self, spec: DesignSpec, points: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """A parede interna está na temperatura do líquido saturado — o valor que o próprio modelo impõe."""
        mask = np.zeros((len(points), 1), dtype=bool)
        mask[0, 0] = True
        return [("parede interna (temperatura de saturação)", mask, float(spec.operating["cryo_k"]))]

    def field_residual(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> np.ndarray | None:
        """Laplace radial esférico: ``d²T/dr² + (2/r) dT/dr = 0``, normalizado pelo termo dominante."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        radius = np.linspace(*self._radii(spec), len(values))
        first = np.gradient(values, radius)
        second = np.gradient(first, radius)
        residual = second + 2.0 * first / radius
        scale = max(float(np.max(np.abs(second))), float(np.max(np.abs(2.0 * first / radius))), 1e-12)
        return np.abs(residual) / scale

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O calor que entra, a taxa de evaporação e o fluxo na parede fria — os três números de um tanque."""
        inner, _ = self._radii(spec)
        heat = self._heat(spec)
        latent = 446.0e3
        return {"heat_leak_w": heat,
                "boiloff_kg_per_day": heat / latent * 86400.0,
                "cold_wall_flux_w_m2": heat / (4.0 * math.pi * inner * inner)}


# ==================================================================================== pp_spacethermal: radiador
class SpacecraftThermal(FieldFamily):
    """Painel radiador de espaçonave: a temperatura ao longo do painel, do equipamento à ponta.

    A referência é a aleta 1-D com sumidouro radiativo: o calor do equipamento e o solar absorvido entram pela raiz, a
    condução o leva ao longo do painel, e as duas faces irradiam para o sumidouro. A equação é não linear (T⁴) e é
    resolvida aqui por linearização secante — ``2εσ(T⁴−T_s⁴) = h_r(T)(T−T_s)`` com ``h_r = 2εσ(T+T_s)(T²+T_s²)``, que
    é exata para cada iteração. O que ela não contém: a vista para o espaço com o resto da espaçonave (fatores de
    forma), a variação do fluxo solar com o ângulo de incidência, e o transitório orbital — o painel está no pior caso
    estacionário, com o sol de frente e o equipamento no pico.
    """

    name = "pp_spacethermal"
    title = "Painel radiador: temperatura ao longo do painel sob dissipação e fluxo solar"
    domain = "space / gestão térmica de satélite, aleta radiativa"
    dim = 2
    field_names = ("temperature_k",)
    field_units = ("K",)
    field_scale = (300.0,)
    characteristic_length_m = 1.0
    n_points = 120
    tolerance = 0.06
    equations = EQUATIONS["pp_spacethermal"]
    geometry_params = {"panel_length_m": (0.3, 2.0)}
    geometry_features = {"panel_width_m": (0.3, 1.5), "thickness_mm": (2.0, 8.0),
                         "conductivity_w_mk": (100.0, 400.0), "emissivity": (0.7, 0.95)}
    operating_params = {"dissipation_w": (100.0, 2000.0), "solar_flux_w_m2": (0.0, 1414.0),
                        "absorptivity": (0.1, 0.5), "sink_k": (150.0, 250.0)}
    reference = Reference(
        name="1-D radiating fin with a root heat input, solved by secant linearisation of the T⁴ term",
        citation=("Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3 (fin equation with radiation); "
                  "Gilmore, Spacecraft Thermal Control Handbook (2002) ch. 6 and 11 (radiators, absorptivity and "
                  "emissivity); Howell, Siegel & Mengüç, Thermal Radiation Heat Transfer (6th ed.) for the "
                  "linearisation"),
        assumptions=("estado estacionário no pior caso: sol de frente e equipamento no pico de dissipação",
                     "uma direção ao longo do painel; a largura é uniforme e as bordas não irradiam de lado",
                     "as duas faces irradiam para um sumidouro a temperatura efetiva constante",
                     "emissividade e absortividade constantes, sem degradação em órbita nem dependência de ângulo"),
        implements="solver",
    )

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        geometry = {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_params.items()}
        geometry |= {name: float(rng.uniform(*bounds)) for name, bounds in self.geometry_features.items()}
        return geometry

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {name: float(spec.geometry[name]) for name in self.geometry_features}

    # -- referência ----------------------------------------------------------------------------------------------
    def _solve(self, spec: DesignSpec) -> np.ndarray:
        """A temperatura nos nós, por linearização secante da radiação e sistema tridiagonal a cada iteração."""
        geometry, operating = spec.geometry, spec.operating
        length = float(geometry["panel_length_m"])
        width = float(geometry["panel_width_m"])
        thickness = float(geometry["thickness_mm"]) * 1e-3
        conductivity = float(geometry["conductivity_w_mk"])
        emissivity = float(geometry["emissivity"])
        sink = float(operating["sink_k"])

        nodes = self.n_points
        spacing = length / (nodes - 1)
        # calor que entra pela raiz: o equipamento mais o solar absorvido em toda a área do painel
        inflow = float(operating["dissipation_w"]) + float(operating["absorptivity"]) * float(operating["solar_flux_w_m2"]) * width * length
        conductor = conductivity * thickness * width / spacing ** 2

        guess = (inflow / (2.0 * emissivity * SIGMA_SB * width * length) + sink ** 4) ** 0.25
        temperature = np.full(nodes, float(guess))
        for _ in range(80):
            coefficient = 2.0 * emissivity * SIGMA_SB * width * (temperature + sink) * (temperature ** 2 + sink ** 2)
            lower = np.zeros(nodes)
            diagonal = np.zeros(nodes)
            upper = np.zeros(nodes)
            right = np.zeros(nodes)
            # raiz: o gradiente é fixado pelo fluxo que entra (nó fantasma)
            diagonal[0], upper[0] = 1.0, -1.0
            right[0] = inflow * spacing / (conductivity * thickness * width)
            # ponta adiabática
            diagonal[-1], lower[-1] = 1.0, -1.0
            for i in range(1, nodes - 1):
                lower[i] = conductor
                # a radiação entra por comprimento, não por nó: o coeficiente secante já é W/(m·K) e o nó
                # representa um metro de painel dividido igualmente — a espessura de malha não entra aqui
                diagonal[i] = -2.0 * conductor - coefficient[i]
                upper[i] = conductor
                right[i] = -coefficient[i] * sink
            updated = _tridiagonal(lower, diagonal, upper, right)
            change = float(np.max(np.abs(updated - temperature)))
            temperature = 0.5 * temperature + 0.5 * updated
            if change < 1e-9 * max(1.0, float(np.max(temperature))):
                break
        return temperature

    def validate(self, spec: DesignSpec) -> str:
        if float(spec.operating["sink_k"]) <= 0.0:
            return "temperatura de sumidouro não positiva"
        if float(spec.geometry["panel_length_m"]) <= 0.0:
            return "painel de comprimento nulo"
        return ""

    # -- geometria e campo ---------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _profile(self.n_points, float(spec.geometry["panel_length_m"]))

    def field(self, spec: DesignSpec) -> np.ndarray:
        return self._solve(spec)[:, None]

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """A potência irradiada pelo painel, em W, calculada do campo: tem de fechar com o que entra.

        É o balanço de energia do satélite inteiro em uma conta: o que o equipamento dissipa e o sol deposita sai
        pelos radiadores. Um modelo que erra a ponta quente erra este número, e é este número que decide se o
        equipamento passa do limite.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        width = float(spec.geometry["panel_width_m"])
        length = float(spec.geometry["panel_length_m"])
        emissivity = float(spec.geometry["emissivity"])
        sink = float(spec.operating["sink_k"])
        x = np.linspace(0.0, length, len(values))
        return float(np.trapezoid(2.0 * emissivity * SIGMA_SB * (values ** 4 - sink ** 4) * width, x))

    def field_residual(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> np.ndarray | None:
        """A equação da aleta: ``k t w T'' = 2εσ(T⁴ − T_s⁴)w``, normalizada pelo termo dominante."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        geometry = spec.geometry
        length = float(geometry["panel_length_m"])
        x = np.linspace(0.0, length, len(values))
        first = np.gradient(values, x)
        second = np.gradient(first, x)
        conduction = float(geometry["conductivity_w_mk"]) * float(geometry["thickness_mm"]) * 1e-3 * second
        radiation = (2.0 * float(geometry["emissivity"]) * SIGMA_SB
                     * (values ** 4 - float(spec.operating["sink_k"]) ** 4))
        residual = conduction - radiation
        scale = max(float(np.max(np.abs(conduction))), float(np.max(np.abs(radiation))), 1e-12)
        return np.abs(residual) / scale

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A temperatura da raiz — a do equipamento — e a da ponta, que é o que limita o projeto."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        return {"root_temp_k": float(values[0]), "tip_temp_k": float(values[-1]),
                "panel_gradient_k": float(values[0] - values[-1])}


def _tridiagonal(lower: np.ndarray, diagonal: np.ndarray, upper: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Thomas: resolve um sistema tridiagonal sem montar a matriz, que é o que o painel faz a cada iteração."""
    n = len(diagonal)
    c = upper.astype(np.float64).copy()
    d = right.astype(np.float64).copy()
    b = diagonal.astype(np.float64).copy()
    for i in range(1, n):
        factor = lower[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]
    x = np.zeros(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


# ========================================================================================= pp_slosh: propelente
class Slosh(FieldFamily):
    """Sloshing de propelente: a elevação da superfície livre no primeiro modo antissimétrico de um tanque cilíndrico.

    A referência é a teoria linear de ondas em um tanque circular: a frequência natural é ``ω² = g k tanh(kh)`` com
    ``k = ε/R``, o primeiro zero da derivada da Bessel ``J₁'``, e a forma do modo é ``η = A J₁(kr) cos θ``. O que ela
    não contém: a não linearidade de amplitudes grandes (a quebra da onda e o chicoteamento da parede), a
    amortecimento do baffle, o acoplamento com a estrutura do tanque e o segundo modo — a superfície é a do modo
    fundamental, no instante de amplitude máxima.
    """

    name = "pp_slosh"
    title = "Sloshing de propelente: elevação da superfície livre no primeiro modo de um tanque cilíndrico"
    domain = "space / dinâmica de fluidos, sloshing de propelente"
    dim = 2
    field_names = ("elevation_m",)
    field_units = ("m",)
    field_scale = (0.02,)
    characteristic_length_m = 1.0
    n_points = 2 * 72
    tolerance = 0.06
    equations = EQUATIONS["pp_slosh"]
    geometry_params = {"tank_radius_m": (0.5, 3.0), "fill_fraction": (0.2, 0.85)}
    operating_params = {"amplitude_m": (0.005, 0.05)}
    reference = Reference(
        name="linear sloshing modes of a cylindrical tank: ω² = gk tanh(kh) with k = ε/R, ε = 1.8412",
        citation=("Faltinsen & Timokha, Sloshing (2009) ch. 4 and 6; Abramowitz & Stegun, Handbook of Mathematical "
                  "Functions (1964) table 9.5 for the first zero of J₁'"),
        assumptions=("teoria linear: amplitudes pequenas comparadas ao raio e ao comprimento de onda",
                     "tanque rígido, cilíndrico, com fundo plano e sem baffles",
                     "fluido invíscido e irrotacional; a tensão superficial é desprezada",
                     "primeiro modo antissimétrico apenas: o modo de eixo vertical e os modos altos não entram"),
        implements="analytic",
    )

    #: primeiro zero de J₁'(x): o número que fixa o comprimento de onda do modo fundamental
    EPSILON = 1.8411837813406593

    def validate(self, spec: DesignSpec) -> str:
        radius = float(spec.geometry["tank_radius_m"])
        fill = float(spec.geometry["fill_fraction"])
        depth = fill * 2.0 * radius
        wavenumber = self.EPSILON / radius
        amplitude = float(self.operating_params["amplitude_m"][1])
        if not (0.0 < fill <= 1.0):
            return "fração de enchimento fora de (0, 1]"
        if wavenumber * depth < 0.05:
            return "tanque raso demais para a teoria linear: k·h abaixo de 0,05"
        if amplitude * wavenumber > 0.25:
            return "amplitude de onda fora do regime linear: A·k acima de 0,25"
        return ""

    # -- referência ----------------------------------------------------------------------------------------------
    def _wavenumber(self, spec: DesignSpec) -> float:
        return self.EPSILON / float(spec.geometry["tank_radius_m"])

    def _omega(self, spec: DesignSpec) -> float:
        """A frequência natural do primeiro modo, em rad/s."""
        radius = float(spec.geometry["tank_radius_m"])
        depth = float(spec.geometry["fill_fraction"]) * 2.0 * radius
        wavenumber = self._wavenumber(spec)
        return math.sqrt(G * wavenumber * math.tanh(wavenumber * depth))

    # -- geometria e campo ---------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """Dois raios no plano do modo — θ = 0 e θ = π —, que é onde cos θ = ±1 e a elevação é máxima e oposta."""
        radius = float(spec.geometry["tank_radius_m"])
        r = np.linspace(0.0, radius, self.n_points // 2)
        bank = np.concatenate([np.stack([r, np.zeros_like(r)], axis=1),
                               np.stack([-r, np.zeros_like(r)], axis=1)])
        normals = np.concatenate([np.tile([0.0, 1.0], (len(r), 1)), np.tile([0.0, -1.0], (len(r), 1))])
        return bank, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        radius = float(spec.geometry["tank_radius_m"])
        r = np.linspace(0.0, radius, self.n_points // 2)
        wavenumber = self._wavenumber(spec)
        amplitude = float(spec.operating["amplitude_m"])
        profile = amplitude * j1(wavenumber * r)
        return np.concatenate([profile, -profile])[:, None]

    # -- as quatro perguntas do VeriPhysics -----------------------------------------------------------------------
    def field_residual(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> np.ndarray | None:
        """A equação de Bessel do modo, ``r²η'' + rη' + (k²r² − 1)η = 0``, em cada um dos dois raios.

        É a relação que separa "a forma é uma cossenoide" de "a forma é o modo de um tanque com esta frequência": a
        curvatura tem de estar amarrada ao raio pelo número de onda do projeto.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        half = len(values) // 2
        radius = np.linspace(0.0, float(spec.geometry["tank_radius_m"]), half)
        wavenumber = self._wavenumber(spec)
        residuals = []
        for side in (values[:half], values[half:]):
            first = np.gradient(side, radius)
            second = np.gradient(first, radius)
            residuals.append(radius ** 2 * second + radius * first + (wavenumber ** 2 * radius ** 2 - 1.0) * side)
        stacked = np.abs(np.concatenate(residuals))
        scale = max(float(np.max(np.abs(wavenumber ** 2 * radius ** 2 * values[:half]))), 1e-12)
        return stacked / scale

    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A frequência natural e a altura de onda na parede — os dois números que decidem se o controle atua."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        half = len(values) // 2
        return {"omega_hz": self._omega(spec) / (2.0 * math.pi),
                "wall_elevation_m": float(abs(values[half - 1])),
                "steepness": float(abs(values[half - 1]) / (2.0 * float(spec.geometry["tank_radius_m"])))}


P3_FAMILIES = (ThermalShield, CryoTank, SpacecraftThermal, Slosh)
