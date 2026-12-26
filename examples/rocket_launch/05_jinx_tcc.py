"""Voo do Jinx, veículo lançador do trabalho de graduação de O. A. B. Ferreira (EEL-USP, 2021), até 500 km.

    python examples/rocket_launch/05_jinx_tcc.py [--carga 300] [--telas]

Carga padrão: 200 kg (o trabalho original usa 300 kg). ``--telas`` gera o voo 3D e o painel de missão.
Origem dos dados: [TCC] texto ou tabela, [FIG] leitura aproximada de gráfico, [HIP] hipótese deste estudo.
Resultados e limitações em JINX.md. Saída em _out/jinx_<carga>kg/.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinneapple as pp
from pinneapple_simulation.launch import Site, Target, simulate_ascent
from pinneapple_simulation.launch.ascent import GuidanceConfig, circular_speed
from pinneapple_simulation.launch.vehicle import G0, LaunchVehicle, Stage

parser = argparse.ArgumentParser(description="Voo do foguete Jinx")
parser.add_argument("--carga", type=float, default=200, help="massa do satélite [kg]")
parser.add_argument("--telas", action="store_true", help="gera o voo 3D e o painel de missão")
args = parser.parse_args()

SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out", f"jinx_{args.carga:.0f}kg")
os.makedirs(SAIDA, exist_ok=True)

# ---------------------------------------------------------------- veículo e missão
DIAMETRO = 1.2  # m [TCC]

estagio_1 = Stage(
    name="Jinx S1",
    propellant_kg=17_000,  # [TCC]
    dry_mass_kg=1_700,  # [HIP] 10 % do propelente
    isp_vac_s=265,  # [TCC]
    thrust_vac_n=585_740,  # [TCC]
    diameter_m=DIAMETRO,
)
estagio_2 = Stage(
    name="Jinx S2",
    propellant_kg=9_000,  # [TCC]
    dry_mass_kg=900,  # [HIP] 10 % do propelente
    isp_vac_s=280,  # [TCC]
    thrust_vac_n=539_360,  # [TCC]
    diameter_m=DIAMETRO,
)
alinhamento = Stage(
    name="Jinx alinhamento",
    propellant_kg=900,  # [FIG] 4.3
    dry_mass_kg=150,  # [HIP] fecha 30 t com 300 kg de carga
    isp_vac_s=280,  # [HIP] igual ao segundo estágio
    thrust_vac_n=900 / 10 * 280 * G0,  # queima de 10 s [FIG] 4.3
    diameter_m=DIAMETRO,
)
jinx = LaunchVehicle(
    stages=(estagio_1, estagio_2, alinhamento),
    payload_kg=args.carga,
    fairing_kg=50,  # [HIP]
    name="Jinx (EEL-USP, 2021)",
)
base = Site("Alcântara", -2.373, -44.396)  # [HIP]
alvo = Target(500.0)  # [TCC]


# ---------------------------------------------------------------- trajetória
def voar(fim_inclinacao_km, dt):
    guiagem = GuidanceConfig(pitch_end_altitude_km=fim_inclinacao_km, pitch_exponent=0.6)
    # record_dt=dt: a queima final é curta e o passo de gravação padrão (0,5 s) perderia o corte do motor
    return simulate_ascent(jinx, base, alvo, guidance=guiagem, dt=dt, record_dt=dt, t_max=3000.0)


# Bisseção na altitude de fim da inclinação até o apogeu coincidir com o alvo.
baixo, alto = 80.0, 160.0
for _ in range(14):
    meio = (baixo + alto) / 2
    if voar(meio, dt=0.1).events["apogee_altitude_km"] < alvo.altitude_km:
        baixo = meio
    else:
        alto = meio
fim_inclinacao = (baixo + alto) / 2

voo = voar(fim_inclinacao, dt=0.01)
orbita, resumo, ev = voo.final_orbit(), voo.summary(), voo.events

# ---------------------------------------------------------------- resultados
g_final = [st.thrust_vac_n / ((st.dry_mass_kg + acima) * G0)
           for st, acima in zip(jinx.stages, jinx.stage_masses_above, strict=True)]
v_circular = circular_speed(voo.earth.radius + alvo.altitude_km * 1e3, voo.earth.mu)

print(f"carga {jinx.payload_kg:.0f} kg, decolagem {jinx.liftoff_mass_kg:,.0f} kg, "
      f"fim da inclinação {fim_inclinacao:.1f} km")
print(f"órbita final {orbita['perigee_km']:.0f} x {orbita['apogee_km']:.0f} km em T+{ev['cutoff_s']:.0f} s, "
      f"propelente restante {ev['propellant_left_kg']:.0f} kg")
print(f"pressão dinâmica máxima {resumo['max_q_pa'] / 1e3:.0f} kPa, "
      f"aceleração máxima {resumo['max_acceleration_g']:.0f} g")

print(f"\n{'':38}{'PINNeAPPle':>12}{'TCC':>10}")
for nome, valor, tcc in [
    ("velocidade orbital a 500 km [m/s]", v_circular, 7850),
    ("queima do estágio 1 [s]", estagio_1.burn_time_vac_s, 80),
    ("queima do estágio 2 [s]", estagio_2.burn_time_vac_s, 45),
    ("tempo até a órbita [s]", ev["cutoff_s"], 235),
    ("aceleração no fim do estágio 1 [g]", g_final[0], 3),
    ("aceleração no fim do estágio 2 [g]", g_final[1], 3),
]:
    print(f"{nome:38}{valor:12.1f}{tcc:10.0f}")
print("(3 g é o limite de projeto do trabalho, não um resultado)")

# Figuras 4.2 a 4.4 do trabalho [FIG]
tcc_altitude = [(0, 0), (100, 105), (200, 345), (260, 487), (300, 484), (400, 497)]
tcc_velocidade = [(0, 0), (80, 1750), (100, 1950), (145, 5050), (220, 5400), (230, 7950)]
tcc_massa = [(0, 30000), (80, 20800), (85, 6300), (100, 6300), (145, 1400), (220, 1400), (230, 450)]

fig, eixos = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
for eixo, valor, tcc, titulo in zip(
    eixos,
    (voo.altitude / 1e3, voo.speed_rel, voo.mass),
    (tcc_altitude, tcc_velocidade, tcc_massa),
    ("altitude [km]", "velocidade em relação ao ar [m/s]", "massa [kg]"),
    strict=True,
):
    eixo.plot(voo.t, valor, color="#1f5fa8", label="PINNeAPPle")
    eixo.plot(*zip(*tcc, strict=True), "o--", color="#d1662a", ms=4, lw=1, label="TCC, 300 kg (lido do gráfico)")
    eixo.set_ylabel(titulo)
    eixo.grid(alpha=0.3)
eixos[0].legend()
eixos[-1].set_xlabel("tempo [s]")
fig.suptitle(f"Jinx com {jinx.payload_kg:.0f} kg: PINNeAPPle x TCC")
fig.tight_layout()
fig.savefig(os.path.join(SAIDA, "comparacao.png"), dpi=150)

with open(os.path.join(SAIDA, "resultado.json"), "w", encoding="utf-8") as f:
    json.dump(pp.to_jsonable({"foguete": jinx.summary(), "orbita": orbita, "voo": resumo,
                              "fim_inclinacao_km": fim_inclinacao}), f, indent=1, ensure_ascii=False)
print("\narquivos em", SAIDA)

if args.telas:
    from pinneapple_simulation.launch.visuals import flight_scene, mission_control
    from pinneapple_tools.visualization import studio

    for vista in ("globe", "vehicle"):
        pp.viz.web_viewer(flight_scene(voo, view=vista), os.path.join(SAIDA, vista), single_file=True)
    painel = mission_control(voo, os.path.join(SAIDA, "painel.html"), title="Jinx: controle de missão")

    # Contorno: o painel importa ./theme.js, que não é embutido na página, e abriria vazio.
    with open(os.path.join(os.path.dirname(studio.__file__), "web", "theme.js"), encoding="utf-8") as f:
        tema = f.read().replace("export const", "const").replace("export default THEME;", "")
    with open(painel, encoding="utf-8") as f:
        pagina = f.read()
    with open(painel, "w", encoding="utf-8") as f:
        f.write(pagina.replace('import { THEME } from "./theme.js";', tema))
    print("telas: globe/index.html, vehicle/index.html e painel.html")
