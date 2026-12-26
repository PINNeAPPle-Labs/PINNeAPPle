"""Jinx no PINNeAPPle: refaz o voo do foguete do TCC de Octávio A. B. Ferreira (EEL-USP, Lorena, 2021).

Como rodar (na raiz do PINNeAPPle, com o .venv ativo):

    python examples/rocket_launch/05_jinx_tcc.py                # satélite de 200 kg (o pedido da task)
    python examples/rocket_launch/05_jinx_tcc.py --carga 300    # 300 kg, como no TCC
    python examples/rocket_launch/05_jinx_tcc.py --telas        # também gera o voo 3D e o painel de missão

Mapa do arquivo, para saber onde mexer:
    PARTE 1  dados do foguete      <- mude aqui se quiser testar outro foguete
    PARTE 2  ajuste da trajetória  <- acha a curva de subida que leva a 500 km
    PARTE 3  comparação com o TCC
    PARTE 4  arquivos de saída

Cada número tem uma etiqueta:
    [TCC]      está escrito no trabalho (página impressa entre parênteses)
    [FIGURA]   foi lido a olho num gráfico do trabalho, então é aproximado
    [SUPOSTO]  o trabalho não informa; é uma hipótese nossa
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")  # salva a figura em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import numpy as np

import pinneapple as pp
from pinneapple_simulation.launch import Site, Target, simulate_ascent
from pinneapple_simulation.launch.ascent import GuidanceConfig
from pinneapple_simulation.launch.vehicle import G0, LaunchVehicle, Stage

# Opções que você digita depois do nome do arquivo no terminal.
opcoes = argparse.ArgumentParser(description="Voo do foguete Jinx no PINNeAPPle")
opcoes.add_argument("--carga", type=float, default=200, help="massa do satélite em kg (task: 200; TCC: 300)")
opcoes.add_argument("--telas", action="store_true", help="gera também o voo 3D e o painel de missão")
opcoes = opcoes.parse_args()

# Cada carga tem a sua pasta, então um voo não apaga o outro.
SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out", f"jinx_{opcoes.carga:.0f}kg")
os.makedirs(SAIDA, exist_ok=True)

# =====================================================================================================
# PARTE 1: dados do foguete
# =====================================================================================================
DIAMETRO = 1.2  # m   [TCC] (p. 49)

estagio_1 = Stage(
    name="Jinx S1",
    propellant_kg=17_000,   # [TCC] 17 toneladas (p. 48)
    dry_mass_kg=1_700,      # [SUPOSTO] estrutura = 10 % do propelente
    isp_vac_s=265,          # [TCC] Tabela 4.4 (p. 48); usado igual no solo e no vácuo, como no TCC
    thrust_vac_n=585_740,   # [TCC] Tabela 4.4: 585,74 kN
    diameter_m=DIAMETRO,
    length_m=9.5,           # [SUPOSTO] só afeta o desenho; o TCC dá apenas o total, 19,5 m
)
estagio_2 = Stage(
    name="Jinx S2",
    propellant_kg=9_000,    # [TCC] 9 toneladas (p. 48)
    dry_mass_kg=900,        # [SUPOSTO] estrutura = 10 % do propelente
    isp_vac_s=280,          # [TCC] Tabela 4.4
    thrust_vac_n=539_360,   # [TCC] Tabela 4.4: 539,36 kN
    diameter_m=DIAMETRO,
    length_m=5.5,           # [SUPOSTO] só afeta o desenho
)
# O TCC fala de "um pequeno motor" de alinhamento de órbita (p. 48), sem dar os dados. Na Figura 4.3 a massa cai
# cerca de 900 kg entre 220 e 230 s, então ele funciona como um terceiro estágio.
PROP_ALINHAMENTO = 900      # kg  [FIGURA] 4.3
QUEIMA_ALINHAMENTO = 10     # s   [FIGURA] 4.3
ISP_ALINHAMENTO = 280       # s   [SUPOSTO] mesmo propelente do segundo estágio
alinhamento = Stage(
    name="Jinx alinhamento",
    propellant_kg=PROP_ALINHAMENTO,
    dry_mass_kg=150,        # [SUPOSTO] fecha a massa total em 30 toneladas com 300 kg de carga
    isp_vac_s=ISP_ALINHAMENTO,
    thrust_vac_n=PROP_ALINHAMENTO / QUEIMA_ALINHAMENTO * ISP_ALINHAMENTO * G0,  # empuxo = vazão x Isp x g0
    diameter_m=DIAMETRO,
    length_m=1.5,           # [SUPOSTO] só afeta o desenho
)
jinx = LaunchVehicle(
    stages=(estagio_1, estagio_2, alinhamento),
    payload_kg=opcoes.carga,  # 200 kg na task; 300 kg no [TCC] (p. 35)
    fairing_kg=50,          # [SUPOSTO] massa da coifa
    name="Jinx (TCC EEL-USP 2021)",
)
# Se alguém mudar uma massa sem querer, o script para aqui em vez de voar com o foguete errado.
massa_tcc = jinx.liftoff_mass_kg - jinx.payload_kg + 300  # a massa que o foguete teria com a carga do TCC
assert abs(massa_tcc - 30_000) < 1, f"massa com 300 kg de carga = {massa_tcc} kg; o TCC diz 30 t (p. 42)"

base = Site("Alcântara", -2.373, -44.396)  # [SUPOSTO] o TCC não diz de onde lança
alvo = Target(500.0)                       # [TCC] órbita circular de 500 km (p. 35)


# =====================================================================================================
# PARTE 2: ajuste da trajetória
# =====================================================================================================
# O TCC não informa como o foguete se inclina durante a subida. O simulador precisa disso: ele começa na vertical e
# vai deitando até ficar na horizontal na altitude "fim_inclinacao". Se ela for alta, o foguete sobe demais; se for
# baixa, sobe de menos. Então procuramos o valor que deixa o ponto mais alto da subida (apogeu) em 500 km.
EXPOENTE = 0.6  # formato da curva: [SUPOSTO] o mesmo do exemplo original


def voar(fim_inclinacao_km, dt):
    """Simula um voo. dt é o passo de tempo: menor = mais preciso e mais lento.

    record_dt=dt grava todos os passos. O padrão (um ponto a cada 0,5 s) perderia o fim do voo: o motor de
    alinhamento é tão forte que muda a velocidade em mais de 100 m/s nesse tempo, e a órbita final sairia errada.
    """
    guiagem = GuidanceConfig(pitch_end_altitude_km=fim_inclinacao_km, pitch_exponent=EXPOENTE)
    return simulate_ascent(jinx, base, alvo, guidance=guiagem, dt=dt, record_dt=dt, t_max=3000.0)


def achar_inclinacao(dt):
    """Bisseção: corta o intervalo ao meio até o apogeu cair em 500 km."""
    baixo, alto = 80.0, 160.0
    for _ in range(14):
        meio = (baixo + alto) / 2
        apogeu = voar(meio, dt).events["apogee_altitude_km"]
        if apogeu < alvo.altitude_km:
            baixo = meio   # subiu pouco: deita o foguete mais tarde
        else:
            alto = meio    # subiu demais: deita mais cedo
    return (baixo + alto) / 2


DT = 0.01
fim_inclinacao = achar_inclinacao(dt=0.1)            # busca rápida, com passo grosso
voo = voar(fim_inclinacao, dt=DT)                    # voo final, com passo fino
orbita, resumo, ev = voo.final_orbit(), voo.summary(), voo.events

# =====================================================================================================
# PARTE 3: comparação com o TCC
# =====================================================================================================
MU, RAIO = voo.earth.mu, voo.earth.radius
v_circular = np.sqrt(MU / (RAIO + 500e3))            # velocidade para ficar em órbita circular a 500 km


def g_no_fim_da_queima(i):
    """Aceleração do motor quando o propelente do estágio i acaba (o pior momento: foguete leve, motor igual)."""
    acima = jinx.stage_masses_above[i]
    if i == 2:
        acima -= jinx.fairing_kg                     # a coifa já foi solta a 110 km
    st = jinx.stages[i]
    return st.thrust_vac_n / ((st.dry_mass_kg + acima) * G0)


g1, g2 = g_no_fim_da_queima(0), g_no_fim_da_queima(1)

print("\n=== VOO DO JINX NO PINNeAPPle ===")
print(f"carga (satélite)        {jinx.payload_kg:.0f} kg")
print(f"massa na decolagem      {jinx.liftoff_mass_kg:,.0f} kg")
print(f"fim da inclinação       {fim_inclinacao:.1f} km (ajustado para o apogeu dar 500 km)")
print(f"altitude ao ligar o motor de alinhamento  {ev['apogee_altitude_km']:.1f} km, em T+{ev['apogee_s']:.0f} s")
print(f"órbita final            {orbita['perigee_km']:.0f} x {orbita['apogee_km']:.0f} km")
print(f"fim do voo              T+{ev['cutoff_s']:.0f} s ({ev['cutoff_reason']})")
print(f"sobra de propelente     {ev['propellant_left_kg']:.0f} kg no motor de alinhamento")
print(f"aceleração máxima       {resumo['max_acceleration_g']:.0f} g (no motor de alinhamento)")
print(f"pressão dinâmica máxima {resumo['max_q_pa'] / 1e3:.0f} kPa")

print("\n=== PINNeAPPle x TCC ===")
linhas = [
    ("velocidade orbital a 500 km [m/s]", v_circular, 7850),
    ("tempo de queima do estágio 1 [s]", estagio_1.burn_time_vac_s, 80),
    ("tempo de queima do estágio 2 [s]", estagio_2.burn_time_vac_s, 45),
    ("tempo até a órbita [s]", ev["cutoff_s"], 235),
    ("aceleração no fim do estágio 1 [g]", g1, 3),
    ("aceleração no fim do estágio 2 [g]", g2, 3),
]
print(f"{'':38}{'PINNeAPPle':>12}{'TCC':>10}")
for nome, nosso, tcc in linhas:
    print(f"{nome:38}{nosso:12.1f}{tcc:10.0f}")
print("(3 g é o limite que o próprio TCC exige na p. 36, não um resultado dele)")

# =====================================================================================================
# PARTE 4: arquivos de saída
# =====================================================================================================
# Pontos lidos a olho nas Figuras 4.2, 4.3 e 4.4 do TCC. [FIGURA]
tcc_velocidade = [(0, 0), (80, 1750), (100, 1950), (145, 5050), (220, 5400), (230, 7950)]
tcc_massa = [(0, 30000), (80, 20800), (85, 6300), (100, 6300), (145, 1400), (220, 1400), (230, 450)]
tcc_altitude = [(0, 0), (100, 105), (200, 345), (260, 487), (300, 484), (400, 497)]

fig, eixos = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
paineis = [
    (voo.altitude / 1e3, tcc_altitude, "altitude [km]"),
    (voo.speed_rel, tcc_velocidade, "velocidade em relação ao ar [m/s]"),
    (voo.mass, tcc_massa, "massa [kg]"),
]
for eixo, (nosso, tcc, titulo) in zip(eixos, paineis, strict=True):
    eixo.plot(voo.t, nosso, color="#1f5fa8", label="PINNeAPPle")
    eixo.plot(*zip(*tcc, strict=True), "o--", color="#d1662a", ms=4, lw=1, label="TCC, 300 kg (lido do gráfico)")
    eixo.set_ylabel(titulo)
    eixo.grid(alpha=0.3)
eixos[0].legend()
eixos[-1].set_xlabel("tempo [s]")
fig.suptitle(f"Jinx com {jinx.payload_kg:.0f} kg: PINNeAPPle x TCC")
fig.tight_layout()
fig.savefig(os.path.join(SAIDA, "comparacao.png"), dpi=150)

with open(os.path.join(SAIDA, "resultado.json"), "w", encoding="utf-8") as arquivo:
    json.dump(pp.to_jsonable({"foguete": jinx.summary(), "orbita": orbita, "voo": resumo,
                              "fim_inclinacao_km": fim_inclinacao}), arquivo, indent=1, ensure_ascii=False)
print("\narquivos em", SAIDA)

if opcoes.telas:
    from pinneapple_simulation.launch.visuals import flight_scene, mission_control

    for vista in ("globe", "vehicle"):
        pp.viz.web_viewer(flight_scene(voo, view=vista), os.path.join(SAIDA, vista), single_file=True)
    painel = mission_control(voo, os.path.join(SAIDA, "painel.html"), title="Jinx: controle de missão")

    # Contorno de um defeito da biblioteca (versão de 26/12/2026): o painel sai pedindo um arquivo "theme.js" que não
    # vai junto, e a página abre vazia. Aqui colocamos o conteúdo desse arquivo dentro da própria página.
    from pinneapple_tools.visualization import studio

    PEDIDO = 'import { THEME } from "./theme.js";'
    with open(os.path.join(os.path.dirname(studio.__file__), "web", "theme.js"), encoding="utf-8") as arquivo:
        tema = arquivo.read().replace("export const", "const").replace("export default THEME;", "")
    with open(painel, encoding="utf-8") as arquivo:
        pagina = arquivo.read()
    with open(painel, "w", encoding="utf-8") as arquivo:
        arquivo.write(pagina.replace(PEDIDO, tema))
    print("telas: globe/index.html, vehicle/index.html e painel.html")
