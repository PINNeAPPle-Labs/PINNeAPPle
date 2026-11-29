"""O roadmap de 68 famílias: o solver de cada uma, e os cinco estágios que todo pipeline tem de ter.

Este módulo é o ``ref.txt`` em forma de dado. Ele existe por uma razão prática: um catálogo de famílias sem o solver
ao lado é uma lista de desejos. Aqui cada família declara **quem gera o campo** (o simulador principal e o
alternativo, que serve de conferência independente), o que entra, o que sai, quanto custa um caso e em que fase do
roadmap ela está — e, quando o nosso catálogo já tem uma família equivalente, o nome dela.

A regra que o módulo aplica a toda entrada é a mesma, e é o que o dono da campanha pediu: **nenhum pipeline existe sem
os cinco estágios**. ``stages()`` devolve-os para qualquer família, e o teste do módulo confere que os cinco estão lá
em cada uma — geração e validação de geometria e malha, simulação, geração de dados, treino e validação. O que muda de
família para família é o conteúdo de cada estágio, não a existência dele.

Onde ``ours`` é vazio, a família ainda não existe no catálogo e o road map manda criá-la. Onde ``ours`` aponta para uma
família nossa, o que falta é a conversão do campo para o solver principal — o mesmo trabalho que o ``pp_airfoil_cfd``
fez para o aerofólio.

    python -m pinneapple_neural.lpm_roadmap            # a tabela: família, solver, fase, e se já existe
    python -m pinneapple_neural.lpm_roadmap --stages pp_head   # os cinco estágios de uma família
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

__all__ = ["FAMILIES", "STAGES", "by_name", "stages", "summary", "main"]

#: os cinco estágios, na ordem em que rodam. Nenhum pipeline está completo sem os cinco — um modelo treinado sobre
#: geometria não validada aprende o erro da geometria, e um modelo validado contra o próprio solver não foi validado.
STAGES: tuple[tuple[str, str], ...] = (
    ("1 · geometria e malha", "gerar a geometria a partir dos parâmetros e a malha a partir dela; **validar** as duas "
                              "antes de gastar solver: geometria fechada e dentro da caixa declarada, malha sem célula "
                              "negativa, y+ onde a parede importa, e independência de malha em duas resoluções"),
    ("2 · simulação", "o solver principal resolve o caso; o alternativo resolve o mesmo caso quando se quer uma "
                      "segunda opinião de código, e é o que separa 'o solver convergiu' de 'o solver está certo'"),
    ("3 · geração de dados", "o campo é lido na superfície/volume declarado, amostrado nos pontos que a família "
                             "define, e escrito com os parâmetros, as forças integradas e a procedência"),
    ("4 · treino", "o modelo é ajustado no espaço de projeto com o split por corpo, e o baseline de campo constante "
                   "sai ao lado: sem ele, um L2 não diz se o modelo aprendeu"),
    ("5 · validação", "held-out por corpo (L2, p90, máximo) contra a tolerância da família, sonda de fora-da-faixa "
                      "para o Domain Guard, e a conferência contra a referência independente — a tabela medida, a "
                      "campanha publicada ou o ensaio"),
)

#: family id -> (solver principal, alternativos, entradas, saídas, custo por caso, complexidade, fase, prioridade,
#: nossa família no catálogo ou "" quando ainda não existe)
FAMILIES: dict[str, dict[str, Any]] = {
    # ---------------------------------------------------------------- 1. as oito famílias originais (fase 0)
    "shift_wing": {"ours": "pp_shift_wing", "main": "dados da Luminary (SHIFT-Wing)", "alt": "OpenFOAM, SU2",
                   "inputs": "geometria do CRM, incidência, Mach", "outputs": "pressão e atrito superficial",
                   "cost": "leitura", "complexity": "média", "phase": 0, "priority": "P0"},
    "car": {"ours": "pp_car", "main": "OpenFOAM", "alt": "SU2",
            "inputs": "geometria do veículo, velocidade, altura do solo", "outputs": "pressão, velocidade e arrasto",
            "cost": "3 a 6 h", "complexity": "alta", "phase": 0, "priority": "P0"},
    "wing3d": {"ours": "pp_wing3d", "main": "OpenFOAM", "alt": "SU2",
               "inputs": "geometria da asa, incidência, Mach, Reynolds", "outputs": "sustentação, pressão e arrasto",
               "cost": "1 a 4 h", "complexity": "alta", "phase": 0, "priority": "P0"},
    "aircraft": {"ours": "pp_aircraft", "main": "OpenFOAM", "alt": "SU2",
                 "inputs": "asa, empenagem, incidência, velocidade", "outputs": "campos aerodinâmicos e forças",
                 "cost": "1 a 6 h", "complexity": "muito alta", "phase": 0, "priority": "P0"},
    "marine": {"ours": "pp_marine", "main": "OpenFOAM", "alt": "DualSPHysics",
               "inputs": "casco, velocidade, profundidade", "outputs": "resistência, pressão e ondas",
               "cost": "10 min a 2 h", "complexity": "alta", "phase": 0, "priority": "P1"},
    "pump": {"ours": "pp_pump", "main": "OpenFOAM (MRF)", "alt": "Code_Saturne",
             "inputs": "rotor, voluta, rotação, vazão", "outputs": "pressão, vazão e eficiência",
             "cost": "20 min a 2 h", "complexity": "alta", "phase": 0, "priority": "P0"},
    "carcrash": {"ours": "pp_carcrash", "main": "CalculiX explícito (a adequação a avaliar)", "alt": "OpenRadioss",
                 "inputs": "estrutura, massa, velocidade de impacto", "outputs": "deformação, intrusão e desaceleração",
                 "cost": "10 min a 2 h", "complexity": "muito alta", "phase": 0, "priority": "P1"},
    "coldplate": {"ours": "pp_coldplate", "main": "OpenFOAM + CHT", "alt": "Elmer FEM",
                  "inputs": "canal, material, potência, vazão", "outputs": "temperatura e perda de pressão",
                  "cost": "2 a 20 min", "complexity": "média", "phase": 0, "priority": "P0"},
    # ---------------------------------------------------------------- 2. energia e geração elétrica (fase 1)
    "wind_turbine": {"ours": "pp_turbine", "main": "OpenFOAM", "alt": "OpenFAST, QBlade, CalculiX",
                     "inputs": "pás, vento, rotação, inclinação, materiais",
                     "outputs": "pressão, velocidade, potência, torque, deformação e esforços",
                     "cost": "30 min a 12 h", "complexity": "alta", "phase": 1, "priority": "P1"},
    "wind_farm": {"ours": "pp_windfarm", "main": "AMR-Wind", "alt": "OpenFOAM, FLORIS, FAST.Farm",
                  "inputs": "posição das turbinas, relevo, direção do vento, atmosfera",
                  "outputs": "geração, turbulência e interação entre turbinas",
                  "cost": "2 a 48 h", "complexity": "muito alta", "phase": 3, "priority": "P0"},
    "gas_turbine": {"ours": "", "main": "OpenFOAM", "alt": "SU2, Cantera, Code_Saturne",
                    "inputs": "geometria, rotação, temperatura, pressão e vazão",
                    "outputs": "eficiência, distribuição térmica, pressão e velocidade",
                    "cost": "2 a 24 h", "complexity": "muito alta", "phase": 2, "priority": "P2"},
    "hydro_turbine": {"ours": "", "main": "OpenFOAM", "alt": "Code_Saturne, TELEMAC",
                      "inputs": "rotor, vazão, rotação e pressão",
                      "outputs": "torque, eficiência, cavitação e pressão",
                      "cost": "1 a 12 h", "complexity": "alta", "phase": 2, "priority": "P2"},
    "solar_thermal": {"ours": "", "main": "OpenFOAM", "alt": "SolTrace, Elmer FEM",
                      "inputs": "coletores, radiação, materiais e vazão",
                      "outputs": "temperatura, fluxo térmico e eficiência",
                      "cost": "20 min a 4 h", "complexity": "média", "phase": 2, "priority": "P2"},
    "nuclear_thermal": {"ours": "", "main": "MOOSE/Pronghorn", "alt": "NekRS, OpenFOAM",
                        "inputs": "canais de refrigeração, propriedades térmicas, operação",
                        "outputs": "distribuição térmica, escoamento e transferência de calor",
                        "cost": "4 a 48 h", "complexity": "muito alta", "phase": 4, "priority": "P2"},
    # ---------------------------------------------------------------- 3. aeroespacial (fase 1 e 4)
    "rocket_thermal": {"ours": "pp_thermalshield", "main": "Elmer FEM", "alt": "OpenFOAM, Code_Aster",
                       "inputs": "materiais, isolamento, geometria e condições térmicas",
                       "outputs": "temperatura, expansão térmica e fluxo de calor",
                       "cost": "1 a 24 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    "spacecraft": {"ours": "pp_spacethermal", "main": "Elmer FEM", "alt": "GMAT, FreeFEM",
                   "inputs": "geometria do satélite, materiais, orientação, órbita",
                   "outputs": "temperatura, distribuição de calor e ciclos térmicos",
                   "cost": "30 min a 12 h", "complexity": "alta", "phase": 4, "priority": "P1"},
    "reentry_thermal": {"ours": "pp_thermalshield", "main": "Eilmer", "alt": "SU2, Elmer FEM",
                        "inputs": "cápsula, materiais, condições térmicas externas",
                        "outputs": "temperatura superficial, transferência de calor e resposta térmica",
                        "cost": "4 a 48 h", "complexity": "muito alta", "phase": 4, "priority": "P1"},
    "drone": {"ours": "", "main": "OpenFOAM", "alt": "Gazebo, JSBSim, SU2",
              "inputs": "geometria, massa, rotores, ambiente",
              "outputs": "forças aerodinâmicas, consumo e estabilidade",
              "cost": "30 min a 8 h", "complexity": "alta", "phase": 2, "priority": "P2"},
    "helicopter_rotor": {"ours": "", "main": "OpenFOAM", "alt": "DUST, SU2",
                         "inputs": "pás, rotação e condições de voo",
                         "outputs": "sustentação, torque, pressão e esteira",
                         "cost": "2 a 24 h", "complexity": "muito alta", "phase": 2, "priority": "P2"},
    "aeroelasticity": {"ours": "pp_aeroelastic", "main": "OpenFOAM + CalculiX + preCICE", "alt": "SU2, Code_Aster",
                       "inputs": "geometria, rigidez, materiais, carregamento",
                       "outputs": "deformação, vibração, tensão e estabilidade",
                       "cost": "2 a 48 h", "complexity": "muito alta", "phase": 2, "priority": "P1"},
    # ---------------------------------------------------------------- 4. siderurgia e metalurgia (fase 2)
    "reheating_furnace": {"ours": "pp_furnace", "main": "OpenFOAM", "alt": "Code_Saturne, Elmer FEM, Cantera",
                          "inputs": "forno, queimadores, temperatura, produção, aço",
                          "outputs": "temperatura interna e superficial, consumo e uniformidade",
                          "cost": "2 a 24 h", "complexity": "muito alta", "phase": 2, "priority": "P0"},
    "direct_reduction": {"ours": "pp_reactor", "main": "OpenFOAM + Cantera", "alt": "MFiX, LIGGGHTS, CFDEM",
                         "inputs": "reator, briquetes, gases, térmica e operação",
                         "outputs": "temperatura, gases, conversão química e produção",
                         "cost": "4 a 72 h", "complexity": "muito alta", "phase": 3, "priority": "P0"},
    "continuous_casting": {"ours": "pp_casting", "main": "OpenFOAM", "alt": "MOOSE, Elmer FEM",
                           "inputs": "molde, velocidade de lingotamento, temperatura, refrigeração",
                           "outputs": "frente de solidificação, temperatura e casca",
                           "cost": "2 a 24 h", "complexity": "muito alta", "phase": 2, "priority": "P1"},
    "hot_rolling": {"ours": "pp_hotrolling", "main": "CalculiX", "alt": "Code_Aster, MOOSE",
                    "inputs": "rolos, material, temperatura, velocidade, redução",
                    "outputs": "deformação, tensão, temperatura e força",
                    "cost": "1 a 12 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    "electric_arc_furnace": {"ours": "pp_furnace", "main": "OpenFOAM + Elmer FEM", "alt": "Code_Saturne, MOOSE",
                             "inputs": "geometria, materiais, condições elétricas e térmicas",
                             "outputs": "temperatura, transferência de calor e eficiência",
                             "cost": "4 a 48 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    "refractory": {"ours": "", "main": "Code_Aster", "alt": "MOOSE, CalculiX",
                   "inputs": "revestimento, materiais e ciclos térmicos",
                   "outputs": "tensões térmicas, deformações, dano e regiões críticas",
                   "cost": "1 a 12 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    # ---------------------------------------------------------------- 5. semicondutores e computação (fase 1 e 2)
    "chip_thermal": {"ours": "pp_electronics", "main": "Elmer FEM", "alt": "OpenFOAM, MOOSE, 3D-ICE",
                     "inputs": "arquitetura do chip, potência, materiais, refrigeração",
                     "outputs": "temperatura, pontos quentes e resistência térmica",
                     "cost": "10 min a 4 h", "complexity": "média", "phase": 1, "priority": "P0"},
    "chip_packaging": {"ours": "pp_chippackaging", "main": "Elmer FEM + CalculiX", "alt": "Code_Aster, MOOSE",
                       "inputs": "camadas, materiais, interconexões, potência e dimensões",
                       "outputs": "temperatura, deformação, tensão e expansão térmica",
                       "cost": "30 min a 12 h", "complexity": "alta", "phase": 2, "priority": "P0"},
    "wafer_deposition": {"ours": "pp_semiconductor", "main": "OpenFOAM + Cantera", "alt": "MOOSE, ViennaPS",
                         "inputs": "câmara, temperatura, pressão, gases",
                         "outputs": "uniformidade da deposição, temperatura e espessura",
                         "cost": "1 a 24 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    "plasma_etching": {"ours": "", "main": "WarpX", "alt": "VSim (comercial), ViennaPS",
                       "inputs": "câmara, plasma, materiais",
                       "outputs": "distribuição de partículas, campos e perfil de corrosão",
                       "cost": "4 a 72 h", "complexity": "muito alta", "phase": 4, "priority": "P2"},
    "data_center": {"ours": "pp_datacenter", "main": "OpenFOAM", "alt": "Code_Saturne, EnergyPlus",
                    "inputs": "layout dos servidores, potência, ventilação",
                    "outputs": "temperatura, velocidade do ar e consumo",
                    "cost": "30 min a 8 h", "complexity": "média", "phase": 1, "priority": "P0"},
    "immersion_cooling": {"ours": "pp_coldplate", "main": "OpenFOAM", "alt": "Basilisk, Elmer FEM",
                          "inputs": "geometria, potência, fluido refrigerante",
                          "outputs": "temperatura, circulação e transferência de calor",
                          "cost": "1 a 12 h", "complexity": "alta", "phase": 3, "priority": "P2"},
    # ---------------------------------------------------------------- 6. petróleo, gás e recursos naturais (fase 1 e 3)
    "reservoir": {"ours": "pp_reservoir_opm", "main": "OPM Flow", "alt": "MRST, GEOS, DuMuX",
                  "inputs": "geologia, permeabilidade, porosidade, poços e produção",
                  "outputs": "pressão, saturação, produção e recuperação",
                  "cost": "30 min a 24 h", "complexity": "alta", "phase": 1, "priority": "P0"},
    "multiphase_pipeline": {"ours": "pp_pipeflow", "main": "OpenFOAM", "alt": "Basilisk, MFiX",
                            "inputs": "geometria, inclinação, vazões, fluidos",
                            "outputs": "distribuição das fases, pressão, velocidade e regimes",
                            "cost": "1 a 24 h", "complexity": "alta", "phase": 3, "priority": "P1"},
    "co2_storage": {"ours": "pp_poroelastic", "main": "GEOS", "alt": "OPM Flow, DuMuX, PFLOTRAN",
                    "inputs": "geologia, permeabilidade, porosidade, armazenamento",
                    "outputs": "distribuição de CO2, pressão e evolução temporal",
                    "cost": "2 a 48 h", "complexity": "muito alta", "phase": 3, "priority": "P1"},
    "geothermal": {"ours": "", "main": "OpenGeoSys", "alt": "PFLOTRAN, MOOSE, DuMuX",
                   "inputs": "geologia, temperatura, rochas, poços",
                   "outputs": "temperatura, pressão e energia recuperada",
                   "cost": "1 a 48 h", "complexity": "alta", "phase": 3, "priority": "P2"},
    "pipeline_erosion": {"ours": "pp_pipeerosion", "main": "OpenFOAM", "alt": "MFiX, CFDEM",
                         "inputs": "tubulação, vazão, partículas, material",
                         "outputs": "taxa de erosão, regiões críticas, pressão e velocidade",
                         "cost": "30 min a 8 h", "complexity": "alta", "phase": 1, "priority": "P0"},
    "offshore_riser": {"ours": "pp_offshore", "main": "OpenFOAM + Code_Aster + preCICE", "alt": "MoorDyn, CalculiX",
                       "inputs": "geometria, profundidade, correntes, materiais",
                       "outputs": "vibração, deslocamento, tensão e fadiga",
                       "cost": "2 a 48 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    # ---------------------------------------------------------------- 7. engenharia industrial (fase 1 e 2)
    "heat_exchanger": {"ours": "pp_exchanger", "main": "OpenFOAM", "alt": "Code_Saturne, Elmer FEM",
                       "inputs": "geometria, materiais, vazões e temperaturas",
                       "outputs": "transferência de calor, temperatura e perda de pressão",
                       "cost": "20 min a 8 h", "complexity": "média", "phase": 1, "priority": "P0"},
    "compressor": {"ours": "pp_compressor", "main": "OpenFOAM", "alt": "SU2, Code_Saturne",
                   "inputs": "geometria, rotação, vazão, pressão",
                   "outputs": "eficiência, razão de pressão, temperatura e velocidade",
                   "cost": "1 a 12 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    "cyclone": {"ours": "pp_separator", "main": "OpenFOAM", "alt": "MFiX, CFDEM",
                "inputs": "geometria, velocidade, concentração e tamanho das partículas",
                "outputs": "eficiência de separação, perda de pressão e trajetórias",
                "cost": "30 min a 12 h", "complexity": "média/alta", "phase": 2, "priority": "P2"},
    "chemical_reactor": {"ours": "pp_reactor", "main": "OpenFOAM + Cantera", "alt": "MFiX, MOOSE",
                         "inputs": "geometria, composição, temperatura, pressão, vazão",
                         "outputs": "conversão, temperatura, concentração e rendimento",
                         "cost": "1 a 48 h", "complexity": "muito alta", "phase": 2, "priority": "P2"},
    "industrial_mixer": {"ours": "pp_mill", "main": "OpenFOAM", "alt": "MFiX, DualSPHysics",
                         "inputs": "tanque, agitadores, rotação, viscosidade",
                         "outputs": "homogeneidade, torque, potência e tempo de mistura",
                         "cost": "1 a 12 h", "complexity": "alta", "phase": 2, "priority": "P2"},
    "electric_motor": {"ours": "pp_motor", "main": "Elmer FEM", "alt": "GetDP, FEMM, Pyleecan",
                       "inputs": "geometria, materiais magnéticos, enrolamentos, corrente, rotação",
                       "outputs": "torque, campo magnético, perdas, eficiência e temperatura",
                       "cost": "20 min a 8 h", "complexity": "alta", "phase": 2, "priority": "P0"},
    # ---------------------------------------------------------------- 8. engenharia civil (fase 2 e 3)
    "bridge": {"ours": "", "main": "OpenSees", "alt": "Code_Aster, Kratos",
               "inputs": "geometria, materiais, cargas e apoios",
               "outputs": "deslocamento, tensão, vibração e fadiga",
               "cost": "30 min a 12 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    "skyscraper": {"ours": "pp_buildingwind", "main": "OpenFOAM + OpenSees", "alt": "Kratos, Code_Aster",
                   "inputs": "edifício, entorno urbano, vento, materiais",
                   "outputs": "pressão, forças, vibração e deslocamento",
                   "cost": "2 a 24 h", "complexity": "alta", "phase": 3, "priority": "P1"},
    "earthquake": {"ours": "", "main": "OpenSees", "alt": "SeisSol, SPECFEM3D",
                   "inputs": "estrutura, solo e registros sísmicos",
                   "outputs": "deslocamento, aceleração, dano e resposta",
                   "cost": "1 a 48 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    "dam": {"ours": "", "main": "Code_Aster + OpenGeoSys", "alt": "Kratos, TELEMAC",
            "inputs": "geometria, materiais, nível da água, solo",
            "outputs": "tensão, deformação, infiltração e pressão",
            "cost": "1 a 24 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    "tunnel": {"ours": "", "main": "OpenGeoSys", "alt": "Code_Aster, OpenFOAM",
               "inputs": "geometria, geologia, profundidade, ventilação",
               "outputs": "deformação, pressão, estabilidade e circulação do ar",
               "cost": "1 a 24 h", "complexity": "alta", "phase": 3, "priority": "P2"},
    "concrete_fracture": {"ours": "pp_fracture", "main": "MOOSE", "alt": "OOFEM, Code_Aster, FEniCSx",
                          "inputs": "geometria, materiais, defeitos e carregamentos",
                          "outputs": "propagação de trinca, tensão, deformação e dano",
                          "cost": "1 a 24 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    # ---------------------------------------------------------------- 9. medicina e biotecnologia (fase 4)
    "heart": {"ours": "pp_cardiac", "main": "SimVascular/svFSIplus", "alt": "openCARP, FEBio, FEniCSx",
              "inputs": "anatomia cardíaca, tecidos e circulação",
              "outputs": "fluxo, pressão, deformação e atividade elétrica",
              "cost": "4 a 72 h", "complexity": "muito alta", "phase": 4, "priority": "P1"},
    "brain": {"ours": "pp_brain", "main": "SimVascular", "alt": "OpenFOAM, FEniCSx, FEBio",
              "inputs": "anatomia vascular, tecidos e circulação",
              "outputs": "pressão, velocidade, distribuição de fluxo e tensão",
              "cost": "2 a 48 h", "complexity": "muito alta", "phase": 4, "priority": "P1"},
    "lung": {"ours": "", "main": "OpenFOAM", "alt": "SimVascular, FEBio",
             "inputs": "geometria pulmonar, respiração, tecidos",
             "outputs": "distribuição do ar, pressão e resistência",
             "cost": "1 a 24 h", "complexity": "alta", "phase": 4, "priority": "P2"},
    "orthopedic": {"ours": "", "main": "FEBio", "alt": "CalculiX, Code_Aster, SOFA",
                   "inputs": "osso, prótese, materiais e cargas",
                   "outputs": "tensão, deformação, contato e esforços",
                   "cost": "30 min a 12 h", "complexity": "alta", "phase": 4, "priority": "P2"},
    "bioreactor": {"ours": "pp_reactor", "main": "OpenFOAM", "alt": "MFiX, COPASI",
                   "inputs": "geometria, agitação, nutrientes, oxigenação",
                   "outputs": "concentração, oxigênio, mistura e crescimento",
                   "cost": "1 a 24 h", "complexity": "muito alta", "phase": 4, "priority": "P2"},
    "tissue_thermal": {"ours": "", "main": "FEniCSx", "alt": "Elmer FEM, FEBio",
                       "inputs": "geometria anatômica, propriedades térmicas, condições externas",
                       "outputs": "distribuição de temperatura e transferência de calor",
                       "cost": "20 min a 8 h", "complexity": "média/alta", "phase": 4, "priority": "P2"},
    # ---------------------------------------------------------------- 10. meio ambiente (fase 3 e 4)
    "flood": {"ours": "pp_freesurface", "main": "TELEMAC-2D/3D", "alt": "ANUGA, HEC-RAS",
              "inputs": "topografia, chuva, rios, drenagem, ocupação",
              "outputs": "profundidade, velocidade e áreas inundadas",
              "cost": "30 min a 24 h", "complexity": "alta", "phase": 3, "priority": "P1"},
    "wildfire": {"ours": "", "main": "WRF-Fire", "alt": "QUIC-Fire, FDS",
                 "inputs": "vegetação, relevo, umidade, meteorologia",
                 "outputs": "área afetada, evolução e distribuição térmica",
                 "cost": "2 a 48 h", "complexity": "muito alta", "phase": 3, "priority": "P2"},
    "urban_wind": {"ours": "pp_buildingwind", "main": "OpenFOAM", "alt": "PALM, Code_Saturne",
                   "inputs": "geometria urbana, altura dos edifícios, atmosfera",
                   "outputs": "velocidade, turbulência e conforto",
                   "cost": "1 a 24 h", "complexity": "alta", "phase": 3, "priority": "P1"},
    "ocean_currents": {"ours": "", "main": "ROMS", "alt": "MITgcm, NEMO",
                       "inputs": "batimetria, temperatura, salinidade, ventos, marés",
                       "outputs": "correntes, temperatura, salinidade e transporte",
                       "cost": "4 a 72 h", "complexity": "muito alta", "phase": 4, "priority": "P2"},
    "air_pollution": {"ours": "", "main": "WRF-Chem", "alt": "OpenFOAM, PALM",
                      "inputs": "geometria urbana, emissões, meteorologia",
                      "outputs": "concentração e dispersão de poluentes",
                      "cost": "2 a 48 h", "complexity": "muito alta", "phase": 4, "priority": "P2"},
    "glacier": {"ours": "", "main": "Elmer/Ice", "alt": "PISM, ISSM",
                "inputs": "topografia, espessura, temperatura, clima",
                "outputs": "velocidade do gelo, deformação e massa",
                "cost": "2 a 48 h", "complexity": "muito alta", "phase": 4, "priority": "P2"},
    # ---------------------------------------------------------------- 11. manufatura avançada (fase 2 e 3)
    "metal_printing": {"ours": "", "main": "MOOSE", "alt": "ExaCA, ExaAM, OpenFOAM",
                       "inputs": "geometria, materiais, parâmetros de fabricação",
                       "outputs": "temperatura, solidificação, microestrutura e deformação",
                       "cost": "2 a 72 h", "complexity": "muito alta", "phase": 3, "priority": "P1"},
    "injection_molding": {"ours": "", "main": "OpenFOAM", "alt": "Kratos, Elmer FEM",
                          "inputs": "molde, material, temperatura, pressão",
                          "outputs": "preenchimento, temperatura, pressão e defeitos",
                          "cost": "1 a 12 h", "complexity": "alta", "phase": 3, "priority": "P2"},
    "welding": {"ours": "pp_welding", "main": "Code_Aster", "alt": "CalculiX, MOOSE",
                "inputs": "geometria, materiais, fonte térmica, soldagem",
                "outputs": "temperatura, deformação, tensão residual e regiões críticas",
                "cost": "1 a 24 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    "composite": {"ours": "pp_composite", "main": "CalculiX", "alt": "Code_Aster, MOOSE, DAMASK",
                  "inputs": "fibras, camadas, materiais e carregamentos",
                  "outputs": "rigidez, tensão, deformação e falha",
                  "cost": "30 min a 12 h", "complexity": "alta", "phase": 2, "priority": "P1"},
    "metamaterial": {"ours": "", "main": "FEniCSx", "alt": "SfePy, Elmer FEM, MEEP",
                     "inputs": "microestrutura, células e materiais",
                     "outputs": "propriedades mecânicas, acústicas, térmicas ou eletromagnéticas",
                     "cost": "20 min a 12 h", "complexity": "alta", "phase": 4, "priority": "P1"},
    "lattice_structure": {"ours": "", "main": "CalculiX", "alt": "FEniCSx, Code_Aster, Kratos",
                          "inputs": "células, densidade, materiais e carregamentos",
                          "outputs": "resistência, rigidez, deformação e tensão",
                          "cost": "20 min a 8 h", "complexity": "média/alta", "phase": 1, "priority": "P1"},
}


#: As famílias que o produto precisa e a lista de referência **não** tem.
#:
#: Estão separadas de :data:`FAMILIES` de propósito: aquelas 68 são o mapa de referência, e uma lista que cresce por
#: decisão nossa não pode mais ser comparada com ele. O míssil é o caso que o dono do produto levantou: o mapa tem
#: avião e asa, e o corpo esbelto com aletas é outro programa — mesmo solver, outra geometria paramétrica, outro
#: regime (ângulo de ataque alto e escoamento cruzado).
EXTRAS: dict[str, dict[str, Any]] = {
    "missile": {
        "ours": "", "main": "OpenFOAM (simpleFoam / rhoCentralFoam)", "alt": "SU2",
        "inputs": "corpo (ogiva, alongamento, diâmetro), conjunto de aletas, ângulo de ataque, Mach, altitude",
        "outputs": "pressão e atrito superficial, coeficientes por painel (corpo, aletas), margem estática",
        "cost": "2 a 6 h", "complexity": "alta", "phase": 1, "priority": "P1",
        "why": "o SHIFT-Missile da Luminary é o nono modelo deles e o único dos nove que não temos: corpo esbelto "
               "com aletas em AoA alto não é a asa com outro parâmetro, é outra geometria e outro regime",
        "blocked_by": "a geometria paramétrica e o caso de verificação (força lateral contra a literatura) precisam "
                      "ser montados antes de qualquer treino",
    },
}


def by_name(name: str) -> dict[str, Any]:
    """A família do roadmap, ou ``KeyError`` com as que existem."""
    if name not in FAMILIES and name not in EXTRAS:
        raise KeyError(f"{name!r} não está no roadmap; são {len(FAMILIES)} da referência e "
                       f"{len(EXTRAS)} nossos: {', '.join(sorted(list(FAMILIES) + list(EXTRAS)))}")
    return {"name": name, **(FAMILIES.get(name) or EXTRAS[name])}


def stages(name: str) -> list[dict[str, str]]:
    """Os cinco estágios desta família, com o que cada um faz **nela** — nunca uma lista genérica."""
    entry = by_name(name)
    detail = {
        "1 · geometria e malha": (f"a geometria sai de [{entry['inputs']}]; a malha é gerada dela e as duas são "
                                  f"validadas antes do solver: geometria dentro da caixa, malha sem célula negativa "
                                  f"e independência em duas resoluções"),
        "2 · simulação": (f"{entry['main']} resolve o caso"
                          + (f"; {entry['alt']} resolve o mesmo caso como conferência independente"
                             if entry["alt"] else "")),
        "3 · geração de dados": (f"o campo é lido e amostrado nos pontos da família: {entry['outputs']}; vai com os "
                                 f"parâmetros de entrada e a procedência"),
        "4 · treino": (f"o modelo é ajustado no espaço de projeto de {entry['name']}, com split por corpo e o "
                       f"baseline de campo constante ao lado"),
        "5 · validação": ("held-out por corpo contra a tolerância da família, sonda de fora-da-faixa para o Domain "
                          "Guard, e a conferência contra a referência independente — o solver alternativo quando há, "
                          "e o dado publicado ou medido quando existe"),
    }
    return [{"stage": stage, "does": detail[stage], "rule": rule} for stage, rule in STAGES]


def summary() -> dict[str, Any]:
    """O inventário: quantas famílias, quantas já têm família nossa, e quantas por fase."""
    from .lpm_fidelity import VERDICTS

    mapped = {name: entry["ours"] for name, entry in FAMILIES.items() if entry["ours"]}
    missing_catalogue = sorted(ours for ours in mapped.values() if ours not in VERDICTS)
    phases: dict[int, int] = {}
    for entry in FAMILIES.values():
        phases[entry["phase"]] = phases.get(entry["phase"], 0) + 1
    return {"n_families": len(FAMILIES), "n_extras": len(EXTRAS), "extras": sorted(EXTRAS),
            "n_mapped": len(mapped), "n_new": len(FAMILIES) - len(mapped),
            "by_phase": dict(sorted(phases.items())),
            "mapped_to_a_missing_family": missing_catalogue,
            "solvers": sorted({entry["main"] for entry in FAMILIES.values()})}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="O roadmap de 68 famílias: solver, estágios e fase")
    parser.add_argument("--stages", default=None, metavar="FAMILY", help="os cinco estágios de uma família")
    args = parser.parse_args(argv)

    if args.stages:
        for stage in stages(args.stages):
            print(f"\n{stage['stage']}\n  {stage['does']}\n  regra: {stage['rule']}")
        return 0

    data = summary()
    print(f"{data['n_families']} famílias · {data['n_mapped']} com família nossa · {data['n_new']} a criar · "
          f"fases {data['by_phase']}")
    print(f"\n{'família':20s} {'nossa':18s} {'principal':30s} {'custo':16s} fase prio")
    for name, entry in FAMILIES.items():
        print(f"{name:20s} {(entry['ours'] or '—'):18s} {entry['main'][:30]:30s} {entry['cost']:16s} "
              f"{entry['phase']:^4d} {entry['priority']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
