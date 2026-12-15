"""O inventário de fidelidade: para cada espaço de projeto, o que o campo dele de fato resolve, e o que faria dele
uma solução real.

A pergunta que este módulo responde não é "a família está certa?" — todas estão, e cada uma declara no seu cartão o
que ela **não** modela. A pergunta é outra, e é de produto: **um modelo que aprende esta família acrescenta alguma
coisa?** Um engenheiro que consegue avaliar o campo com cinco linhas de planilha não precisa de um surrogate dele. O
surrogate paga quando a referência custa minutos ou horas — ou quando ela não tem fórmula fechada.

Daí as seis classes:

``solver``
    o campo vem de um solver externo rodando um caso por projeto, aqui: OpenFOAM no canal e na cavidade, CalculiX no
    contato. É a única classe em que o modelo aprende uma solução que ninguém calcula à mão.
``campanha``
    o campo vem de um solver que já rodou e foi publicado — o RANS de aerofólio, o Ahmed body e o SPE10 do OPM. Custa
    só a leitura, e ensina o pipeline a trabalhar com dado de terceiro.
``validação``
    o campo vem de fora e **não** entra em nenhum produto: o SHIFT-Wing da a commercial physics-AI platform.
``numérica``
    uma EDP resolvida aqui mesmo — diferenças finitas, volumes, elementos, painéis. É uma solução de verdade de um
    modelo reduzido: a malha e a física são menores que o problema real, mas não há fórmula fechada no lugar.
``exata``
    a forma fechada **é** a solução exata da EDP completa daquele problema (Kirsch, TE10, Rosenthal, Bessel, Terzaghi).
    Trocar por um solver reproduziria o mesmo número com erro de discretização: não acrescenta física, acrescenta
    verificação — e é para isso que serve.
``reduzida``
    1-D, rede de resistências, faixa, lifting line, ε-NTU, plug flow. A EDP real é 2-D ou 3-D e o modelo a colapsou.
    Aqui um solver **acrescenta física**, e é aqui que o catálogo perde valor como produto.
``empírica``
    uma correlação ou uma norma: Colebrook, DNV-RP-O501, Basquin, os Cp das normas de vento, Sims, Lieblein, Jensen.
    A forma fechada é ajuste de dado, não solução. Um solver acrescenta física; em alguns casos (Colebrook) a
    correlação **é** o modelo de engenharia aceito e trocá-la seria pior.

``real`` é o que faria da família uma solução de verdade, e ``custo`` é a ordem de grandeza por projeto medida nesta
máquina — 10 núcleos, sem cluster. Onde o custo passa de minutos por projeto, cem projetos não cabem numa tarde, e a
família tem de escolher entre um espaço de projeto pequeno (10 a 20 corpos) ou continuar reduzida.

    python -m pinneapple_neural.lpm_fidelity     # a tabela e o resumo
"""
from __future__ import annotations

from typing import Any

__all__ = ["VERDICTS", "TIERS", "summary", "by_tier"]

#: o que cada classe significa, na ordem em que o documento as apresenta
TIERS: dict[str, dict[str, str]] = {
    "solver": {"title": "Solver externo, um caso por projeto",
               "value": "alta — a solução não existe fora de um solver",
               "what": "OpenFOAM, CalculiX ou OPM rodando aqui, um caso por projeto"},
    "campanha": {"title": "Campanha publicada de solver",
                 "value": "alta — dado de terceiro, sem custo de cálculo",
                 "what": "o campo de um solver que já rodou e foi publicado"},
    "validação": {"title": "Validação externa",
                  "value": "alta para o pipeline, zero para produto",
                  "what": "o corpus de outra empresa, sob licença não comercial"},
    "numérica": {"title": "EDP resolvida aqui, modelo reduzido",
                 "value": "média — não há fórmula, mas a física é a reduzida",
                 "what": "diferenças finitas, volumes, elementos ou painéis no próprio processo"},
    "exata": {"title": "Solução exata de uma EDP completa",
              "value": "baixa como surrogate, alta como verificação",
              "what": "Kirsch, TE10, Rosenthal, Bessel, Terzaghi: o solver reproduziria o mesmo número"},
    "reduzida": {"title": "Modelo reduzido de um fenômeno 2-D ou 3-D",
                 "value": "baixa — é aqui que o catálogo perde valor",
                 "what": "1-D, rede de resistências, faixa, lifting line, ε-NTU, plug flow"},
    "empírica": {"title": "Correlação empírica ou norma",
                 "value": "baixa como surrogate",
                 "what": "Colebrook, DNV, Basquin, normas de vento, Sims, Lieblein, Jensen"},
}

#: family -> (classe, o que faria dela uma solução real, custo por projeto, veredito)
VERDICTS: dict[str, tuple[str, str, str, str]] = {
    # --- o campo vem de um solver rodando aqui: o caso que dá valor ao produto -------------------------------
    "pp_channelbump": ("solver", "—", "≈ 30 s (2-D laminar)", "manter: é a régua do solver"),
    "pp_cavity_ghia": ("solver", "—", "6,1 s (2-D laminar)", "manter: é a régua do solver"),
    "pp_contact2d": ("solver", "—", "≈ 20 s (CalculiX, contato)", "manter: é a régua do contato"),
    "pp_airfoil_cfd": ("solver", "—", "≈ 100 s (2-D RANS, 20064 células, medido)",
                       "manter: a conversão do pp_airfoil, verificada contra a campanha publicada"),
    # --- campanhas publicadas: custo zero, física de terceiro --------------------------------------------------
    "pp_airfoil_rans": ("campanha", "—", "leitura", "manter"),
    "pp_car": ("campanha", "3-D RANS turbulento próprio, 3 a 6 h/projeto", "leitura", "manter, e escolher 10 a 20 corpos"),
    "pp_reservoir_opm": ("campanha", "—", "leitura", "manter"),
    "pp_shift_wing": ("validação", "—", "leitura", "manter como régua; licença cc-by-nc"),
    # --- EDP resolvida aqui sobre um modelo menor -------------------------------------------------------------
    "pp_aircraft": ("numérica", "OpenFOAM 3-D RANS em malha de 2 a 5 M células",
                    "1 a 6 h/projeto — só 10 a 20 corpos", "espaço pequeno com solver, ou manter o VLM"),
    "pp_wing3d": ("numérica", "OpenFOAM 3-D RANS compressível", "1 a 4 h/projeto — só 10 a 20 corpos",
                  "espaço pequeno com solver"),
    "pp_turbine": ("numérica", "OpenFOAM 3-D RANS com MRF e malha de passa a passa",
                   "20 min a 2 h/projeto", "espaço de 20 a 40 corpos"),
    "pp_marine": ("numérica", "OpenFOAM interFoam com superfície livre", "10 min a 2 h/projeto",
                  "espaço de 20 a 40 corpos"),
    "pp_bracket": ("numérica", "CalculiX 3-D com o furo e a ligação reais", "≈ 1 min/projeto", "trocar para CalculiX"),
    "pp_bracket3d": ("numérica", "CalculiX 3-D com pré-carga do parafuso", "≈ 2 min/projeto", "trocar para CalculiX"),
    "pp_fin3d": ("numérica", "chtMultiRegionFoam: o ar resolvido, não um h dado", "5 a 30 min/projeto",
                 "trocar: o h é o que a família supõe"),
    "pp_exchanger3d": ("numérica", "chtMultiRegionFoam com a carcaça e os tubos", "10 a 60 min/projeto", "trocar"),
    "pp_cht": ("reduzida", "chtMultiRegionFoam com os dois canais", "5 a 30 min/projeto", "trocar"),
    "pp_capacitor": ("numérica", "eletrostática 3-D (Elmer ou OpenFOAM de potencial)", "segundos a 2 min/projeto",
                     "trocar para 3-D"),
    "pp_battery": ("reduzida", "DFN com eletrólito (PyBaMM) ou FEM térmico-eletroquímico", "10 s a 5 min/projeto",
                   "trocar: o eletrólito é o que falta"),
    "pp_casting": ("reduzida", "OpenFOAM com convecção e solidificação, ou ProCAST", "5 a 60 min/projeto", "trocar"),
    "pp_cardiac": ("reduzida", "monodomínio 3-D com acoplamento mecânico (openCARP)", "1 a 30 min/projeto",
                   "manter: o modelo fenomenológico é escolha declarada"),
    "pp_freesurface": ("reduzida", "interFoam 2-D com o ressalto e a curva", "1 a 10 min/projeto", "trocar"),
    "pp_spacethermal": ("reduzida", "condução 2-D com radiação e vista para o espaço", "1 a 10 min/projeto", "trocar"),
    # --- solução exata de uma EDP completa: um solver não acrescenta física -----------------------------------
    "pp_waveguide": ("exata", "—", "—", "manter: o solver só reproduziria"),
    "pp_plate": ("exata", "CalculiX para a correção de largura finita", "≈ 1 min/projeto",
                 "manter a exata e acrescentar a irmã finita"),
    "pp_welding": ("exata", "—", "—", "manter: Rosenthal é a referência da literatura"),
    "pp_billet": ("exata", "CalculiX ou OpenFOAM 2-D axissimétrico com h variável", "≈ 30 s/projeto",
                  "manter a exata e acrescentar a irmã com h(T)"),
    "pp_thermalshield": ("exata", "—", "—", "manter"),
    "pp_poroelastic": ("exata", "—", "—", "manter: Terzaghi é exato em 1-D"),
    "pp_thermalstress": ("exata", "CalculiX termo-mecânico 3-D", "≈ 1 min/projeto", "manter e acrescentar a 3-D"),
    "pp_fracture": ("exata", "CalculiX com J-integral e plasticidade", "≈ 2 min/projeto", "manter e acrescentar a 3-D"),
    "pp_slosh": ("exata", "interFoam 3-D com a amplitude finita", "10 min a 1 h/projeto", "manter a linear; a não linear é outra família"),
    "pp_offshore": ("exata", "OpenFOAM 3-D com ondas reais (waves2Foam)", "10 min a 1 h/projeto", "manter a linear"),
    # --- modelos reduzidos: aqui está o valor a recuperar ------------------------------------------------------
    "pp_airfoil": ("reduzida", "OpenFOAM 2-D RANS kOmegaSST com y+ < 1", "leitura",
                   "convertida: o caso de uso é a pp_airfoil_cfd; esta fica como régua de potencial dela"),
    "pp_aeroelastic": ("reduzida", "OpenFOAM 3-D + viga acoplada (ou CalculiX acoplado)", "10 min a 1 h/projeto",
                       "trocar a aerodinâmica; a viga pode ficar analítica"),
    "pp_nozzle": ("reduzida", "rhoCentralFoam 2-D axissimétrico com a garganta real", "10 s a 2 min/projeto",
                  "trocar: o choque e a camada limite não estão na forma"),
    "pp_nozzle3d": ("reduzida", "rhoCentralFoam 3-D do contorno biselado", "1 a 10 min/projeto", "trocar"),
    "pp_exchanger": ("reduzida", "chtMultiRegionFoam com a carcaça e os tubos", "10 a 60 min/projeto", "trocar"),
    "pp_fin": ("reduzida", "chtMultiRegionFoam: convecção natural ou forçada resolvida", "2 a 20 min/projeto",
               "trocar: o h é a suposição inteira"),
    "pp_coldplate": ("reduzida", "OpenFOAM do canal + condução conjugada", "2 a 20 min/projeto", "trocar"),
    "pp_heatpump": ("reduzida", "OpenFOAM do ar + modelo de serpentina", "5 a 30 min/projeto", "trocar"),
    "pp_refrigeration": ("reduzida", "idem, com o gelo modelado", "5 a 30 min/projeto", "trocar"),
    "pp_furnace": ("reduzida", "chtMultiRegionFoam 2-D com k(T)", "5 a 30 min/projeto", "trocar"),
    "pp_datacenter": ("reduzida", "OpenFOAM 3-D do corredor com as racks como porosidade", "10 a 60 min/projeto",
                      "trocar: a recirculação é o problema"),
    "pp_buildingwind": ("reduzida", "OpenFOAM 3-D RANS/LES do edifício", "30 min a 4 h/projeto",
                        "trocar com 10 a 20 geometrias"),
    "pp_electronics": ("reduzida", "condução 3-D + convecção resolvida", "1 a 10 min/projeto", "trocar"),
    "pp_pipeflow": ("reduzida", "OpenFOAM 3-D do cotovelo e da válvula", "1 a 10 min/projeto",
                    "manter a 1-D (é o modelo aceito) e acrescentar a 3-D para os acessórios"),
    "pp_pipeerosion": ("empírica", "CFD-DEM ou Euler-Lagrange das partículas", "10 min a 2 h/projeto",
                       "trocar: a trajetória é o que a DNV supõe"),
    "pp_mill": ("reduzida", "DEM (LIGGGHTS) ou CFD-DEM", "10 min a 2 h/projeto", "trocar: o cataracteamento é o problema"),
    "pp_granular": ("reduzida", "DEM do silo em descarga", "10 min a 1 h/projeto", "trocar: a descarga é o caso real"),
    "pp_separator": ("reduzida", "OpenFOAM 3-D com as partículas (Euler-Lagrange)", "5 a 40 min/projeto", "trocar"),
    "pp_reactor": ("reduzida", "OpenFOAM reativo 2-D com dispersão axial", "5 a 40 min/projeto", "trocar"),
    "pp_aorta": ("reduzida", "OpenFOAM 3-D pulsátil com parede elástica", "10 min a 1 h/projeto", "trocar"),
    "pp_brain": ("reduzida", "difusão 3-D com a rede capilar", "1 a 20 min/projeto", "trocar a geometria"),
    "pp_cryotank": ("reduzida", "condução 3-D com os pés e as linhas", "2 a 20 min/projeto", "trocar"),
    "pp_motor": ("reduzida", "magnetoestática 2-D/3-D (Elmer ou FEMM)", "10 s a 5 min/projeto", "trocar: o slot é o que falta"),
    "pp_pump": ("reduzida", "OpenFOAM 3-D com MRF do rotor e da voluta", "20 min a 2 h/projeto", "trocar com 20 a 40 corpos"),
    "pp_compressor": ("reduzida", "OpenFOAM 3-D de um passe de pás", "20 min a 2 h/projeto", "trocar com 20 a 40 corpos"),
    "pp_valve": ("reduzida", "OpenFOAM 3-D compressível do trim", "5 a 40 min/projeto", "trocar"),
    "pp_composite": ("reduzida", "CalculiX 3-D do laminado com as bordas livres", "2 a 20 min/projeto", "trocar"),
    "pp_cantilever": ("reduzida", "CalculiX 3-D com a seção real", "≈ 30 s/projeto", "trocar: o cisalhamento some na viga"),
    # --- correlações e normas ----------------------------------------------------------------------------------
    "pp_fatigue": ("empírica", "CalculiX com plasticidade cíclica e dano", "5 min a 1 h/projeto", "trocar o espectro, não o campo"),
    "pp_chippackaging": ("numérica", "CalculiX 3-D com viscoplasticidade do solder", "0,7 s/projeto (FEM plano 2-D aqui)",
                         "acrescentar ciclagem térmica e fluência"),
    "pp_semiconductor": ("numérica", "difusão 2-D com D(C) e o dano de implantação", "0,2 s/projeto (difusão 2-D aqui)",
                         "acrescentar o dano, o clustering e a superfície que se move"),
    "pp_hotrolling": ("empírica", "OpenFOAM/Forge 3-D com atrito e σ(T,ε̇)", "5 a 40 min/projeto", "trocar"),
    "pp_carcrash": ("empírica", "CalculiX explícito ou LS-DYNA do rail", "10 min a 2 h/projeto", "trocar"),
    "pp_windfarm": ("empírica", "CFD do parque (SOWFA/OpenFOAM) ou PyWake com dado", "10 min a 1 h/projeto",
                    "manter Jensen para o screening, acrescentar a irmã CFD"),
    "pp_antenna": ("empírica", "CST/HFSS ou OpenEMS para o acoplamento mútuo", "1 a 20 min/projeto", "acrescentar a irmã EM"),
    "pp_eddycurrent": ("empírica", "FEM harmônico 2-D (Elmer) com a sonda real", "10 s a 2 min/projeto", "acrescentar"),
    "pp_reservoir": ("reduzida", "OPM Flow com a malha e o declínio reais", "1 a 20 min/projeto",
                     "já existe a irmã: pp_reservoir_opm"),
}


def by_tier() -> dict[str, list[str]]:
    """As famílias por classe, na ordem do catálogo."""
    out: dict[str, list[str]] = {tier: [] for tier in TIERS}
    for name in sorted(VERDICTS):
        out.setdefault(VERDICTS[name][0], []).append(name)
    return out


def summary() -> dict[str, Any]:
    """Os números que a resposta precisa: quantas em cada classe, e quantas com solver de verdade."""
    groups = by_tier()
    counted = {tier: len(names) for tier, names in groups.items()}
    return {"counts": counted, "total": sum(counted.values()),
            "com_solver": counted.get("solver", 0) + counted.get("campanha", 0) + counted.get("validação", 0),
            "sem_formula": counted.get("solver", 0) + counted.get("campanha", 0) + counted.get("validação", 0)
            + counted.get("numérica", 0)}


def main() -> int:
    import json
    print(json.dumps(summary(), indent=1, ensure_ascii=False))
    for tier, names in by_tier().items():
        print(f"\n{tier} ({len(names)}): {', '.join(names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
