"""Geração de malha com o OpenFOAM: registro de ferramentas, blockMeshDict, snappyHexMeshDict, estudo de refino, e os
dois critérios que decidem nível e recusa (requisito de refino local e resolução da tampa de um bocal)."""
from __future__ import annotations

import pytest

from pinneapple_simulation.meshing import (
    CELULAS_MINIMAS_POR_RECURSO,
    Bocal,
    Caixa,
    Geometria,
    Refino,
    RefinoCaixa,
    RequisitoRefino,
    SnappyConfig,
    aplicar_refino,
    detectar,
    dict_blockmesh,
    dict_refinemesh,
    dict_toposet,
    estudo_de_refino,
    nivel_para_resolver,
    tem,
    validar_bocais,
)


# --- registro ------------------------------------------------------------------------------------------------------
def test_registro_traz_o_catalogo_e_um_veredito_por_ferramenta():
    r = detectar(bashrc="/caminho/que/nao/existe")
    nomes = [m["nome"] for m in r]
    assert {"blockMesh", "snappyHexMesh", "refineMesh", "checkMesh"} <= set(nomes)
    for m in r:
        assert isinstance(m["disponivel"], bool)
        if not m["disponivel"]:
            assert m["motivo"]


def test_registro_detecta_o_openfoam_desta_maquina():
    """Se houver OpenFOAM instalado, o blockMesh aparece — sem inventar quando não houver."""
    if tem("blockMesh"):
        assert any(m["nome"] == "blockMesh" and m["disponivel"] for m in detectar())


# --- blockMesh -----------------------------------------------------------------------------------------------------
def _caixa() -> Caixa:
    return Caixa(x=(-2.55, -0.88), y=(-7.44, 15.32), z=(-3.25, -1.00), nx=20, ny=300, nz=12)


def test_caixa_gera_os_oito_vertices_na_ordem_do_openfoam():
    v = _caixa().vertices()
    assert len(v) == 8
    assert v[0] == (-2.55, -7.44, -3.25) and v[6] == (-0.88, 15.32, -1.00)


def test_blockmesh_tem_blocos_fronteiras_e_expansao():
    t = dict_blockmesh(_caixa())
    assert "hex (0 1 2 3 4 5 6 7) (20 300 12) simpleGrading (1 1 1)" in t
    assert t.count("type ") == 6                        # seis fronteiras
    assert "convertToMeters 1" in t
    assert t.count("(") == t.count(")")                 # parênteses balanceados


def test_blockmesh_nomeia_as_fronteiras_pedidas():
    c = Caixa(x=(0, 1), y=(0, 2), z=(0, 3), nx=2, ny=4, nz=6,
              fronteiras={"ymin": ("entrada", "patch"), "zmin": ("fundo", "wall")})
    t = dict_blockmesh(c)
    assert "entrada" in t and "fundo" in t and "type wall" in t


def test_caixa_recusa_extensao_invalida_e_celulas_negativas():
    with pytest.raises(ValueError):
        dict_blockmesh(Caixa(x=(1, 0), y=(0, 1), z=(0, 1), nx=1, ny=1, nz=1))
    with pytest.raises(ValueError):
        dict_blockmesh(Caixa(x=(0, 1), y=(0, 1), z=(0, 1), nx=0, ny=1, nz=1))
    with pytest.raises(ValueError):
        dict_blockmesh(Caixa(x=(0, 1), y=(0, 1), z=(0, 1), nx=1, ny=1, nz=1, fronteiras={"w": "parede"}))


def test_caixa_conta_celulas_e_volume():
    c = Caixa(x=(0, 1), y=(0, 2), z=(0, 3), nx=2, ny=4, nz=6)
    assert c.celulas() == 48 and c.volumes() == pytest.approx(6.0)


# --- snappy --------------------------------------------------------------------------------------------------------
def _snappy() -> SnappyConfig:
    return SnappyConfig(
        geometrias=[Geometria("canal", "canal.stl", nivel=(2, 3))],
        refinos=[Refino("jato", "box", minimo=(-2.6, -7.5, -2.4), maximo=(-0.8, -2.0, -1.0), nivel=4),
                 Refino("longe", "sphere", centro=(0, 0, 0), raio=1.0, nivel=1, modo="outside")],
        camadas=3, ponto_dentro=(-2.1, 0.0, -2.0))


def test_snappy_escreve_as_secoes_obrigatorias():
    t = _snappy().dict_texto()
    for secao in ("castellatedMeshControls", "snapControls", "addLayersControls", "meshQualityControls"):
        assert secao in t
    assert "castellatedMesh true;" in t and "addLayers true;" in t
    assert "locationInMesh (-2.1 0 -2)" in t


def test_snappy_leva_os_niveis_e_as_formas():
    t = _snappy().dict_texto()
    assert "level (2 3)" in t                     # superfície
    assert "levels ((1e15 4))" in t               # região por caixa, nível absoluto
    assert "searchableSphere" in t and "radius 1" in t
    assert "nSurfaceLayers 3;" in t


def test_snappy_sem_geometria_falha():
    with pytest.raises(ValueError):
        SnappyConfig().dict_texto()


def test_snappy_recusa_nome_repetido_e_nivel_invertido():
    with pytest.raises(ValueError):
        SnappyConfig(geometrias=[Geometria("a", "a.stl"), Geometria("a", "b.stl")]).dict_texto()
    with pytest.raises(ValueError):
        SnappyConfig(geometrias=[Geometria("a", "a.stl", nivel=(3, 2))]).dict_texto()


def test_snappy_recusa_caixa_invertida():
    with pytest.raises(ValueError):
        SnappyConfig(geometrias=[Geometria("a", "a.stl")],
                     refinos=[Refino("r", "box", minimo=(1, 0, 0), maximo=(0, 1, 1))]).dict_texto()


# --- estudo de refino ----------------------------------------------------------------------------------------------
def _caso(tmp_path):
    caso = tmp_path / "caso"
    (caso / "system").mkdir(parents=True, exist_ok=True)
    (caso / "system" / "snappyHexMeshDict").write_text(
        "castellatedMeshControls\n{\n    refinementSurfaces\n    {\n        canal\n        {\n"
        "            level (2 3);\n        }\n    }\n    refinementRegions\n    {\n        jato\n        {\n"
        "            mode inside;\n            levels ((1e15 3));\n        }\n    }\n}\n")
    return caso


def test_estudo_de_refino_soma_os_niveis_em_cada_copia(tmp_path):
    plano = estudo_de_refino(_caso(tmp_path), niveis=(0, 1, 2), destino=tmp_path / "out")
    assert len(plano["casos"]) == 3
    assert plano["razoes"] == [2.0, 2.0]
    textos = [open(c["dict"]).read() for c in plano["casos"]]
    assert "level (2 3)" in textos[0] and "level (3 4)" in textos[1] and "level (4 5)" in textos[2]
    assert "levels ((1e15 3))" in textos[0] and "levels ((1e15 5))" in textos[2]
    assert plano["comandos"][0] == "blockMesh" and "não geradas" in plano["aviso"]


def test_estudo_de_refino_exige_tres_niveis_crescentes(tmp_path):
    c = _caso(tmp_path)
    with pytest.raises(ValueError):
        estudo_de_refino(c, niveis=(0, 1))
    with pytest.raises(ValueError):
        estudo_de_refino(c, niveis=(2, 1, 0))
    with pytest.raises(FileNotFoundError):
        estudo_de_refino(tmp_path / "nao_existe")


def test_nivel_para_resolver_liga_o_criterio_ao_dicionario():
    assert nivel_para_resolver(0.08, 0.008) == 4          # 0,08 / 2^3 = 0,01; 2^4 = 0,005 ≤ 0,008
    assert nivel_para_resolver(0.08, 0.08) == 0
    assert nivel_para_resolver(0.08, 0.2) == 0
    with pytest.raises(ValueError):
        nivel_para_resolver(0.0, 0.1)


# --- validação contra o OpenFOAM de verdade (pulado se não houver instalação) ---------------------------------------
def _caso_foam(tmp_path, dict_txt: str, nome="blockMeshDict"):
    caso = tmp_path / "caso"
    (caso / "system").mkdir(parents=True, exist_ok=True)
    (caso / "constant").mkdir(exist_ok=True)
    (caso / "system" / "controlDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "application blockMesh;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\n"
        "deltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\n")
    (caso / "system" / nome).write_text(dict_txt)
    (caso / "system" / "fvSchemes").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\n"
        "ddtSchemes { default steadyState; }\ngradSchemes { default Gauss linear; }\n"
        "divSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\n"
        "interpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n")
    (caso / "system" / "fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
        "solvers { p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0; } }\n")
    return caso


def _foam(caso, cmd):
    import subprocess

    from pinneapple_simulation.meshing import bashrc_padrao
    rc = bashrc_padrao()
    pre = f'source "{rc}" >/dev/null 2>&1; ' if rc else ""
    return subprocess.run(["bash", "-c", f"{pre}cd {caso} && {cmd}"], capture_output=True, text=True, check=False)


@pytest.mark.skipif(not tem("blockMesh"), reason="OpenFOAM não instalado nesta máquina")
def test_blockmesh_dict_e_aceito_pelo_openfoam(tmp_path):
    """O dicionário gerado é lido e a malha sai com as fronteiras nomeadas."""
    c = Caixa(x=(0, 1), y=(0, 2), z=(0, 0.5), nx=10, ny=20, nz=5,
              fronteiras={"ymin": ("entrada", "patch"), "ymax": ("saida", "patch")})
    caso = _caso_foam(tmp_path, dict_blockmesh(c))
    r = _foam(caso, "blockMesh")
    assert r.returncode == 0, r.stdout[-800:]
    assert "End" in r.stdout
    assert "name: entrada" in r.stdout and "name: saida" in r.stdout
    assert (caso / "constant" / "polyMesh" / "points").exists()


@pytest.mark.skipif(not tem("blockMesh"), reason="OpenFOAM não instalado nesta máquina")
def test_snappy_dict_e_lido_pelo_openfoam(tmp_path):
    """Sintaxe válida: o leitor do OpenFOAM abre o dicionário e devolve a entrada esperada."""
    caso = _caso_foam(tmp_path, _snappy().dict_texto(), "snappyHexMeshDict")
    r = _foam(caso, "foamDictionary system/snappyHexMeshDict -entry castellatedMeshControls/refinementSurfaces")
    assert r.returncode == 0, r.stdout[-500:]
    assert "canal" in r.stdout and "level" in r.stdout
    r2 = _foam(caso, "foamDictionary system/snappyHexMeshDict -entry castellatedMeshControls/locationInMesh")
    # o foamDictionary reimprime o vetor com espaços dentro dos parênteses: "( -2.1 0 -2 )"
    assert r2.returncode == 0 and "(-2.1 0 -2)" in r2.stdout.replace("( ", "(").replace(" )", ")")


# --- refino local (topoSet + refineMesh) ----------------------------------------------------------------------------
def test_refino_caixa_recusa_o_que_nao_e_caixa():
    with pytest.raises(ValueError):
        RefinoCaixa("x", (1, 0, 0), (0, 1, 1)).validar()
    with pytest.raises(ValueError):
        RefinoCaixa("x", (0, 0, 0), (1, 1, 1), nivel=-1).validar()
    with pytest.raises(ValueError):
        RefinoCaixa("nome com espaço", (0, 0, 0), (1, 1, 1)).validar()


def test_toposet_poe_todas_as_caixas_no_mesmo_conjunto():
    t = dict_toposet(RefinoCaixa("a", (0, 0, 0), (1, 1, 1)), RefinoCaixa("b", (2, 2, 2), (3, 3, 3)))
    assert t.count("boxToCell") == 2 and t.count("action  add") == 1
    assert "box     (0 0 0) (1 1 1);" in t and "box     (2 2 2) (3 3 3);" in t
    assert t.count("(") == t.count(")")


def test_refinemesh_e_isotropico_por_padrao():
    t = dict_refinemesh()
    assert "set             refino;" in t          # a partir do v2506 o nome do conjunto vai no dicionário
    assert t.count("    tan1") >= 2 and "    normal" in t and "useHexTopology  true" in t
    assert "directions\n(\n    tan1\n    tan2\n    normal\n);" in t
    with pytest.raises(ValueError):
        dict_refinemesh(direcoes=(2, 0, 0))


def _caso_com_malha(tmp_path):
    """Caso mínimo com malha de 2×2×2 células, construída pelo próprio blockMesh."""
    caso = _caso_foam(tmp_path, dict_blockmesh(Caixa(x=(0, 1), y=(0, 1), z=(0, 1), nx=2, ny=2, nz=2)))
    r = _foam(caso, "blockMesh")
    assert r.returncode == 0, r.stdout[-500:]
    return caso


def _celulas(caso) -> int:
    """O número de células que o próprio OpenFOAM conta no checkMesh."""
    saida = _foam(caso, "checkMesh -noZero").stdout
    return int([ln for ln in saida.splitlines() if "cells:" in ln][0].split(":")[1])


@pytest.mark.skipif(not tem("refineMesh"), reason="OpenFOAM não instalado nesta máquina")
def test_aplicar_refino_divide_as_celulas_da_caixa(tmp_path):
    """Integração: duas passadas de refineMesh numa caixa central, conferidas no polyMesh resultante."""
    caso = _caso_com_malha(tmp_path)
    antes = _celulas(caso)
    r = aplicar_refino(caso, RefinoCaixa("centro", (0.2, 0.2, 0.2), (0.8, 0.8, 0.8), nivel=2))
    assert r["ok"], open(r["log"]).read()[-800:]
    assert _celulas(caso) > antes


# --- o critério antes do nível: "N células ao longo de d" -----------------------------------------------------------
def test_requisito_refino_traduz_a_folga_de_4_mm_em_nivel_e_caixa():
    """O caso da cortina: folga de 4 mm e célula de fundo de 2 mm dão 2 células; o requisito de 6 pede nível 2."""
    cortina = RequisitoRefino("cortina", dimensao=0.004, centro=(0.0, 0.0, -2.0))
    assert cortina.nivel(0.002) == 2                     # 2 mm / 2^2 = 0,5 mm -> 8 células na folga
    assert cortina.celulas(0.002) == pytest.approx(8.0)
    assert cortina.celulas(0.002) >= cortina.celulas_minimas
    assert CELULAS_MINIMAS_POR_RECURSO == cortina.celulas_minimas

    r = cortina.refino(0.002)
    assert isinstance(r, Refino) and r.forma == "box" and r.nivel == 2 and r.modo == "inside"
    assert r.minimo == pytest.approx((-0.008, -0.008, -2.008))          # meia_caixa padrão: 2·d = 8 mm
    assert r.maximo == pytest.approx((0.008, 0.008, -1.992))
    assert r.minimo[0] < -0.0 < r.maximo[0]                              # a caixa contém o centro

    v = cortina.verificar(0.002)
    assert v["ok"] and v["delta_x"] == pytest.approx(0.0005) and v["nivel"] == 2


def test_requisito_refino_com_a_caixa_do_proprio_caso():
    """A caixa anisotrópica do fundo entra pelo maior espaçamento — o critério é conservador, não otimista."""
    caixa = Caixa(x=(0, 0.02), y=(0, 0.02), z=(0, 0.008), nx=10, ny=10, nz=2)      # 2 mm, 2 mm e 4 mm
    furo = RequisitoRefino("furo", dimensao=0.004, celulas_minimas=3)              # 4 mm / 3 = 1,33 mm
    assert furo.nivel(caixa) == 2 and furo.celulas(caixa) == pytest.approx(4.0)    # manda o lado de 4 mm
    assert furo.nivel(0.002) == 1 and furo.celulas(0.002) == pytest.approx(4.0)    # com o fundo de 2 mm, um nível
    assert RequisitoRefino("x", 0.004, meia_caixa=0.01).refino(0.002).maximo == pytest.approx((0.01, 0.01, 0.01))


def test_requisito_refino_recusa_o_que_nao_descreve_um_recurso():
    for ruim in (RequisitoRefino("x", 0.0), RequisitoRefino("x", -0.004), RequisitoRefino("x", 0.004, celulas_minimas=0),
                 RequisitoRefino("x", 0.004, meia_caixa=0.0), RequisitoRefino("x", 0.004, modo="dentro")):
        with pytest.raises(ValueError):
            ruim.refino(0.002)
    with pytest.raises(ValueError):
        RequisitoRefino("x", 0.004).refino(0.0)           # sem célula de fundo não há nível


# --- a tampa de um bocal: o tamanho que a malha não resolve é recusado ----------------------------------------------
def test_bocal_conta_as_celulas_no_diametro_e_o_tamanho_maximo():
    """Os números do caso da válvula: 20 mm de bocal contra 3,5 mm de fundo dão 5,71 células — abaixo do mínimo."""
    entrada = Bocal("entrada", raio=0.010)
    assert entrada.diametro == pytest.approx(0.020)
    assert entrada.celulas(0.0035) == pytest.approx(5.714, abs=1e-3)
    assert entrada.celulas(0.0025) == pytest.approx(8.0)                  # o --rapido de 2,5 mm passa
    assert entrada.celulas(0.0025) >= CELULAS_MINIMAS_POR_RECURSO
    assert entrada.delta_x_maximo() == pytest.approx(0.020 / 6)
    assert entrada.nivel_necessario(0.0035) == 1                          # um nível de superfície já resolve
    assert Bocal("entrada", 0.010, nivel=1).celulas(0.0035) == pytest.approx(11.428, abs=1e-3)


def test_validar_bocais_recusa_a_celula_de_fundo_que_nao_resolve_a_tampa():
    """O erro nomeia o raio do bocal e a célula de fundo, e diz o que fazer — antes de qualquer blockMesh."""
    with pytest.raises(ValueError) as e:
        validar_bocais(0.0035, [Bocal("entrada", raio=0.010)])
    texto = str(e.value)
    assert "entrada" in texto and "raio 10 mm" in texto and "célula de fundo 3.5 mm" in texto
    assert "const/polyMesh/boundary" in texto.replace("constant/polyMesh/boundary", "const/polyMesh/boundary")
    assert "nível 1" in texto                                             # o que fazer: refino de superfície

    # o mesmo tamanho de fundo passa quando a tampa tem um nível de superfície
    assert validar_bocais(0.0035, [Bocal("entrada", raio=0.010, nivel=1)])["ok"]
    assert validar_bocais(0.0025, [Bocal("entrada", raio=0.010)])["ok"]
    resumo = validar_bocais(0.0025, [Bocal("entrada", raio=0.010)])
    assert resumo["bocais"][0]["celulas_no_diametro"] == pytest.approx(8.0)


def test_validar_bocais_recusa_raio_e_celula_invalidos():
    with pytest.raises(ValueError):
        Bocal("b", 0.0).validar()
    with pytest.raises(ValueError):
        Bocal("b", 0.01, nivel=-1).validar()
    with pytest.raises(ValueError):
        validar_bocais(0.0, [Bocal("b", 0.01)])


def test_snappy_recusa_o_dicionario_que_perderia_o_patch_do_bocal(tmp_path):
    """O dicionário (o mesher) recusa; um bocal declarado sem o tamanho do fundo também não passa em silêncio."""
    cfg = SnappyConfig(geometrias=[Geometria("a", "a.stl")], delta_x_fundo=0.0035, bocais=[Bocal("entrada", 0.010)])
    with pytest.raises(ValueError, match="raio 10 mm"):
        cfg.dict_texto()
    with pytest.raises(ValueError, match="delta_x_fundo"):
        SnappyConfig(geometrias=[Geometria("a", "a.stl")], bocais=[Bocal("entrada", 0.010)]).dict_texto()
    # aceito com o refino de superfície na tampa, e o dicionário sai igual ao de antes do guarda
    ok = SnappyConfig(geometrias=[Geometria("a", "a.stl")], delta_x_fundo=0.0035,
                      bocais=[Bocal("entrada", 0.010, nivel=1)])
    assert "refinementSurfaces" in ok.dict_texto() and "bocal" not in ok.dict_texto()


    assert ok.dict_texto() == SnappyConfig(geometrias=[Geometria("a", "a.stl")]).dict_texto()   # só guarda, não muda


# --- as duas coisas medidas numa malha de verdade -------------------------------------------------------------------
_DOMINIO = 0.020                                                    # cubo de 20 mm
_PLACA = {"x": (0.004, 0.016), "y": (0.004, 0.016), "z": (0.008, 0.010)}
_FURO = {"centro": (0.010, 0.010), "raio": 0.002}                   # a folga fina: 4 mm de diâmetro
_BOCAL = {"centro": (0.010, 0.010), "raio": 0.0015, "z": (0.0125, 0.0145)}   # 3 mm, dentro de uma célula de 4 mm
# 1 mm de diâmetro, fora do centro da célula de fundo de 4 mm: o snappy nem vê a tampa (é a falha que o guarda evita)
_BOCAL_MIUDO = {"centro": (0.009, 0.009), "raio": 0.0005, "z": (0.0128, 0.0136)}


def _tri(V, F, a, b, c, referencia):
    """Um triângulo do STL com a normal virada para o lado de ``referencia`` (o snappy quer normais para fora)."""
    import numpy as np

    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    if float(np.dot(np.cross(b - a, c - a), np.asarray(referencia, float))) < 0:
        b, c = c, b
    i = len(V)
    V.extend([a, b, c])
    F.append((i, i + 1, i + 2))


def _stl_placa_com_furo(n=48) -> bytes:
    """STL de uma placa com um furo passante — a folga fina do caso, sem precisar de CAD."""
    import numpy as np

    from pinneapple_design.geometry_library.exporters import stl_bytes

    (ax, bx), (ay, by), (z0, z1) = _PLACA["x"], _PLACA["y"], _PLACA["z"]
    (cx, cy), r = _FURO["centro"], _FURO["raio"]
    V, F = [], []
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dx, dy = np.cos(th), np.sin(th)
    t = np.minimum(np.where(dx > 0, (bx - cx) / np.where(dx == 0, 1, dx), (ax - cx) / np.where(dx == 0, -1, dx)),
                   np.where(dy > 0, (by - cy) / np.where(dy == 0, 1, dy), (ay - cy) / np.where(dy == 0, -1, dy)))
    c0 = np.column_stack([cx + r * dx, cy + r * dy, np.full(n, z0)])
    c1 = np.column_stack([cx + r * dx, cy + r * dy, np.full(n, z1)])
    b0 = np.column_stack([cx + t * dx, cy + t * dy, np.full(n, z0)])
    b1 = np.column_stack([cx + t * dx, cy + t * dy, np.full(n, z1)])
    j = np.roll(np.arange(n), -1)
    for k in range(n):
        _tri(V, F, c1[k], b1[k], b1[j[k]], (0, 0, 1))                  # topo (anular)
        _tri(V, F, c1[k], b1[j[k]], c1[j[k]], (0, 0, 1))
        _tri(V, F, c0[k], b0[k], b0[j[k]], (0, 0, -1))                 # fundo (anular)
        _tri(V, F, c0[k], b0[j[k]], c0[j[k]], (0, 0, -1))
        _tri(V, F, c0[k], c1[k], c1[j[k]], (-dx[k], -dy[k], 0.0))      # parede do furo (normal para dentro)
        _tri(V, F, c0[k], c1[j[k]], c0[j[k]], (-dx[k], -dy[k], 0.0))
    cantos = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
    for (xa, ya), (xb, yb) in zip(cantos, cantos[1:] + cantos[:1], strict=True):
        ref = (yb - ya, -(xb - xa), 0.0)                               # normal exterior da parede
        _tri(V, F, (xa, ya, z0), (xb, yb, z0), (xb, yb, z1), ref)
        _tri(V, F, (xa, ya, z0), (xb, yb, z1), (xa, ya, z1), ref)
    return stl_bytes(np.asarray(V, float), np.asarray(F, int), "placa com furo passante")


def _stl_cilindro(bocal=_BOCAL, n=32) -> bytes:
    """STL de um cilindro sólido e fechado: o bocal, cuja tampa precisa continuar sendo patch."""
    import numpy as np

    from pinneapple_design.geometry_library.exporters import stl_bytes

    (cx, cy), r, (z0, z1) = bocal["centro"], bocal["raio"], bocal["z"]
    V, F = [], []
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dx, dy = np.cos(th), np.sin(th)
    c0 = np.column_stack([cx + r * dx, cy + r * dy, np.full(n, z0)])
    c1 = np.column_stack([cx + r * dx, cy + r * dy, np.full(n, z1)])
    c0m, c1m = np.array([cx, cy, z0]), np.array([cx, cy, z1])
    j = np.roll(np.arange(n), -1)
    for k in range(n):
        _tri(V, F, c1m, c1[k], c1[j[k]], (0, 0, 1))
        _tri(V, F, c0m, c0[k], c0[j[k]], (0, 0, -1))
        _tri(V, F, c0[k], c1[k], c1[j[k]], (dx[k], dy[k], 0.0))
        _tri(V, F, c0[k], c1[j[k]], c0[j[k]], (dx[k], dy[k], 0.0))
    return stl_bytes(np.asarray(V, float), np.asarray(F, int), "bocal")


def _caso_cfd(tmp_path, nx, superficies, refinos=(), bocais=(), delta_x_fundo=None):
    """Caso mínimo num cubo de 20 mm: ``superficies`` é ``[(nome, STL, nível)]``, e o dicionário sai do mesher.

    O ``snappyHexMeshDict`` é escrito aqui, então um guarda que recuse (``bocais``) para o caso antes de existir malha.
    """
    caso = _caso_foam(tmp_path, dict_blockmesh(Caixa(x=(0, _DOMINIO), y=(0, _DOMINIO), z=(0, _DOMINIO),
                                                    nx=nx, ny=nx, nz=nx)))
    (caso / "0").mkdir()
    tri = caso / "constant" / "triSurface"
    tri.mkdir(parents=True)
    for nome, dados, _ in superficies:
        (tri / f"{nome}.stl").write_bytes(dados)
    cfg = SnappyConfig(geometrias=[Geometria(nome, f"{nome}.stl", nivel=nivel) for nome, _, nivel in superficies],
                       refinos=list(refinos), camadas=0, ponto_dentro=(0.010, 0.010, 0.004),
                       bocais=list(bocais), delta_x_fundo=delta_x_fundo)
    (caso / "system" / "snappyHexMeshDict").write_text(cfg.dict_texto())
    return caso


def _roda_malha(caso):
    """blockMesh, snappyHexMesh e a escrita dos centros de célula (o campo C, escrito pelo próprio OpenFOAM)."""
    for cmd in ("blockMesh", "snappyHexMesh -overwrite", "postProcess -func writeCellCentres -time 0"):
        r = _foam(caso, cmd)
        assert r.returncode == 0, f"{cmd}: {r.stdout[-1500:]}"


def _malha(caso):
    """Centros de célula e nomes dos patches do ``polyMesh`` que o OpenFOAM acabou de escrever."""
    from pathlib import Path

    import numpy as np

    from pinneapple_check.fields import load_openfoam

    fd = load_openfoam(Path(caso), time="0", only=["C"])
    return np.asarray(fd.fields["C"], float), [p["name"] for p in fd.patches]


def _celulas_na_folga(centros, y, z, cx, raio, n=161):
    """Quantas células a linha pelo meio da folga atravessa — é o que "N células na folga" quer dizer."""
    import numpy as np

    from pinneapple_analysis.validation.mesh_adequacy import resolucao_da_linha

    t = np.linspace(-0.9 * raio, 0.9 * raio, n)
    P = np.column_stack([cx + t, np.full_like(t, y), np.full_like(t, z)])
    return resolucao_da_linha(centros, P)["celulas_unicas"]


@pytest.mark.skipif(not tem("snappyHexMesh"), reason="OpenFOAM não instalado nesta máquina")
def test_refino_local_poe_seis_celulas_na_folga(tmp_path):
    """Medido na malha: a folga de 4 mm fica com 2 células no fundo e 8 com o requisito de 6."""
    dx = _DOMINIO / 10                                                 # 2 mm de célula de fundo
    (cx, cy), r = _FURO["centro"], _FURO["raio"]
    z_meio = 0.5 * sum(_PLACA["z"])
    folga = RequisitoRefino("folga", dimensao=2 * r, centro=(cx, cy, z_meio), meia_caixa=0.005)
    ref = folga.refino(dx)
    assert ref.nivel == 2 and folga.celulas(dx) == pytest.approx(8.0)

    caso_fundo = _caso_cfd(tmp_path / "fundo", nx=10, superficies=[("placa", _stl_placa_com_furo(), (0, 0))])
    _roda_malha(caso_fundo)
    centros, patches = _malha(caso_fundo)
    na_fundo = _celulas_na_folga(centros, cy, z_meio, cx, r)
    assert "placa" in patches and na_fundo < folga.celulas_minimas

    caso_refinado = _caso_cfd(tmp_path / "refinado", nx=10, superficies=[("placa", _stl_placa_com_furo(), (0, 0))],
                              refinos=[ref])
    _roda_malha(caso_refinado)
    centros_ref, _ = _malha(caso_refinado)
    na_refinada = _celulas_na_folga(centros_ref, cy, z_meio, cx, r)

    assert na_refinada >= folga.celulas_minimas, (
        f"{na_refinada} células na folga refinada (nível {ref.nivel}); o requisito é {folga.celulas_minimas:.0f}")
    assert na_refinada > na_fundo, f"fundo {na_fundo}, refinado {na_refinada}"
    assert len(centros_ref) > len(centros)                             # refinar custou células


@pytest.mark.skipif(not tem("snappyHexMesh"), reason="OpenFOAM não instalado nesta máquina")
def test_bocal_pequeno_perde_o_patch_e_o_guarda_recusa_antes_do_blockmesh(tmp_path):
    """Uma tampa de 1 mm dentro da célula de fundo de 4 mm não vira patch; o guarda recusa isso antes de rodar."""
    dx = _DOMINIO / 5                                                  # 4 mm de célula de fundo
    raio = _BOCAL["raio"]                                              # 3 mm de diâmetro: 0,75 célula

    # 1) o mesher recusa antes de escrever malha nenhuma
    with pytest.raises(ValueError, match=r"bocal 'bocal'.*raio 1\.5 mm.*4 mm"):
        _caso_cfd(tmp_path / "recusado", nx=5, superficies=[("bocal", _stl_cilindro(), (0, 0))],
                  bocais=[Bocal("bocal", raio)], delta_x_fundo=dx)
    assert not (tmp_path / "recusado" / "caso" / "constant" / "polyMesh").exists()

    # 2) sem declarar o bocal (sem guarda) o snappy roda e o patch some — é o que o guarda evita
    caso = _caso_cfd(tmp_path / "sem_guarda", nx=5, superficies=[("bocal", _stl_cilindro(_BOCAL_MIUDO), (0, 0))])
    _roda_malha(caso)
    _, patches = _malha(caso)
    assert "bocal" not in patches, f"patches: {patches}"
    assert "zmin_parede" in patches                                    # a malha saiu, só perdeu o bocal

    # 3) o mesmo tamanho de fundo, com o refino de superfície na tampa, é aceito e o patch existe
    assert validar_bocais(dx, [Bocal("bocal", raio, nivel=3)])["ok"]   # 6 células no diâmetro
    caso_ok = _caso_cfd(tmp_path / "com_guarda", nx=5, superficies=[("bocal", _stl_cilindro(), (3, 3))],
                        bocais=[Bocal("bocal", raio, nivel=3)], delta_x_fundo=dx)
    _roda_malha(caso_ok)
    _, patches_ok = _malha(caso_ok)
    assert "bocal" in patches_ok, f"patches: {patches_ok}"
