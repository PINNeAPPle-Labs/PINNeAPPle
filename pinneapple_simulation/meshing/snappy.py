"""``snappyHexMeshDict`` a partir de superfícies STL e regiões de refino.

É o caminho padrão do OpenFOAM para malha em volta de geometria: um fundo hexaédrico (``blockMesh``), o refinamento
"castellated" conforme as superfícies, o encaixe nos contornos (snap) e as camadas de parede. Este módulo monta o
dicionário a partir de uma lista de :class:`Geometria` e de :class:`Refino`, com validação antes de escrever.

    from pinneapple_simulation.meshing import Geometria, Refino, SnappyConfig
    cfg = SnappyConfig(
        geometrias=[Geometria("canal", "canal.stl", nivel=(2, 3))],
        refinos=[Refino("jato", "box", minimo=(-2.6, -7.5, -2.4), maximo=(-0.8, -2.0, -1.0), nivel=3)],
        camadas=3, ponto_dentro=(-2.1, 0.0, -2.0))
    (caso / "system" / "snappyHexMeshDict").write_text(cfg.dict_texto())

O nível de refino é o do OpenFOAM: cada nível divide a célula pela metade em cada direção, então a célula final é
``Δx_fundo / 2^nivel``. Quem decide o nível é o critério de resolução — ``mesh_adequacy.resolver_jato`` diz quantas
células o jato precisa por diâmetro — e não o tamanho da máquina.

Duas coisas que o dicionário sozinho não garante, e que este módulo resolve pelo critério:

- **a folga fina** (a cortina de uma sede, um furo, um jato): em vez de escolher o nível à mão, diz-se o requisito —
  ":class:`RequisitoRefino`, N células ao longo de d" — e ``.refino(Δx_fundo)`` devolve o nível e a caixa que entregam
  isso (:class:`Refino`, pronto para ``refinos=``);
- **a tampa de um bocal** (entrada/saída circular): se o diâmetro couber em poucas células do fundo, o
  ``snappyHexMesh`` não gera faces para ela e o patch **desaparece** de ``constant/polyMesh/boundary`` — uma malha com
  patch faltando está errada, não apenas grossa. :class:`Bocal` + ``bocais=``/``delta_x_fundo=`` fazem o dicionário
  recusar esse tamanho antes de qualquer ``blockMesh``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .blockmesh import Caixa

__all__ = ["Geometria", "Refino", "SnappyConfig", "RequisitoRefino", "Bocal", "validar_bocais", "nivel_para_resolver"]

_CAB = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      snappyHexMeshDict;
}}
"""

# Abaixo disto a tampa de um bocal cai em células demais poucas e o patch some (ver ``validar_bocais``): é o mesmo
# número que ``RequisitoRefino`` usa para a folga fina, e é o que dá >= 6 células na cortina de 4 mm do caso da válvula.
CELULAS_MINIMAS_POR_RECURSO = 6.0


def nivel_para_resolver(delta_x_fundo: float, delta_x_alvo: float) -> int:
    """Quantos níveis de refino (cada um divide a célula por 2) para ir de ``delta_x_fundo`` a ``delta_x_alvo``.

    É a ponte entre o critério de engenharia e o dicionário: se o jato precisa de ``Δx ≤ d/10``, este é o nível que
    entrega isso a partir do fundo que se tem.
    """
    if delta_x_fundo <= 0 or delta_x_alvo <= 0:
        raise ValueError("tamanhos de célula precisam ser positivos")
    if delta_x_alvo >= delta_x_fundo:
        return 0
    n = 0
    while delta_x_fundo / 2 ** n > delta_x_alvo:
        n += 1
    return n


def _delta_x_do_fundo(delta_x_fundo) -> float:
    """O espaçamento do fundo como número: aceita metros ou uma :class:`Caixa` (o maior dos três espaçamentos)."""
    if isinstance(delta_x_fundo, Caixa):
        dx = max(delta_x_fundo.tamanho_celula())
    else:
        dx = float(delta_x_fundo)
    if not dx > 0:
        raise ValueError(f"célula de fundo precisa ser positiva; recebi {dx}")
    return dx


@dataclass(frozen=True)
class RequisitoRefino:
    """O critério antes do nível: "pelo menos ``celulas_minimas`` células ao longo de ``dimensao``".

    O refino do snappy é isotrópico (cada nível divide a célula por 2 em todas as direções), então a célula dentro da
    caixa é ``Δx_fundo / 2^nivel`` e o número de células ao longo de ``dimensao`` é ``dimensao · 2^nivel / Δx_fundo``.
    ``nivel()`` acha o menor nível que atende; ``refino()`` devolve a :class:`Refino` (caixa + nível) que se passa em
    ``SnappyConfig(refinos=[...])``:

        cortina = RequisitoRefino("cortina", dimensao=0.004, centro=(0.0, 0.0, -2.0))   # 4 mm, >= 6 células
        cortina.nivel(0.002)            # 2  -> célula de 0,5 mm, 8 células na folga
        cfg = SnappyConfig(..., refinos=[cortina.refino(0.002)])

    ``meia_caixa`` é a meia-aresta da caixa em volta de ``centro`` (padrão: ``2·dimensao``); a caixa precisa conter o
    recurso inteiro, e o ``nCellsBetweenLevels`` do dicionário cuida da transição para o fundo. O critério conta só o
    refino da caixa: se a superfície também tiver nível próprio (``Geometria.nivel``), a malha sai mais fina que o
    previsto, nunca mais grossa.
    """

    nome: str
    dimensao: float
    celulas_minimas: float = CELULAS_MINIMAS_POR_RECURSO
    centro: tuple[float, float, float] = (0.0, 0.0, 0.0)
    meia_caixa: float | None = None          # None: 2·dimensao
    modo: str = "inside"

    def validar(self) -> None:
        if not self.nome:
            raise ValueError("requisito de refino precisa de nome")
        if not self.dimensao > 0:
            raise ValueError(f"{self.nome}: dimensão do recurso precisa ser positiva; recebi {self.dimensao}")
        if not self.celulas_minimas >= 1:
            raise ValueError(f"{self.nome}: células mínimas precisa ser ≥ 1; recebi {self.celulas_minimas}")
        meia = 2.0 * self.dimensao if self.meia_caixa is None else float(self.meia_caixa)
        if not meia > 0:
            raise ValueError(f"{self.nome}: meia_caixa precisa ser positiva; recebi {self.meia_caixa}")
        if self.modo not in ("inside", "outside"):
            raise ValueError(f"{self.nome}: modo {self.modo!r} não suportado (use 'inside' ou 'outside')")

    @property
    def delta_x_alvo(self) -> float:
        """A célula que o critério pede: ``dimensao / celulas_minimas``."""
        self.validar()
        return self.dimensao / self.celulas_minimas

    def nivel(self, delta_x_fundo) -> int:
        """O menor nível cuja célula resolve ``dimensao`` com ``celulas_minimas`` células."""
        return nivel_para_resolver(_delta_x_do_fundo(delta_x_fundo), self.delta_x_alvo)

    def celulas(self, delta_x_fundo) -> float:
        """Quantas células cabem em ``dimensao`` com o nível de :meth:`nivel` — o número que o critério mede."""
        return self.dimensao * 2 ** self.nivel(delta_x_fundo) / _delta_x_do_fundo(delta_x_fundo)

    def refino(self, delta_x_fundo) -> Refino:
        """A região de refino (caixa em volta de ``centro``, no nível calculado) pronta para ``refinos=``."""
        self.validar()
        meia = 2.0 * self.dimensao if self.meia_caixa is None else float(self.meia_caixa)
        c = self.centro
        return Refino(self.nome, "box", nivel=self.nivel(delta_x_fundo), modo=self.modo,
                      minimo=(c[0] - meia, c[1] - meia, c[2] - meia),
                      maximo=(c[0] + meia, c[1] + meia, c[2] + meia))

    def verificar(self, delta_x_fundo) -> dict:
        """O critério conferido: nível, célula resultante e se o requisito é atendido."""
        n = self.celulas(delta_x_fundo)
        dx = _delta_x_do_fundo(delta_x_fundo)
        return {"nome": self.nome, "dimensao": self.dimensao, "celulas_minimas": self.celulas_minimas,
                "delta_x_fundo": dx, "nivel": self.nivel(dx), "delta_x": dx / 2 ** self.nivel(dx),
                "celulas": n, "ok": n >= self.celulas_minimas}


@dataclass(frozen=True)
class Bocal:
    """Uma entrada/saída circular (o bocal e a tampa dele) que a malha tem de manter como patch.

    ``raio`` em metros e ``nivel`` é o refino de superfície aplicado à tampa (o ``Geometria.nivel`` daquela
    superfície): os dois juntos dizem quantas células do fundo cabem no diâmetro — ``2·raio·2^nivel / Δx_fundo``. Abaixo
    de ``celulas_minimas`` o ``snappyHexMesh`` gera poucas ou nenhuma face para a tampa e o patch desaparece de
    ``constant/polyMesh/boundary``; é o que :func:`validar_bocais` recusa.
    """

    nome: str
    raio: float
    nivel: int = 0

    def validar(self) -> None:
        if not self.nome:
            raise ValueError("bocal precisa de nome")
        if not self.raio > 0:
            raise ValueError(f"{self.nome}: raio do bocal precisa ser positivo; recebi {self.raio}")
        if int(self.nivel) < 0:
            raise ValueError(f"{self.nome}: nível do bocal não pode ser negativo")

    @property
    def diametro(self) -> float:
        self.validar()
        return 2.0 * self.raio

    def celulas(self, delta_x_fundo) -> float:
        """Quantas células de fundo cabem no diâmetro da tampa, já contando o refino de superfície."""
        self.validar()
        return self.diametro * 2 ** int(self.nivel) / _delta_x_do_fundo(delta_x_fundo)

    def delta_x_maximo(self, celulas_minimas: float = CELULAS_MINIMAS_POR_RECURSO) -> float:
        """A maior célula de fundo que ainda deixa ``celulas_minimas`` células no diâmetro."""
        self.validar()
        if not celulas_minimas > 0:
            raise ValueError("células mínimas precisa ser positiva")
        return self.diametro * 2 ** int(self.nivel) / celulas_minimas

    def nivel_necessario(self, delta_x_fundo, celulas_minimas: float = CELULAS_MINIMAS_POR_RECURSO) -> int:
        """O refino de superfície mínimo que faria este bocal caber na célula de fundo dada."""
        self.validar()
        necessario = celulas_minimas * _delta_x_do_fundo(delta_x_fundo) / self.diametro
        n = 0
        while 2.0 ** n < necessario:
            n += 1
        return n


def validar_bocais(delta_x_fundo, bocais, celulas_minimas: float = CELULAS_MINIMAS_POR_RECURSO) -> dict:
    """Recusa — antes de rodar o ``blockMesh`` — a célula de fundo que não resolve a tampa dos bocais.

    Uma tampa que cai dentro de poucas células do fundo não vira patch: o ``snappyHexMesh`` não gera faces para ela e
    o nome some de ``constant/polyMesh/boundary``, o que é uma malha errada (a condição de contorno não é aplicada em
    lugar nenhum), não uma malha grossa. A conta é ``2·raio·2^nivel / Δx_fundo ≥ celulas_minimas``, com o
    ``celulas_minimas`` padrão de :data:`CELULAS_MINIMAS_POR_RECURSO`.

    ``delta_x_fundo`` é um número (metros) ou uma :class:`~.blockmesh.Caixa` (usa o maior dos três espaçamentos, que é
    o conservador). Devolve ``{"ok", "delta_x", "celulas_minimas", "bocais": [...]}`` e levanta ``ValueError`` na
    primeira tampa que não cabe, dizendo o raio e a célula de fundo.
    """
    dx = _delta_x_do_fundo(delta_x_fundo)
    bocais = list(bocais)
    resumo = []
    for b in bocais:
        b.validar()
        n = b.celulas(dx)
        resumo.append({"nome": b.nome, "raio": b.raio, "nivel": int(b.nivel), "celulas_no_diametro": n,
                       "delta_x_maximo": b.delta_x_maximo(celulas_minimas), "ok": n >= celulas_minimas})
        if n < celulas_minimas:
            raise ValueError(
                f"malha grossa demais para o bocal {b.nome!r}: raio {1e3 * b.raio:g} mm (diâmetro "
                f"{1e3 * b.diametro:g} mm) contra célula de fundo {1e3 * dx:g} mm — o diâmetro cabe em {n:.2f} "
                f"células, abaixo do mínimo de {celulas_minimas:g}, e o snappyHexMesh não gera faces para uma tampa "
                f"que a malha não resolve: o patch some de constant/polyMesh/boundary. Use célula de fundo ≤ "
                f"{1e3 * b.delta_x_maximo(celulas_minimas):.4g} mm ou refino de superfície nível "
                f"{b.nivel_necessario(dx, celulas_minimas)} no bocal (está com {int(b.nivel)})")
    return {"ok": True, "delta_x": dx, "celulas_minimas": celulas_minimas, "bocais": resumo}


@dataclass(frozen=True)
class Geometria:
    """Uma superfície STL que o snappy vai refinar e encaixar.

    ``nivel`` é ``(mínimo, máximo)`` de refino na superfície; ``regiao`` permite usar só uma região do STL
    (arquivos multi-região).
    """

    nome: str
    arquivo: str
    nivel: tuple[int, int] = (2, 3)
    tipo_patch: str = "wall"
    regiao: str | None = None

    def validar(self) -> None:
        a, b = self.nivel
        if not (0 <= a <= b):
            raise ValueError(f"{self.nome}: nível precisa ser (mínimo ≤ máximo, ambos ≥ 0); recebi {self.nivel}")


@dataclass(frozen=True)
class Refino:
    """Região de refino: uma caixa ou esfera, dentro (``inside``) ou fora (``outside``) dela."""

    nome: str
    forma: str                      # "box" ou "sphere"
    nivel: int = 2
    modo: str = "inside"
    minimo: tuple[float, float, float] | None = None
    maximo: tuple[float, float, float] | None = None
    centro: tuple[float, float, float] | None = None
    raio: float | None = None
    distancia: float | None = None   # refino por distância à superfície, em metros

    def validar(self) -> None:
        if self.forma not in ("box", "sphere"):
            raise ValueError(f"{self.nome}: forma {self.forma!r} não suportada (use 'box' ou 'sphere')")
        if self.modo not in ("inside", "outside"):
            raise ValueError(f"{self.nome}: modo {self.modo!r} não suportado (use 'inside' ou 'outside')")
        if int(self.nivel) < 0:
            raise ValueError(f"{self.nome}: nível não pode ser negativo")
        if self.forma == "box" and (self.minimo is None or self.maximo is None):
            raise ValueError(f"{self.nome}: caixa precisa de minimo e maximo")
        if self.forma == "box" and any(b <= a for a, b in zip(self.minimo, self.maximo, strict=True)):
            raise ValueError(f"{self.nome}: maximo precisa ser maior que minimo em todas as direções")
        if self.forma == "sphere" and (self.centro is None or not self.raio or self.raio <= 0):
            raise ValueError(f"{self.nome}: esfera precisa de centro e raio positivo")


@dataclass(frozen=True)
class SnappyConfig:
    """O dicionário completo: superfícies, refinos, camadas e ponto que está dentro do domínio.

    ``bocais`` (com ``delta_x_fundo``, o espaçamento do fundo em metros) fazem o dicionário **recusar** uma célula de
    fundo que não resolve a tampa de uma entrada/saída — ver :func:`validar_bocais`. Declarar bocal sem o tamanho do
    fundo também é recusado: sem ele a conta não existe.
    """

    geometrias: list = field(default_factory=list)
    refinos: list = field(default_factory=list)
    bocais: list = field(default_factory=list)
    delta_x_fundo: float | None = None       # espaçamento do fundo (m); obrigatório quando há bocais
    camadas: int = 3
    expansao_camada: float = 1.2
    espessura_ultima_camada: float = 0.3
    espessura_minima: float = 0.1
    angulo_camada: float = 60.0
    ponto_dentro: tuple[float, float, float] = (0.0, 0.0, 0.0)
    n_celulas_entre_niveis: int = 2
    max_celulas_globais: int = 2_000_000
    max_celulas_locais: int = 1_000_000
    resolve_feature_angle: float = 30.0
    qualidade: dict = field(default_factory=lambda: {
        "maxNonOrtho": 65.0, "maxBoundarySkewness": 20.0, "maxInternalSkewness": 4.0, "maxConcave": 80.0,
        "minVol": 1e-13, "minTetQuality": 1e-30, "minArea": -1.0, "minTwist": 0.01, "minDeterminant": 0.001,
        "minFaceWeight": 0.02, "minVolRatio": 0.01, "minTriangleTwist": -1.0, "nSmoothScale": 4,
        "errorReduction": 0.75})

    def validar(self) -> None:
        if not self.geometrias:
            raise ValueError("snappy sem geometria não refina nada: informe ao menos uma Geometria")
        for g in self.geometrias:
            g.validar()
        for r in self.refinos:
            r.validar()
        if self.camadas < 0:
            raise ValueError("número de camadas não pode ser negativo")
        if self.camadas and not 0 < self.expansao_camada <= 2:
            raise ValueError("expansão de camada deve ficar em (0, 2]")
        nomes = [g.nome for g in self.geometrias] + [r.nome for r in self.refinos]
        if len(set(nomes)) != len(nomes):
            raise ValueError(f"nomes repetidos em geometrias/refinos: {nomes}")
        if self.bocais:
            if self.delta_x_fundo is None:
                raise ValueError(
                    f"{len(self.bocais)} bocal(is) declarado(s) sem delta_x_fundo: sem o espaçamento do fundo não há "
                    "como saber se a tampa cabe em células suficientes e o patch pode sumir em silêncio")
            validar_bocais(self.delta_x_fundo, self.bocais)

    def dict_texto(self) -> str:
        self.validar()
        L = [_CAB.format(), "castellatedMesh true;", "snap true;", f"addLayers {'true' if self.camadas else 'false'};\n",
             "geometry", "{"]
        for g in self.geometrias:
            L += [f"    {g.nome}.stl", "    {", "        type triSurfaceMesh;", f"        name {g.nome};",
                  "    }"]
        for r in self.refinos:
            L += [f"    {r.nome}", "    {",
                  "        type searchableBox;" if r.forma == "box" else "        type searchableSphere;",
                  *self._forma(r), "    }"]
        L += ["}\n", "castellatedMeshControls", "{",
              f"    maxLocalCells {self.max_celulas_locais};", f"    maxGlobalCells {self.max_celulas_globais};",
              "    minRefinementCells 10;", "    maxLoadUnbalance 0.10;",
              f"    nCellsBetweenLevels {self.n_celulas_entre_niveis};", "    features ();",
              "    refinementSurfaces", "    {"]
        for g in self.geometrias:
            L += [f"        {g.nome}", "        {", f"            level ({g.nivel[0]} {g.nivel[1]});",
                  "            patchInfo", "            {", f"                type {g.tipo_patch};", "            }",
                  "        }"]
        L += ["    }", f"    resolveFeatureAngle {self.resolve_feature_angle:g};", "    refinementRegions", "    {"]
        for r in self.refinos:
            alvo = f"((1e15 {r.nivel}))" if r.distancia is None else f"(({r.distancia} {r.nivel}))"
            L += [f"        {r.nome}", "        {", f"            mode {r.modo};", f"            levels {alvo};", "        }"]
        L += ["    }", f"    locationInMesh ({self.ponto_dentro[0]:g} {self.ponto_dentro[1]:g} "
                       f"{self.ponto_dentro[2]:g});", "    allowFreeStandingZoneFaces true;", "}\n",
              "snapControls", "{", "    nSmoothPatch 3;", "    tolerance 2.0;", "    nSolveIter 30;", "    nRelaxIter 5;",
              "    nFeatureSnapIter 10;", "    implicitFeatureSnap false;", "    explicitFeatureSnap true;",
              "    multiRegionFeatureSnap false;", "}\n"]
        L += ["addLayersControls", "{", "    relativeSizes true;", "    layers", "    {"]
        if self.camadas:
            L += ['        ".*"', "        {", f"            nSurfaceLayers {self.camadas};", "        }"]
        L += ["    }", f"    expansionRatio {self.expansao_camada:g};",
              f"    finalLayerThickness {self.espessura_ultima_camada:g};",
              f"    minThickness {self.espessura_minima:g};", "    nGrow 0;",
              f"    featureAngle {self.angulo_camada:g};", "    slipFeatureAngle 30;", "    nRelaxIter 3;",
              "    nSmoothSurfaceNormals 1;", "    nSmoothNormals 3;", "    nSmoothThickness 10;",
              "    maxFaceThicknessRatio 0.5;", "    maxThicknessToMedialRatio 0.3;", "    minMedialAxisAngle 90;",
              "    nBufferCellsNoExtrude 0;", "    nLayerIter 50;", "}\n",
              "meshQualityControls", "{"]
        L += [f"    {k} {v:g};" for k, v in self.qualidade.items()]
        L += ["}\n", "debug 0;", "mergeTolerance 1e-6;\n"]
        return "\n".join(L)

    @staticmethod
    def _forma(r: Refino) -> list[str]:
        if r.forma == "box":
            return [f"        min ({r.minimo[0]:g} {r.minimo[1]:g} {r.minimo[2]:g});",
                    f"        max ({r.maximo[0]:g} {r.maximo[1]:g} {r.maximo[2]:g});"]
        return [f"        centre ({r.centro[0]:g} {r.centro[1]:g} {r.centro[2]:g});", f"        radius {r.raio:g};"]
