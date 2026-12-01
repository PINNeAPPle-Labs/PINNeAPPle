"""O caso de reservatório: o campo que o OPM Flow escreveu no SPE10, e não uma forma que este repositório fecha.

É a segunda família do catálogo cuja referência é uma simulação que já rodou e cujo resultado se conhece — a outra é o
``pp_airfoil_rans``, sobre a campanha publicada de aerófilos. A diferença é que esta campanha é **nossa**: doze cenários
de SPE10 Model 1 (Tarbert + Upper Ness) rodados no OPM Flow 2026.04, com o deck, o sha-256 dele, o solver e o portão de
QA registrados no manifesto. Um cenário reprovou no QA (``gas-002``) e não está no dataset; os onze que estão
convergiram e são o que esta família treina.

O que o modelo aprende: pressão e as duas saturações em 400 das 2.000 células da fatia, para um cenário de injeção e um
instante — os 49 passos depois do inicial, porque o inicial é idêntico nos onze cenários e não diz nada sobre eles.

O que ele **não** aprende, e o cartão diz: a malha é a mesma nos onze cenários — a geometria não varia, e o que varia é
a realização de permeabilidade, que entra no campo inteira e chega ao modelo como três escalares (desvio, correlação,
escala global). Dois cenários com os mesmos três escalares têm campos diferentes, e essa diferença é o piso do erro
desta família. É a diferença de fundo em relação às outras sessenta: lá o campo é função da geometria que o modelo vê;
aqui, de um campo oculto que ele só vê resumido.

A fatia é anisotrópica (100 células de 7,62 m em x por 20 de 0,76 m em z), e o comprimento característico é a extensão
do modelo — então o raio de vizinhança menor (0,1) cobre seis colunas e todas as camadas. É a escolha que mantém,
dentro de um raio, os vizinhos que um escoamento em aquífero de fato acopla na horizontal; a alternativa (normalizar
pela espessura) deixaria o raio cobrindo um décimo de coluna e o modelo não veria nada na direção do fluxo.

    PINNEAPPLE_LPM_RESERVOIR=~/simr-data/outputs/dataset   # onde o dataset.npz da campanha está
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["ReservoirOpm", "DATA_ENV", "CHANNELS", "TARGET_POINTS", "dataset_root"]

#: onde o ``dataset.npz`` da campanha mora. A campanha roda fora do repositório (os artefatos pesados não entram nele),
#: então o caminho é configuração e não constante
DATA_ENV = "PINNEAPPLE_LPM_RESERVOIR"

#: quantas células o modelo vê. A fatia tem 2.000 células ativas e o custo das features locais cresce com o quadrado
#: disso: 400 é uma amostra regular que cobre as 100 colunas em quatro camadas
TARGET_POINTS = 400

#: os três canais que o extrator guardou, na ordem em que o campo os devolve
CHANNELS = ("pressure_mpa", "water_saturation", "gas_saturation")

#: o primeiro passo de relatório que vira projeto. O passo 0 é o estado inicial que o deck prescreve: medido no dataset,
#: ele é **idêntico nos onze cenários** (diferença máxima de 0 Pa, saturações todas nulas), então não diz nada sobre o
#: cenário — e, como o campo dele é quase uniforme, um erro relativo nele é dominado pelo próprio numerador. Fica fora,
#: e o cartão diz por quê
FIRST_STEP = 1

#: o que o manifesto da campanha registrou, copiado para a procedência do cartão: o deck, o sha-256 dele e o solver
SOURCE_DECK = "opm-data/spe10model1/SPE10_MODEL1_CP.DATA"
SOURCE_SHA256 = "a321465eeab18830c35d4f97eeb8d53ee3d84c203c7bce18bf4bc9239af929de"
SOLVER = "flow 2026.04"


def dataset_root() -> Path:
    """O diretório da campanha: ``$PINNEAPPLE_LPM_RESERVOIR`` ou ``~/simr-data/outputs/dataset``."""
    return Path(os.environ.get(DATA_ENV) or Path.home() / "simr-data" / "outputs" / "dataset")


_CACHE: dict[str, Any] = {}


def _json_field(data: Any, key: str) -> Any:
    """One of the dataset's metadata fields: the extractor stored them as JSON text inside a 0-d array."""
    value = data[key]
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _load() -> dict[str, Any]:
    """O dataset da campanha, lido uma vez: 11 cenários x 50 passos de relatório x 2.000 células x 3 canais."""
    root = dataset_root()
    key = str(root)
    if key in _CACHE:
        return _CACHE[key]
    path = root / "dataset.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: o dataset da campanha de reservatório não está aí "
                                f"(aponte {DATA_ENV} para o diretório que tem dataset.npz)")
    data = np.load(path, allow_pickle=True)
    coordinates = np.asarray(data["coordinates"], dtype=float)
    # a fatia é 2-D (x, z) com y constante: ordenar por x e depois por z e andar de ``stride`` em ``stride`` deixa uma
    # amostra regular que cobre o domínio inteiro — amostrar os primeiros 400 devolveria um canto
    order = np.lexsort((coordinates[:, 2], coordinates[:, 0]))
    stride = max(1, round(len(order) / TARGET_POINTS))
    payload = {"path": str(path), "fields": np.asarray(data["fields"], dtype=float), "kept": order[::stride],
               "coordinates": coordinates, "years": np.asarray(data["summary__YEARS"], dtype=float),
               "scenario_ids": [str(s) for s in data["scenario_ids"]],
               "specs": _json_field(data, "scenario_specs"), "splits": _json_field(data, "splits"),
               "source": _json_field(data, "source")}
    _CACHE.clear()
    _CACHE[key] = payload
    return payload


class ReservoirOpm(FieldFamily):
    """Pressão e saturações da fatia do SPE10 Model 1, resolvidas pelo OPM Flow e lidas do dataset da campanha."""

    name = "pp_reservoir_opm"
    title = "SPE10 Model 1 no OPM Flow: pressão e saturações ao longo de cinco anos de injeção"
    domain = "reservatórios / simulação de fluxo black-oil, OPM Flow"
    dim = 2
    field_names = CHANNELS
    field_units = ("MPa", "-", "-")
    # a pressão vai de 0,45 a 69 MPa e as saturações de 0 a 0,8: com uma escala só, a norma seria a da pressão e o
    # modelo poderia errar toda a saturação sem que o número mudasse
    field_scale = (20.0, 1.0, 1.0)
    characteristic_length_m = 758.0                    # a extensão x do modelo, em metros
    n_points = TARGET_POINTS
    tolerance = 0.10
    equations = EQUATIONS["pp_reservoir_opm"]
    #: a malha é a mesma nos onze cenários: a geometria não varia, e o que varia é a realização de permeabilidade
    geometry_params: dict[str, tuple[float, float]] = {}
    #: a realização oculta, resumida nos três escalares que a campanha sorteou. Eles vão na condição porque sem eles
    #: dois cenários seriam o mesmo desenho — e são dois campos diferentes
    geometry_features = {"perm_sigma": (0.046, 0.797), "perm_correlation": (1.07, 2.16),
                         "perm_global_scale": (0.71, 1.29)}
    operating_params = {"injection_rate_mscf_d": (26.0, 7589.0), "producer_bhp_psia": (59.0, 89.5),
                        "years": (0.0, 5.37)}
    reference = Reference(
        name="SPE10 Model 1 black-oil, OPM Flow, eleven injection scenarios",
        citation=(f"OPM Flow ({SOLVER}), Open Porous Media initiative; deck {SOURCE_DECK} "
                  f"(sha-256 {SOURCE_SHA256[:16]}…), Christie & Blunt, SPE 10th Comparative Solution Project (2001); "
                  "campanha PINNeAPPle-SimR, manifesto em outputs/campaign/campaign_manifest.json"),
        assumptions=("black-oil, três fases, sem composição e sem histerese de permeabilidade relativa",
                     "a malha é fixa nos onze cenários (100 x 1 x 20 células, a mesma geometria nos onze): o que varia "
                     "entre desenhos é a realização de permeabilidade, que entra no campo inteira e chega ao modelo "
                     "como três escalares — dois cenários com os mesmos três têm campos diferentes, e essa diferença "
                     "é o piso do erro desta família",
                     "as células são amostradas (uma em cinco), então o campo é uma leitura da fatia e não a fatia "
                     "inteira: um erro localizado entre duas células amostradas não aparece",
                     "o primeiro passo de relatório fica fora: ele é o estado inicial do deck, medido idêntico nos "
                     "onze cenários (0 Pa de diferença), e um erro relativo sobre um campo quase uniforme mede o "
                     "numerador, não o modelo",
                     "o cenário reprovado no portão de QA (gas-002) não está no dataset, e os onze que estão "
                     "convergiram sem aviso do solver"),
        implements="solver",
        provenance=f"{dataset_root()}/dataset.npz, escrito a partir dos cenários do OPM Flow que passaram o QA",
        # o deck do SPE10 vem do opm-data, que é ODbL; os campos que esta família lê foram gerados pela campanha
        licence="ODbL-1.0 (deck do opm-data); os campos são da campanha PINNeAPPle-SimR",
    )

    # -- o espaço de projeto: os cenários que a campanha rodou ---------------------------------------------------
    def specs(self) -> list[DesignSpec]:
        """Um projeto por (cenário, instante), com o split que a campanha declarou — por cenário, não por instante.

        O split tem de ser por cenário: dividir por instante colocaria o mesmo reservatório no treino e no held-out, e o
        número medido seria interpolação no tempo, não generalização para um cenário novo.
        """
        data = _load()
        by_id = {str(s["scenario_id"]): s for s in data["specs"]}
        where = {sid: split for split, ids in data["splits"].items() for sid in ids}
        specs: list[DesignSpec] = []
        for index, scenario in enumerate(data["scenario_ids"]):
            entry = by_id.get(scenario) or {}
            for step in range(FIRST_STEP, data["fields"].shape[1]):
                specs.append(DesignSpec(
                    geometry={"scenario": float(index), "step": float(step),
                              "perm_sigma": float(entry.get("perm_sigma") or 0.0),
                              "perm_correlation": float(entry.get("perm_correlation") or 0.0),
                              "perm_global_scale": float(entry.get("perm_global_scale") or 0.0)},
                    operating={"injection_rate_mscf_d": float(entry.get("injection_rate") or 0.0),
                               "producer_bhp_psia": float(entry.get("producer_bhp") or 0.0),
                               "years": float(data["years"][index, step])},
                    geometry_id=index,
                    label=f"{self.name}:{scenario}:step{step:02d}",
                    split=where.get(scenario, "train"),
                ))
        return specs

    def ood_blind_spots(self) -> list[dict[str, Any]]:
        """O ponto cego desta família, medido em 01/12/2026: o detector não vê a realização de permeabilidade.

        A assinatura que o escore mede é forma (código da rede sobre pontos e normais), perfil geométrico e parâmetros
        de operação. Aqui a malha é a **mesma nos doze cenários** e os parâmetros de um cenário novo caem dentro da
        caixa, então nada disso se move quando o reservatório muda — o que muda é o campo oculto, que chega ao modelo
        só como três escalares e não está na assinatura em lugar nenhum.

        O que se mediu: um cenário novo de verdade (realização sorteada com semente que a campanha não usou, os quatro
        parâmetros dentro da caixa) rodado no OPM Flow 2026.10 deu erro agrupado de **0,332** contra os **0,157** do
        held-out do cartão — 2,1 vezes —, e **nenhum** dos 49 instantes foi sinalizado. O piso declarado aqui é o
        número que vale para decidir sobre um reservatório novo; o do cartão vale para um dos onze que o modelo viu.

        Método e controles em ``docs/campaign/generalizacao-cenario-novo.json``, no repositório público.
        """
        return [{
            "what": "realização de permeabilidade (o campo oculto que entra no modelo só como três escalares)",
            "why_invisible": ("forma e perfil são idênticos ao treino (a malha é a mesma nos doze cenários) e os "
                              "parâmetros de operação estão dentro da faixa: nada do que o escore mede se move"),
            "measured_error_outside": 0.3317,
            "measured_error_held_out": 0.15677601563014246,
            "flagged_out_of_49": 0,
            "how_measured": ("cenário conf-001 derivado por simr_pinneapple.campaign.derive_deck (semente 424242, "
                             "sigma 0,45, correlação 1,60, escala 1,00, vazão 1500 mscf/d, BHP 75 psia) rodado no "
                             "OPM Flow 2026.10 e comparado com a previsão deste modelo, sem retreino"),
            "evidence": "docs/campaign/generalizacao-cenario-novo.json",
            "advice": ("para um reservatório novo, use 0,332 como erro esperado; o 0,157 do cartão descreve os onze "
                       "cenários que o modelo viu"),
        }]

    def published_split(self, records: list[dict[str, Any]]) -> tuple[list[int], list[int]] | None:
        """Treino + validação de um lado, teste do outro: os dois cenários de validação foram vistos ao escolher.

        A campanha separou três grupos. O grupo de validação foi usado para escolher o modelo, então ele não pode ser a
        evidência de generalização; e jogá-lo fora seria perder dois dos onze cenários. Ele entra no treino, e o número
        relatado é o dos dois cenários de teste, que nenhuma decisão consultou.
        """
        marked = [i for i, record in enumerate(records) if record.get("split")]
        if not marked:
            return None
        train = [i for i, r in enumerate(records) if r.get("split") in ("train", "validation")]
        hold = [i for i, r in enumerate(records) if r.get("split") == "test"]
        if not train or not hold:
            raise ValueError(f"{self.name}: o conjunto carrega marcas de split mas não os dois lados "
                             f"(treino {len(train)}, teste {len(hold)})")
        return train, hold

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        """Os três escalares da realização, que viajam no ``geometry`` do projeto como o resto do que descreve o corpo."""
        return {name: float(spec.geometry[name]) for name in self.geometry_features if name in spec.geometry}

    def validate(self, spec: DesignSpec) -> str:
        """O dataset tem de estar aí, e o projeto tem de apontar para um cenário e um instante que existam."""
        if not (dataset_root() / "dataset.npz").is_file():
            return (f"o dataset da campanha de reservatório não está em {dataset_root()} "
                    f"(aponte {DATA_ENV} para o diretório dele)")
        scenario, step = int(round(spec.geometry.get("scenario", -1))), int(round(spec.geometry.get("step", -1)))
        data = _load()
        if not 0 <= scenario < data["fields"].shape[0]:
            return f"cenário {scenario} fora do dataset (ele guarda {data['fields'].shape[0]})"
        if not 0 <= step < data["fields"].shape[1]:
            return f"instante {step} fora do dataset (ele guarda {data['fields'].shape[1]})"
        return ""

    # -- a geometria e o campo, direto do que o OPM escreveu -----------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """Os centros das células amostradas na fatia (x, z) e a vertical como normal.

        Num volume não há normal de superfície: a vertical é a direção que o modelo usa para orientar as features
        locais, e é a mesma em todos os pontos — o que é dito no cartão em vez de ser deixado como surpresa.
        """
        cells = _load()["coordinates"][_load()["kept"]]
        points = np.stack([cells[:, 0], cells[:, 2]], axis=1)
        return points, np.tile(np.array([0.0, 1.0]), (len(points), 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        """Pressão em MPa e as duas saturações, na ordem de :data:`CHANNELS`."""
        data = _load()
        values = np.asarray(data["fields"][int(round(spec.geometry["scenario"])), int(round(spec.geometry["step"]))],
                            dtype=float)[data["kept"]]
        out = np.empty_like(values)
        out[:, 0] = values[:, 0] / 1e6                     # Pa -> MPa
        out[:, 1] = np.clip(values[:, 1], 0.0, 1.0)        # o solver deixa ~1e-7 de ruído negativo
        out[:, 2] = np.clip(values[:, 2], 0.0, 1.0)
        return out

    # -- o que um engenheiro de reservatório lê -------------------------------------------------------------------
    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """A pressão média, a pressão máxima (a região do injetor) e quanto do volume o gás varreu.

        As três são reduções do mesmo campo: um modelo que acerta a pressão média e erra onde o gás chegou aparece na
        varredura; um que acerta a forma e erra o nível aparece na pressão.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1, len(CHANNELS))[: len(points)]
        return {"mean_pressure_mpa": float(values[:, 0].mean()),
                "peak_pressure_mpa": float(values[:, 0].max()),
                "gas_swept_fraction": float((values[:, 2] > 0.05).mean())}

    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """O gás no volume amostrado: a quantidade que tem de crescer com a injeção, célula a célula."""
        values = np.asarray(field, dtype=np.float64).reshape(-1, len(CHANNELS))[: len(points)]
        return float(values[:, 2].sum())


P6_FAMILIES = (ReservoirOpm,)
