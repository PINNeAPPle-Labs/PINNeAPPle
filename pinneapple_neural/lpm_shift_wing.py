"""O problema da a commercial physics-AI platform: o CRM da NASA em oitenta e dois variantes paramétricos, e o ``Cp`` que o solver deles escreveu.

É a família que responde a pergunta que nenhuma outra do catálogo responde: o pipeline funciona sobre um campo de CFD
que **não é nosso**? As outras sessenta e sete famílias têm como referência uma forma que este repositório fecha
(``pp_fin``), um solver nosso (``pp_channelbump``, ``pp_contact2d``, ``pp_cavity_ghia``) ou uma campanha nossa
(``pp_reservoir_opm``); aqui a referência é o ``SHIFT-Wing`` da a commercial physics-AI platform, resolvido na plataforma deles e
publicado no Hugging Face: oito variantes de fuselagem e asa do *Common Research Model* da NASA, M = 0,5, Re = 26,4
milhões pela corda média, com a pressão de parede na malha adaptada final.

O que o modelo aprende: o ``Cp`` em 2.048 pontos sorteados uniformemente em área sobre a superfície de cada variante —
asa e fuselagem —, condicionado nos seis números que o corpo tem e a nuvem de pontos não carrega sozinha (razão de
aspecto, enflechamento do quarto de corda, envergadura sobre corda média) e no ponto de operação (ângulo de ataque,
Mach, Reynolds). O que ele **não** aprende, e o cartão diz: a malha e o solver. O campo é o deles, o erro medido aqui
é o do nosso modelo contra o deles, e nada neste módulo deve ser lido como validação do nosso CFD — essa é outra
medida, feita à parte, caso a caso.

**A licença governa o que este número pode afirmar.** O ``Wing-sample`` é ``cc-by-nc-4.0``. Um modelo ajustado nestes
corpos serve para provar que o pipeline aprende física de um CFD alheio; ele não serve para sustentar uma afirmação
comercial, e a regra mora em :func:`pinneapple_neural.lpm_stages.shift.require_validation_usage`, que recusa qualquer
declaração de uso que não seja ``validation-only``. Para um modelo comercial, a mesma receita roda sobre CFD nosso —
o que as famílias de solver deste catálogo fazem. O dado crus fica **fora** do repositório
(:func:`benchmarks.lpm_shift_wing.build` baixa, compacta e apaga o original); o que entra aqui é o código.

    PINNEAPPLE_LPM_SHIFT_WING=~/luminary-data/wing   # onde o shift_wing.npz compactado está
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["ShiftWing", "DATA_ENV", "PRESSURE_FIELD", "split", "dataset_root", "compact_path"]

#: onde o compactado do experimento mora
DATA_ENV = "PINNEAPPLE_LPM_SHIFT_WING"
DEFAULT_ROOT = Path.home() / "luminary-data" / "wing"

#: o único campo que o dataset carrega. O ``Wing-sample`` publica também a tensão de cisalhamento na parede, em três
#: componentes: fica para uma segunda família, e o cartão diz que esta é a pressão
PRESSURE_FIELD = "cp"

#: a corda média do caso de referência, em metros: é o comprimento que normaliza os pontos e o raio das features locais
MAC_M = 6.719314


def dataset_root() -> Path:
    """``$PINNEAPPLE_LPM_SHIFT_WING`` ou ``~/luminary-data/wing``."""
    return Path(os.environ.get(DATA_ENV) or DEFAULT_ROOT)


def compact_path(root: Path | None = None) -> Path:
    return (root or dataset_root()) / "shift_wing.npz"


def split(n_cases: int, *, every: int = 6) -> dict[str, list[int]]:
    """A divisão por geometria: um em cada seis casos é held-out, o seguinte é validação, o resto treina.

    A Luminary não publica divisão para o ``-sample``: esta é nossa, e o cartão diz isso. Ela é sistemática (e não
    sorteada) para que a diferença entre dois números não seja a semente, e é **por caso** — os oitenta e dois
    variantes são oitenta e dois corpos, e dividir por ponto colocaria o mesmo avião dos dois lados.
    """
    test = list(range(0, n_cases, every))
    validation = list(range(1, n_cases, every))
    train = [i for i in range(n_cases) if i not in set(test) | set(validation)]
    return {"train": train, "validation": validation, "test": test}


_CACHE: dict[str, Any] = {}


def _load() -> dict[str, Any]:
    """O experimento compactado, lido uma vez."""
    path = compact_path()
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    if not path.is_file():
        raise FileNotFoundError(f"{path}: o dataset do SHIFT-Wing não está aí (aponte {DATA_ENV} para o diretório "
                                f"que tem shift_wing.npz, ou rode `python -m benchmarks.lpm_shift_wing build`)")
    data = np.load(path, allow_pickle=False)
    payload = {name: data[name] for name in data.files}
    payload["param_names"] = [str(s) for s in payload["param_names"]]
    payload["force_names"] = [str(s) for s in payload["force_names"]]
    payload["case_ids"] = [str(s) for s in payload["case_ids"]]
    payload["provenance"] = json.loads(str(payload["provenance"]))
    payload["path"] = str(path)
    _CACHE.clear()
    _CACHE[key] = payload
    return payload


def _column(what: str, name: str) -> int:
    names = _load()[f"{what}_names"]
    if name not in names:
        raise KeyError(f"{compact_path()}: {what} não tem {name!r}; tem {names}")
    return names.index(name)


class ShiftWing(FieldFamily):
    """O ``Cp`` do CRM em oitenta e dois variantes resolvidos na plataforma da Luminary."""

    name = "pp_shift_wing"
    title = "CRM da NASA no SHIFT-Wing: Cp de superfície em oitenta e dois variantes resolvidos fora daqui"
    domain = "aerodinâmica externa subsônica/transônica, dataset SHIFT-Wing (Luminary Cloud)"
    dim = 3
    field_names = (PRESSURE_FIELD,)
    field_units = ("-",)
    #: o Cp vai de -2,5 (o pico de sucção no bordo de ataque) a +1 (a estagnação no nariz): uma escala de 2 deixa o
    #: alvo perto de ordem um, que é o que o erro relativo L2 supõe
    field_scale = (2.0,)
    characteristic_length_m = MAC_M
    n_points = 2048
    #: o erro held-out que a família pede, e que o relatório mede em vez de afirmar. Um campo de pressão 3-D sobre
    #: um corpo que o modelo nunca viu é mais difícil que as formas fechadas do catálogo; 0,15 é o que se pode exigir
    #: de um erro relativo L2 sobre a superfície inteira, asa e fuselagem juntas
    tolerance = 0.15
    equations = EQUATIONS["pp_shift_wing"]
    render_view = "iso"

    #: a geometria chega ao modelo pela nuvem de pontos; estes três são os números que o corpo tem e a nuvem não diz
    #: sozinha — e são os que a a commercial physics-AI platform varia de propósito
    #:
    #: Os limites são os dos oitenta e dois casos compactados, medidos em :meth:`specs`, e não uma tabela à parte: a
    #: caixa declarada é a régua da normalização, do escore de fora da faixa e da cobertura, então um limite que não
    #: contém o dado desalinha as três. `span_over_mac` declarava (7,987 · 9,666) para um dado de (5,893 · 9,810) e
    #: `reynolds_mac_million` declarava (21,4 · 31,9) para um dado de (25,99 · 35,83) — 124 % e 44 % do vão fora da
    #: caixa, o que normalizava 51 dos 81 desenhos para fora de [0,1]. Corrigido em 30/11; o teste
    #: `tests/test_lpm_boxes.py` compara toda família real com o seu próprio acervo.
    geometry_features = {"ar": (7.5065, 10.9933), "sweep_c4_deg": (25.0548, 37.4730),
                         "span_over_mac": (5.89284, 9.80992)}
    #: o ponto de operação: Mach é o mesmo nos oitenta e dois (0,5) e viaja como constante — um Mach que varia e um
    #: que não varia não podem ter o mesmo tratamento no cartão
    operating_params = {"alpha_deg": (0.0177, 3.9902), "mach": (0.5, 0.5),
                        "reynolds_mac_million": (25.9912, 35.8348)}
    reference = Reference(
        name="SHIFT-Wing (Luminary Cloud): CRM da NASA, RANS, M = 0,5",
        citation=("Luminary Cloud, SHIFT-Wing: High-Fidelity Computational Fluid Dynamics Dataset for Transonic Wing "
                  "External Aerodynamics, 2025 — https://huggingface.co/datasets/luminary-shift/Wing (amostra: "
                  "82 casos); geometria de base: NASA Common Research Model (CRM), high-speed CRM, "
                  "https://commonresearchmodel.larc.nasa.gov/"),
        assumptions=("os oitenta e dois casos são a amostra publicada do SHIFT-Wing, não o repositório completo: o "
                     "número medido vale para estes corpos, e um modelo treinado neles não viu o resto do espaço de "
                     "projeto",
                     "todos os casos são M = 0,5 e variam em ângulo de ataque (0,02 a 3,99 graus) e em seis "
                     "parâmetros de asa e fuselagem; o Mach entra na condição como constante",
                     "o alvo é o Cp de superfície que o solver deles escreveu na malha adaptada final, amostrado "
                     "uniformemente em área: a densidade da amostra é a do corpo, não a da malha adaptada, que é mais "
                     "fina onde o escoamento interessa",
                     "a divisão treino/validação/held-out é nossa (um caso em cada seis, sistemático) porque a "
                     "Luminary não publica uma para a amostra; ela é por geometria",
                     "a licença é cc-by-nc-4.0: o modelo ajustado aqui é evidência de que o pipeline funciona, e "
                     "nunca um produto — ver pinneapple_neural.lpm_stages.shift"),
        implements="solver",
        provenance=f"{compact_path()}, compactado de luminary-shift/Wing-sample por "
                   f"benchmarks.lpm_shift_wing.build (a superfície crua não fica no repositório)",
        licence="CC-BY-NC-4.0 (Luminary Cloud, SHIFT-Wing) — uso apenas para validação do pipeline",
        non_commercial=True,
    )

    # -- o espaço de projeto: os casos que a a commercial physics-AI platform publicou -----------------------------------------------------
    def specs(self) -> list[DesignSpec]:
        """Um projeto por caso publicado, com o split sistemático por geometria."""
        data = _load()
        names = data["param_names"]
        params = data["params"]
        cases = split(len(data["case_ids"]))
        where = {i: part for part, ids in cases.items() for i in ids}
        ar = params[:, names.index("AR")]
        sweep = params[:, names.index("Lambda_c_4")]
        span, mac = params[:, names.index("b")], params[:, names.index("mac_in_meter")]
        alpha = params[:, names.index("alpha")]
        reynolds = params[:, names.index("reynolds_number")] / 1e6
        specs: list[DesignSpec] = []
        for index, case in enumerate(data["case_ids"]):
            specs.append(DesignSpec(
                geometry={"case": float(index), "ar": float(ar[index]), "sweep_c4_deg": float(sweep[index]),
                          "span_over_mac": float(span[index] / mac[index])},
                operating={"alpha_deg": float(alpha[index]), "mach": float(params[index, names.index("mach")]),
                           "reynolds_mac_million": float(reynolds[index])},
                geometry_id=index,
                label=f"{self.name}:{case}",
                split=where[index],
            ))
        return specs

    def published_split(self, records: list[dict[str, Any]]) -> tuple[list[int], list[int]] | None:
        """Treino + validação de um lado, held-out do outro.

        A separação em três existe para o ajuste poder parar cedo na validação; o número que o relatório publica é o
        do held-out, que nenhuma decisão consultou. Juntar validação ao treino é o que a campanha faz desde o
        reservatório, e pela mesma razão: com oitenta e dois corpos, descartar catorze para sempre custa mais do que
        a validação vale depois que o ajuste terminou.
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
        """Os três descritores do corpo, que viajam no ``geometry`` do projeto."""
        return {name: float(spec.geometry[name]) for name in self.geometry_features if name in spec.geometry}

    def ood_probes(self) -> list[tuple[str, DesignSpec]]:
        """Nenhuma sonda — e não por esquecimento: esta família **não pode** ter uma.

        As outras famílias inventam um corpo fora da faixa (uma seção quatro vezes mais espessa, um dissipador com o
        triplo de aletas) porque a geometria delas é paramétrica: qualquer número vira superfície. Aqui a superfície
        vem do acervo publicado **pelo índice do caso** (:meth:`points_and_normals`), e o campo de referência também:
        só existe o corpo que a Luminary resolveu, na condição em que ela resolveu. Uma sonda de forma exigiria
        resolver o caso — que é exatamente o que o surrogate substitui.

        Uma sonda de **condição** (o mesmo corpo com outro ângulo de ataque) seria pior que nenhuma: o alvo que o
        ``build`` devolveria para ela é o Cp da condição original, e `benchmarks/lpm_probe_error.py` mediria o erro
        contra a referência errada.

        O papel que as sondas cumprem nas outras famílias é cumprido aqui pelos **corpos de teste**: quatorze
        geometrias que o modelo nunca viu, e o cartão mede quantas o alarme acusa — 5 de 14 na rodada de 600 épocas,
        todas com condição de operação fora da faixa treinada.
        """
        return []

    def validate(self, spec: DesignSpec) -> str:
        """O compactado tem de estar aí, e o projeto apontar para um caso que exista."""
        if not compact_path().is_file():
            return (f"o dataset do SHIFT-Wing não está em {compact_path()} "
                    f"(aponte {DATA_ENV} para o diretório dele)")
        case = int(round(spec.geometry.get("case", -1)))
        n = len(_load()["case_ids"])
        return "" if 0 <= case < n else f"caso {case} fora do dataset (ele guarda {n})"

    # -- a geometria e o campo, do que a a commercial physics-AI platform escreveu ---------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """A superfície do variante, amostrada uniformemente em área, em metros, com a normal de face."""
        data = _load()
        case = int(round(spec.geometry["case"]))
        return np.asarray(data["points"][case], dtype=np.float64), np.asarray(data["normals"][case], dtype=np.float64)

    def field(self, spec: DesignSpec) -> np.ndarray:
        """O Cp no mesmo conjunto de pontos, na forma ``(P, 1)``."""
        data = _load()
        case = int(round(spec.geometry["case"]))
        return np.asarray(data["cp"][case], dtype=np.float64).reshape(-1, 1)

    # -- o que um engenheiro de aerodinâmica lê ------------------------------------------------------------------
    def engineering_metrics(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> dict[str, float]:
        """O pico de sucção, o nível médio e a energia do campo.

        O arrasto e a sustentação não saem daqui porque este gancho recebe o campo nos pontos e não a normal e a área
        de cada ponto — a integral vetorial de forças mora em :func:`benchmarks.lpm_shift_wing.forces_from_field`, que
        tem as três, e é ela que se compara com o ``forces.json`` da Luminary.
        """
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        return {"cp_min": float(values.min()), "cp_mean": float(values.mean()),
                "cp_rms": float(np.sqrt(np.mean(values ** 2)))}

    def field_integral(self, spec: DesignSpec, points: np.ndarray, field: np.ndarray) -> float | None:
        """O Cp médio na superfície: a assinatura que acompanha a sustentação sem precisar da área de referência."""
        values = np.asarray(field, dtype=np.float64).reshape(-1)[: len(points)]
        return float(values.mean())


P7_FAMILIES = (ShiftWing,)
