"""License guards for optional third-party integrations.

Some integrations wrap code or pretrained weights whose licenses do not allow
production or commercial use. Those integrations stay available for research,
but they must never train, serve or deliver models or services to clients.

- Normal use: a ``ResearchOnlyWarning`` is emitted every time such a component is
  instantiated, stating the license restriction.
- Commercial mode (environment variable ``PINNEAPPLE_COMMERCIAL_MODE=1``, set by
  client-facing products such as PINNeAPPle-CFD): instantiation raises
  ``ResearchOnlyError`` before anything is imported or loaded.
"""
from __future__ import annotations

import os
import warnings

__all__ = ["NOETHER_NOTICE", "ResearchOnlyWarning", "ResearchOnlyError", "commercial_mode",
           "require_research_use", "PUBLICACAO_ACERVO_NAO_COMERCIAL", "PUBLICACAO_ACERVO_LIVRE", "ARTEFATOS",
           "LicenceError", "politica_de_publicacao", "bloco_de_publicacao", "pode_publicar", "require_publishable"]

NOETHER_NOTICE = (
    "Noether (emmiai-noether) and the Emmi AI pretrained weights are RESEARCH ONLY in "
    "PINNeAPPle: the Noether framework is distributed under the Emmi Noether Public License, "
    "which prohibits production use, and the AB-UPT weights are CC BY-NC 4.0 (licenses checked "
    "on 2026-09-23). Do not use this integration to train, serve or deliver models or services "
    "to clients."
)


class ResearchOnlyWarning(UserWarning):
    """A research-only (non-production / non-commercial) component was used."""


class ResearchOnlyError(RuntimeError):
    """A research-only component was requested in commercial mode."""


def commercial_mode() -> bool:
    return os.environ.get("PINNEAPPLE_COMMERCIAL_MODE", "0") == "1"


def require_research_use(component: str, notice: str = NOETHER_NOTICE) -> None:
    """Block ``component`` in commercial mode; otherwise warn that it is research only."""
    if commercial_mode():
        raise ResearchOnlyError(f"{component} is not allowed with PINNEAPPLE_COMMERCIAL_MODE=1. {notice}")
    warnings.warn(f"{component}: {notice}", ResearchOnlyWarning, stacklevel=3)


# ------------------------------------------------------------------------------------------------------------
# what may be published from a model fitted on a non-commercial corpus
# ------------------------------------------------------------------------------------------------------------

#: Decidido em 2026-11-30 para os acervos de uso não comercial (hoje o SHIFT-Wing da Luminary, CC-BY-NC-4.0).
#: O que prova o método sai; o que distribui o acervo ou o modelo ajustado sobre ele, não. O número é a evidência e
#: o texto do cartão diz de onde ele veio; os pesos e o dataset derivado seriam a redistribuição que a licença
#: proibe. A regra é lida pelo cartão a partir de ``Reference.non_commercial``, não do texto da licença.
PUBLICACAO_ACERVO_NAO_COMERCIAL: dict[str, bool] = {
    "numbers": True,      # erro fora da amostra, curva de treino, métricas de engenharia
    "cards": True,        # o cartão inteiro, com proveniência e licença citadas
    "figures": True,      # gráficos e tabelas derivados dos números
    "weights": False,     # model.pt
    "dataset": False,     # o acervo publicado, ou qualquer derivado dele (recortes, campos, malhas)
}

#: O mesmo, para um acervo que permite uso comercial: nada é bloqueado por licença.
PUBLICACAO_ACERVO_LIVRE: dict[str, bool] = dict.fromkeys(PUBLICACAO_ACERVO_NAO_COMERCIAL, True)

#: Os artefatos cujo nome a política entende. Qualquer outro é tratado como não publicável até ser classificado —
#: errar para o lado de não publicar é o lado certo quando a licença é restritiva.
ARTEFATOS = tuple(PUBLICACAO_ACERVO_NAO_COMERCIAL)


class LicenceError(RuntimeError):
    """A publication the corpus licence does not allow was attempted."""


def politica_de_publicacao(non_commercial: bool) -> dict[str, bool]:
    """What may be published from a model whose target field came from this kind of corpus."""
    return dict(PUBLICACAO_ACERVO_NAO_COMERCIAL if non_commercial else PUBLICACAO_ACERVO_LIVRE)


def bloco_de_publicacao(non_commercial: bool) -> dict[str, object]:
    """A política e a razão dela, como o cartão de um modelo a registra."""
    razao = ("o acervo é de uso não comercial: o que prova o método (números, cartão, figuras) sai; o que distribui o "
             "acervo ou o modelo ajustado sobre ele (pesos, dataset) não"
             if non_commercial else
             "o acervo permite uso comercial: nada é bloqueado por licença, e o cartão registra isso para que a "
             "diferença entre os dois casos fique visível em vez de presumida")
    return {**politica_de_publicacao(non_commercial), "non_commercial": non_commercial,
            "decided_on": "2026-11-30", "why": razao}


def pode_publicar(non_commercial: bool, artefato: str) -> bool:
    """Whether ``artefato`` may leave the building, given how the corpus is licensed."""
    return politica_de_publicacao(non_commercial).get(artefato, False)


def require_publishable(non_commercial: bool, artefato: str, *, what: str = "") -> None:
    """Raise unless ``artefato`` may be published; the message says which artefato and why it is blocked."""
    if pode_publicar(non_commercial, artefato):
        return
    blocked = sorted(name for name, allowed in politica_de_publicacao(non_commercial).items() if not allowed)
    raise LicenceError(
        f"{what or artefato}: '{artefato}' não pode ser publicado — a licença do acervo é de uso não comercial "
        f"(CC-BY-NC-4.0), e a política de 2026-11-30 libera números, cartões e figuras e bloqueia "
        f"{', '.join(blocked)}. O modelo ajustado sobre esse acervo é evidência de que o pipeline funciona, não "
        f"produto.")

