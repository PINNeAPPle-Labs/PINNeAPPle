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

__all__ = ["NOETHER_NOTICE", "NOETHER_LICENCE", "ResearchOnlyWarning", "ResearchOnlyError", "commercial_mode",
           "require_research_use", "PUBLICACAO_ACERVO_NAO_COMERCIAL", "PUBLICACAO_ACERVO_LIVRE", "ARTEFATOS",
           "LicenceError", "politica_de_publicacao", "bloco_de_publicacao", "pode_publicar", "require_publishable"]

#: The licence record for the the imported operator framework bridge, read from the sources rather than assumed (#1436). Every field here is
#: checkable: ``licence_url`` is the file that was read, ``weights_url`` the model card that declares the other
#: licence, and ``checked_at`` the day both were read. ``tests/test_noether_pin.py`` holds the pinned version in the
#: optional extra and in :mod:`pinneapple_neural.architectures.neural_operators.noether_bridge` to ``version``, so a
#: bump that is not re-read here fails the suite instead of shipping a stale notice.
#:
#: Read on 2026-12-10: the repository ``an external vendor/noether`` (branch ``main``, last push 2026-10-07) ships
#: ``LICENSE.txt`` — "an external vendor Non-Production License (ENPL)", adapted from Mistral AI's MNPL, governed by Austrian law
#: (§8.1). The announced Mistral acquisition is not reflected in the licence text: it still names an external vendor as the
#: licensor, so the terms and the name are unchanged. The PyPI metadata of ``emmiai-noether`` 2026.4.0 declares
#: ``License-Expression: LicenseRef-ENPL`` and ships that same file under ``dist-info/licenses/``.
NOETHER_LICENCE: dict[str, str] = {
    "component": "Noether framework",
    "package": "emmiai-noether",
    "licence": "Emmi AI Non-Production License (ENPL)",
    "spdx": "LicenseRef-ENPL",
    "adapted_from": "Mistral AI Non-Production License (MNPL)",
    "licensor": "Emmi AI",
    "licence_url": "https://github.com/Emmi-AI/noether/blob/main/LICENSE.txt",
    "restriction": ("use only for testing, research, personal or evaluation purposes in non-production environments; "
                    "the software, its derivatives and its model outputs shall not be supplied in the course of a "
                    "commercial activity, including through a hosted or managed service (§3.2)"),
    "governing_law": "Austria (§8.1)",
    "weights": "AB-UPT",
    "weights_licence": "CC-BY-NC-4.0",
    "weights_url": "https://huggingface.co/EmmiAI/AB-UPT",
    "version": "2026.4.0",
    "checked_at": "2026-12-10",
}

NOETHER_NOTICE = (
    "Noether (emmiai-noether) and the Emmi AI pretrained weights are RESEARCH ONLY in "
    "PINNeAPPle: the framework is distributed under the Emmi AI Non-Production License (ENPL), "
    "adapted from Mistral AI's MNPL, which allows use only for testing, research, personal or "
    "evaluation in non-production environments and forbids supplying the software, its "
    "derivatives or its model outputs in the course of a commercial activity, including through "
    "a hosted or managed service (§3.2); the AB-UPT weights are CC BY-NC 4.0 (licences read on "
    "2026-12-10, see NOETHER_LICENCE). Do not use this integration to train, serve or deliver "
    "models or services to clients."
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

#: Decidido em 2026-11-30 para os acervos de uso não comercial (hoje o SHIFT-Wing da a commercial physics-AI platform, CC-BY-NC-4.0).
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

