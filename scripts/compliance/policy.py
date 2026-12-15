"""Licence classification and commercial-eligibility policy, shared by every compliance script.

One table and one parser, so that the ScanCode report, the dependency SBOM, the commercial
profile and the VeriPhysics License & Provenance Gate cannot disagree about what a licence means.

The classes, from most to least permissive:

``public-domain``          CC0-1.0, Unlicense, 0BSD - no attribution obligation
``permissive``             MIT, BSD, Apache-2.0, ISC, PSF-2.0, Zlib, CC-BY-4.0 - attribution/notice
``weak-copyleft``          LGPL, MPL-2.0, EPL, CDDL, EUPL, CC-BY-SA - file/library-level obligations
``strong-copyleft``        GPL-2.0, GPL-3.0 - derivative works must be GPL
``network-copyleft``       AGPL-3.0 - the GPL obligations are triggered by network use
``commercial-restriction`` BUSL-1.1, SSPL, Elastic-2.0, Commons Clause - source-available, not open
``non-commercial``         LicenseRef-ENPL, LicenseRef-MNPL, CC-BY-NC-* - forbids commercial use
``proprietary``            all rights reserved / commercial licence / vendor EULA
``unknown``                nothing readable, or a custom licence nobody has classified

A compound expression (``AND``, ``OR``, ``WITH``, commas in a free-text metadata field) is evaluated
per alternative: an ``AND`` set is as restrictive as its most restrictive member, an ``OR`` set is as
permissive as its most permissive alternative. That is the rule the Open Source Definition uses for
dual licensing and the one ``docs/licensing.md`` already applies to mixed metadata.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SCHEMA = "pinneapple.compliance_policy/1"

CATEGORIES = ("public-domain", "permissive", "weak-copyleft", "strong-copyleft", "network-copyleft",
              "commercial-restriction", "non-commercial", "proprietary", "unknown")

#: higher is more restrictive; used to take the worst member of an AND set
SEVERITY = {
    "public-domain": 0,
    "permissive": 1,
    "weak-copyleft": 2,
    "strong-copyleft": 3,
    "network-copyleft": 4,
    "commercial-restriction": 5,
    "non-commercial": 6,
    "proprietary": 7,
    "unknown": 8,
}

#: canonical SPDX id -> category. Keep this table small and explicit; anything not in it is ``unknown``
#: and stays blocked for commercial distribution until someone adds it here with a source.
LICENCES: dict[str, str] = {
    # public domain
    "CC0-1.0": "public-domain", "Unlicense": "public-domain", "0BSD": "public-domain",
    # permissive
    "MIT": "permissive", "MIT-0": "permissive", "MIT-CMU": "permissive",
    "BSD-2-Clause": "permissive", "BSD-3-Clause": "permissive", "BSD-4-Clause": "permissive",
    "Apache-1.1": "permissive", "Apache-2.0": "permissive", "ISC": "permissive", "Zlib": "permissive",
    "PSF-2.0": "permissive", "Python-2.0": "permissive", "BSL-1.0": "permissive", "NCSA": "permissive",
    "PostgreSQL": "permissive", "CC-BY-4.0": "permissive", "Artistic-2.0": "permissive",
    "X11": "permissive", "WTFPL": "permissive", "AFL-3.0": "permissive", "MPICH": "permissive",
    "OpenSSL": "permissive", "OFL-1.1": "permissive",
    # weak copyleft
    "MPL-2.0": "weak-copyleft", "MPL-1.1": "weak-copyleft",
    "LGPL-2.0-only": "weak-copyleft", "LGPL-2.1-only": "weak-copyleft", "LGPL-3.0-only": "weak-copyleft",
    "LGPL-2.0-or-later": "weak-copyleft", "LGPL-2.1-or-later": "weak-copyleft",
    "LGPL-3.0-or-later": "weak-copyleft",
    "EPL-1.0": "weak-copyleft", "EPL-2.0": "weak-copyleft", "CDDL-1.0": "weak-copyleft",
    "CDDL-1.1": "weak-copyleft", "EUPL-1.2": "weak-copyleft", "CC-BY-SA-4.0": "weak-copyleft",
    "OSL-3.0": "weak-copyleft", "CPL-1.0": "weak-copyleft",
    # strong copyleft
    "GPL-1.0-only": "strong-copyleft", "GPL-1.0-or-later": "strong-copyleft",
    "GPL-2.0-only": "strong-copyleft", "GPL-2.0-or-later": "strong-copyleft",
    "GPL-3.0-only": "strong-copyleft", "GPL-3.0-or-later": "strong-copyleft",
    # network copyleft
    "AGPL-3.0-only": "network-copyleft", "AGPL-3.0-or-later": "network-copyleft",
    # source-available with commercial restrictions
    "BUSL-1.1": "commercial-restriction", "SSPL-1.0": "commercial-restriction",
    "Elastic-2.0": "commercial-restriction", "Commons-Clause": "commercial-restriction",
    "PolyForm-Strict-1.0.0": "commercial-restriction", "PolyForm-Noncommercial-1.0.0": "non-commercial",
    # non-commercial / research only
    "LicenseRef-ENPL": "non-commercial", "LicenseRef-MNPL": "non-commercial",
    "LicenseRef-NonCommercial": "non-commercial",
    "CC-BY-NC-4.0": "non-commercial", "CC-BY-NC-SA-4.0": "non-commercial", "CC-BY-NC-ND-4.0": "non-commercial",
    # proprietary
    "LicenseRef-Proprietary": "proprietary", "LicenseRef-Commercial": "proprietary",
    "LicenseRef-NVIDIA-Software": "proprietary",
    "LicenseRef-PINNeAPPle-Proprietary": "proprietary",
    # OpenUSD's modified Apache licence (TOST). Approved for commercial use with conditions by the
    # copyright holder on 2026-12-15 (docs/compliance/LEGAL_DECISIONS.md): preserve LICENSE/NOTICE and
    # attributions, do not misuse third-party marks, do not imply Pixar/OpenUSD endorsement, and verify
    # assets/extensions/dependencies separately.
    "LicenseRef-TOST-1.0": "permissive",
}

#: how a component reaches the product; the same licence is not the same risk bundled or invoked
USAGES = ("bundled", "optional-dependency", "separate-process", "model-weights", "dataset",
          "modified", "own")

#: the operation the program is performing. Distribution and execution are different questions: the GPL
#: does not forbid commercial use, it constrains distribution of a combined program. The matrix below is the
#: interim CHORDIQ policy (docs/compliance/INTERIM_LICENSING_POLICY.md), not a legal opinion.
OPERATIONS = ("research", "internal-commercial", "hosted-saas", "customer-managed", "separate-process",
              "in-process", "binary-redistribution", "combined-work", "generated-assets")

_OPERATION_DEFAULT: dict[str, dict[str, str]] = {
    "public-domain": dict.fromkeys(OPERATIONS, "allowed"),
    "permissive": dict.fromkeys(OPERATIONS, "allowed"),
    "weak-copyleft": {**dict.fromkeys(OPERATIONS, "allowed"),
                      "binary-redistribution": "conditional", "combined-work": "conditional"},
    "strong-copyleft": {
        "research": "allowed", "internal-commercial": "allowed", "hosted-saas": "conditional",
        "customer-managed": "allowed", "separate-process": "allowed", "in-process": "blocked",
        "binary-redistribution": "conditional", "combined-work": "blocked", "generated-assets": "allowed",
    },
    "network-copyleft": {
        "research": "allowed", "internal-commercial": "conditional", "hosted-saas": "blocked",
        "customer-managed": "conditional", "separate-process": "conditional", "in-process": "blocked",
        "binary-redistribution": "conditional", "combined-work": "blocked", "generated-assets": "allowed",
    },
    "commercial-restriction": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed"},
    "non-commercial": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed"},
    "proprietary": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed",
                    "internal-commercial": "conditional", "customer-managed": "conditional"},
    "unknown": dict.fromkeys(OPERATIONS, "blocked"),
}

#: component-specific overrides where the category alone would hide the real boundary: JAX-Fluids is imported
#: in-process, while OpenFOAM/CalculiX are separate executables with file-based communication.
_OPERATION_COMPONENTS: dict[str, dict[str, str]] = {
    "jaxfluids": {"hosted-saas": "conditional", "customer-managed": "conditional",
                  "separate-process": "conditional", "in-process": "blocked",
                  "binary-redistribution": "blocked", "combined-work": "blocked"},
    "openfoam": {"internal-commercial": "allowed", "hosted-saas": "allowed", "customer-managed": "allowed",
                 "separate-process": "allowed", "in-process": "blocked", "binary-redistribution": "conditional",
                 "combined-work": "blocked", "generated-assets": "allowed"},
    "calculix": {"internal-commercial": "allowed", "hosted-saas": "allowed", "customer-managed": "allowed",
                 "separate-process": "allowed", "in-process": "blocked", "binary-redistribution": "conditional",
                 "combined-work": "blocked", "generated-assets": "allowed"},
    "gmsh": {"internal-commercial": "allowed", "hosted-saas": "conditional", "customer-managed": "conditional",
             "separate-process": "allowed", "in-process": "blocked", "binary-redistribution": "conditional",
             "combined-work": "blocked"},
    "emmiai-noether": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed"},
    "ab-upt-weights": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed"},
    "ansys-fluent": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed",
                     "internal-commercial": "conditional", "customer-managed": "conditional"},
    "matlab": {**dict.fromkeys(OPERATIONS, "blocked"), "research": "allowed",
               "internal-commercial": "conditional", "customer-managed": "conditional"},
}

_OPERATION_OBLIGATIONS = {
    "blocked": ("do not perform this operation with the component in a commercial artifact",),
    "conditional": ("document the boundary and obtain the applicable permission before the operation",),
    "allowed": (),
}


def operation_decision(text: str, operation: str, *, component: str | None = None,
                       own: bool = False) -> Decision:
    """Eligibility for an **operation** (execution, distribution, generated asset), not just a usage mode.

    This separates what the GPL permits (commercial execution, separate-process interoperability) from what it
    constrains (distribution of a combined program). The rules are the interim CHORDIQ policy recorded in
    ``docs/compliance/INTERIM_LICENSING_POLICY.md`` and are not a legal opinion.
    """
    if operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; expected one of {OPERATIONS}")
    category = classify(text)
    if own:
        return Decision("allowed", category, ("the repository's own code",), ())
    override = _OPERATION_COMPONENTS.get((component or "").lower()) or {}
    table = {**_OPERATION_DEFAULT[category], **override}
    decision = table.get(operation, "blocked")
    reasons = [f"{component or text} ({category}) under {operation}: {decision}"]
    if component and (component or "").lower() in _OPERATION_COMPONENTS:
        reasons.append("component-specific interim policy")
    return Decision(decision, category, tuple(reasons), _OPERATION_OBLIGATIONS[decision])

#: tool names that ScanCode emits and their canonical spelling
SCANCODE_ALIASES: dict[str, str] = {
    "apache-2.0": "Apache-2.0", "apache-1.1": "Apache-1.1", "mit": "MIT", "mit-0": "MIT-0",
    "bsd-new": "BSD-3-Clause", "bsd-simplified": "BSD-2-Clause", "bsd-old": "BSD-4-Clause",
    "bsd-2-clause": "BSD-2-Clause", "bsd-3-clause": "BSD-3-Clause", "bsd-4-clause": "BSD-4-Clause",
    "isc": "ISC", "zlib": "Zlib", "psf-2.0": "PSF-2.0", "python-2.0": "Python-2.0",
    "ofl-1.1": "OFL-1.1",
    "bsl-1.0": "BSL-1.0", "open-software": "OpenSSL",
    "gpl-1.0": "GPL-1.0-only", "gpl-1.0-plus": "GPL-1.0-or-later",
    "gpl-2.0": "GPL-2.0-only", "gpl-2.0-plus": "GPL-2.0-or-later",
    "gpl-3.0": "GPL-3.0-only", "gpl-3.0-plus": "GPL-3.0-or-later",
    "lgpl-2.0": "LGPL-2.0-only", "lgpl-2.0-plus": "LGPL-2.0-or-later",
    "lgpl-2.1": "LGPL-2.1-only", "lgpl-2.1-plus": "LGPL-2.1-or-later",
    "lgpl-3.0": "LGPL-3.0-only", "lgpl-3.0-plus": "LGPL-3.0-or-later",
    "agpl-1.0": "AGPL-3.0-only", "agpl-3.0": "AGPL-3.0-only", "agpl-3.0-plus": "AGPL-3.0-or-later",
    "mpl-2.0": "MPL-2.0", "mpl-1.1": "MPL-1.1", "epl-1.0": "EPL-1.0", "epl-2.0": "EPL-2.0",
    "cddl-1.0": "CDDL-1.0", "eupl-1.2": "EUPL-1.2", "cc-by-4.0": "CC-BY-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0", "cc-by-nc-4.0": "CC-BY-NC-4.0",
    "cc0-1.0": "CC0-1.0", "unlicense": "Unlicense", "0bsd": "0BSD", "sspl-1.0": "SSPL-1.0",
    "busl-1.1": "BUSL-1.1", "elastic-2.0": "Elastic-2.0",
    "proprietary-license": "LicenseRef-Proprietary",
    "nvidia-software-license": "LicenseRef-NVIDIA-Software",
    "tost-1.0": "LicenseRef-TOST-1.0",
}

#: free-text spellings seen in package metadata (pyproject classifiers and License fields)
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:\bAGPL|\bGNU Affero General Public License)[- ]?v?3(?:\.0)?(?:\+|-or-later)?", re.I),
     "AGPL-3.0-only"),
    (re.compile(r"(?:\bLGPL|\bGNU Lesser General Public License)[- ]?v?3(?:\.0)?(?:\+|-or-later)?", re.I),
     "LGPL-3.0-only"),
    (re.compile(r"(?:\bLGPL|\bGNU Lesser General Public License)[- ]?v?2\.1(?:\+|-or-later)?", re.I),
     "LGPL-2.1-only"),
    (re.compile(r"(?:\bLGPL|\bGNU Lesser General Public License)[- ]?v?2(?:\.0)?(?:\+|-or-later)?", re.I),
     "LGPL-2.0-only"),
    (re.compile(r"(?:\bGPL|\bGNU General Public License)[- ]?v?3(?:\.0)?[\s()]*(?:or later|\+)", re.I),
     "GPL-3.0-or-later"),
    (re.compile(r"(?:\bGPL|\bGNU General Public License)[- ]?v?3(?:\.0)?\b", re.I), "GPL-3.0-only"),
    (re.compile(r"(?:\bGPL|\bGNU General Public License)[- ]?v?2(?:\.0)?[\s()]*(?:or later|\+)", re.I),
     "GPL-2.0-or-later"),
    (re.compile(r"(?:\bGPL|\bGNU General Public License)[- ]?v?2(?:\.0)?\b", re.I), "GPL-2.0-only"),
    (re.compile(r"\bMPL[- ]?2\.0\b|Mozilla Public License", re.I), "MPL-2.0"),
    (re.compile(r"\bBUSL[- ]?1\.1\b", re.I), "BUSL-1.1"),
    (re.compile(r"\bSSPL[- ]?1\.0\b|Server Side Public License", re.I), "SSPL-1.0"),
    (re.compile(r"\bElastic License|\bElastic-2\.0\b", re.I), "Elastic-2.0"),
    (re.compile(r"Commons Clause", re.I), "Commons-Clause"),
    (re.compile(r"Non-?Production License|\bENPL\b|Emmi AI Non", re.I), "LicenseRef-ENPL"),
    (re.compile(r"Mistral AI Non-?Production|\bMNPL\b", re.I), "LicenseRef-MNPL"),
    (re.compile(r"CC[- ]BY[- ]NC[- ]SA[- ]4\.0", re.I), "CC-BY-NC-SA-4.0"),
    (re.compile(r"CC[- ]BY[- ]NC[- ]ND[- ]4\.0", re.I), "CC-BY-NC-ND-4.0"),
    (re.compile(r"CC[- ]BY[- ]NC[- ]4\.0", re.I), "CC-BY-NC-4.0"),
    (re.compile(r"non[- ]?commercial|non[- ]?production|research[- ]only", re.I), "LicenseRef-NonCommercial"),
    (re.compile(r"CC[- ]BY[- ]SA[- ]4\.0", re.I), "CC-BY-SA-4.0"),
    (re.compile(r"CC[- ]BY[- ]4\.0", re.I), "CC-BY-4.0"),
    (re.compile(r"CC0|CC[- ]0", re.I), "CC0-1.0"),
    (re.compile(r"\bApache(?:[- ]?2(?:\.0)?| Software License| Public License| License,? Version 2\.0)\b", re.I),
     "Apache-2.0"),
    (re.compile(r"^Apache$", re.I), "Apache-2.0"),
    (re.compile(r"\bMIT License\b|^MIT$|\bMIT$", re.I), "MIT"),
    (re.compile(r"\bBSD\b", re.I), "BSD-3-Clause"),
    (re.compile(r"\bISC License\b|^ISC$", re.I), "ISC"),
    (re.compile(r"\bOFL[- ]?1\.1\b|SIL Open Font License", re.I), "OFL-1.1"),
    (re.compile(r"Python Software Foundation|\bPSF[- ]?2\.0\b", re.I), "PSF-2.0"),
    (re.compile(r"\bZlib\b", re.I), "Zlib"),
    (re.compile(r"\bUnlicense\b", re.I), "Unlicense"),
    (re.compile(r"\bproprietary\b", re.I), "LicenseRef-Proprietary"),
    (re.compile(r"\bcommercial\b", re.I), "LicenseRef-Commercial"),
    (re.compile(r"\bcustom\b", re.I), "LicenseRef-NonCommercial"),
    (re.compile(r"NVIDIA Software License", re.I), "LicenseRef-NVIDIA-Software"),
    (re.compile(r"\bTOST\b", re.I), "LicenseRef-TOST-1.0"),
]


def canonical_id(token: str) -> str:
    """Canonicalise one licence token (SPDX id, ScanCode key or free-text name). Unrecognised -> ``token``."""
    raw = " ".join((token or "").strip().split())
    if not raw:
        return ""
    low = raw.lower()
    if low in SCANCODE_ALIASES:
        return SCANCODE_ALIASES[low]
    for key, value in SCANCODE_ALIASES.items():
        if low == key.lower():
            return value
    for lic in LICENCES:
        if low == lic.lower():
            return lic
    for pattern, canonical in _PATTERNS:
        if pattern.search(raw):
            return canonical
    # SPDX ids are case-sensitive; keep an id-shaped token as lower-case unknown marker so it is
    # preserved in reports instead of silently dropped.
    return raw


def _split_expression(text: str) -> list[list[str]]:
    """Parse ``text`` into a list of alternatives (OR), each a list of canonical ids (AND)."""
    text = (text or "").strip()
    if not text:
        return []
    # parentheses are rare in metadata; strip them, they do not change the AND-over-OR reading used here
    text = text.replace("(", " ").replace(")", " ")
    # a WITH exception only adds permissions; the base licence governs
    text = re.sub(r"\s+WITH\s+[A-Za-z0-9.\-+]+", "", text, flags=re.I)
    # a comma-separated list is an OR choice (ledger: "MIT,CC-BY-4.0,Apache-2.0")
    alternatives: list[list[str]] = []
    for or_part in re.split(r"\s+OR\s+|,", text, flags=re.I):
        or_part = or_part.strip()
        if not or_part:
            continue
        ids = [canonical_id(p) for p in re.split(r"\s+AND\s+", or_part, flags=re.I) if p.strip()]
        ids = [i for i in ids if i]
        if ids:
            alternatives.append(ids)
    return alternatives


def category_of_id(licence_id: str) -> str:
    return LICENCES.get(licence_id, "unknown")


def classify(text: str) -> str:
    """The category of a licence expression, choosing the least restrictive alternative of an OR."""
    alternatives = _split_expression(text)
    if not alternatives:
        return "unknown"
    worst_per_alt = [max((SEVERITY[category_of_id(i)] for i in alt), default=SEVERITY["unknown"])
                     for alt in alternatives]
    best = min(worst_per_alt)
    for cat, sev in SEVERITY.items():
        if sev == best:
            return cat
    return "unknown"


def licences_in(text: str) -> list[str]:
    """Every canonical id mentioned in the expression (deduplicated, order preserved)."""
    seen: list[str] = []
    for alt in _split_expression(text):
        for i in alt:
            if i not in seen:
                seen.append(i)
    return seen


@dataclass(frozen=True)
class Decision:
    """What the commercial profile says about one component."""

    decision: str          # allowed | conditional | blocked
    category: str
    reasons: tuple[str, ...]
    obligations: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {"decision": self.decision, "category": self.category,
                "reasons": list(self.reasons), "obligations": list(self.obligations)}


_DECISION_RANK = {"allowed": 0, "conditional": 1, "blocked": 2}

_OBLIGATIONS = {
    "permissive": ("retain copyright notice and licence text", "ship NOTICE for substantial portions"),
    "public-domain": (),
    "weak-copyleft": ("keep the library unmodified and replaceable", "provide the library's licence text",
                      "allow the recipient to relink/replace the library"),
    "strong-copyleft": ("do not bundle or link into the proprietary product",
                        "if shipped as a separate program, provide its corresponding source and licence"),
    "network-copyleft": ("do not bundle or link; network use triggers source-offer obligations",
                         "only as a separate, unmodified program invoked through a file/CLI boundary"),
    "commercial-restriction": ("commercial use requires a separate licence from the rightsholder",),
    "non-commercial": ("research, testing and evaluation only", "no commercial activity or client delivery"),
    "proprietary": ("use only under a written agreement with the rightsholder", "no redistribution"),
    "unknown": ("keep blocked until the licence is read and classified by hand",),
}


def decide(text: str, usage: str = "bundled", *, own: bool = False) -> Decision:
    """Commercial eligibility of a component with this licence expression and usage mode.

    ``own`` marks the repository's own code (its licence is ours and does not block it).
    Any unknown or unclassified component is ``blocked`` - unproven compliance stays blocked.
    """
    if usage not in USAGES:
        raise ValueError(f"unknown usage {usage!r}; expected one of {USAGES}")
    alternatives = _split_expression(text)
    if not alternatives:
        return Decision("blocked", "unknown", ("licence is missing or unreadable",),
                        _OBLIGATIONS["unknown"])
    best: Decision | None = None
    for alt in alternatives:
        decision, reasons, obligations = _decide_alt(alt, usage, own)
        if best is None or _DECISION_RANK[decision] < _DECISION_RANK[best.decision]:
            best = Decision(decision, classify(text), tuple(reasons), tuple(obligations))
    assert best is not None
    return best


def _decide_alt(ids: list[str], usage: str, own: bool) -> tuple[str, list[str], list[str]]:
    cats = [category_of_id(i) for i in ids]
    reasons: list[str] = []
    obligations: list[str] = []
    decision = "allowed"
    for licence_id, cat in zip(ids, cats, strict=True):
        if own:
            continue
        if cat in ("public-domain", "permissive"):
            obligations.extend(_OBLIGATIONS[cat])
        elif cat == "weak-copyleft":
            if usage == "modified":
                decision = "blocked"
                reasons.append(f"{licence_id} ({cat}) cannot be used in a modified bundled library")
            else:
                decision = _worse(decision, "conditional")
                obligations.extend(_OBLIGATIONS[cat])
                reasons.append(f"{licence_id} ({cat}) is acceptable only as an unmodified, replaceable "
                               f"{'separate process' if usage == 'separate-process' else 'dependency'}")
        elif cat in ("strong-copyleft", "network-copyleft"):
            if usage in ("separate-process", "optional-dependency"):
                decision = _worse(decision, "conditional")
                obligations.extend(_OBLIGATIONS[cat])
                reasons.append(f"{licence_id} ({cat}) is acceptable only as an unmodified, separately installed "
                               f"component - never bundled or redistributed with the product")
            else:
                decision = "blocked"
                reasons.append(f"{licence_id} ({cat}) cannot be {usage} in a commercial product")
        elif cat == "non-commercial":
            decision = "blocked"
            reasons.append(f"{licence_id} ({cat}) forbids commercial use")
            obligations.extend(_OBLIGATIONS[cat])
        elif cat == "commercial-restriction":
            decision = "blocked"
            reasons.append(f"{licence_id} ({cat}) restricts commercial use")
            obligations.extend(_OBLIGATIONS[cat])
        elif cat == "proprietary":
            decision = "blocked"
            reasons.append(f"{licence_id} ({cat}) is not licensed for redistribution")
            obligations.extend(_OBLIGATIONS[cat])
        else:
            decision = "blocked"
            reasons.append(f"{licence_id} is unclassified (unknown)")
            obligations.extend(_OBLIGATIONS["unknown"])
    if decision == "allowed" and not reasons:
        reasons.append("licence allows commercial use with the listed obligations")
    # dedupe, keep order
    return decision, list(dict.fromkeys(reasons)), list(dict.fromkeys(obligations))


def _worse(a: str, b: str) -> str:
    return a if _DECISION_RANK[a] >= _DECISION_RANK[b] else b


def commercial_extras(extras: dict[str, list[str]], blocked_names: set[str]) -> dict[str, str]:
    """Classify each optional extra: ``allowed``, ``conditional`` (pulls a copyleft/review dependency)
    or ``blocked`` (pulls a non-commercial or restricted dependency). ``extras`` maps extra -> requirement
    strings; ``blocked_names`` are normalised dependency names blocked in the commercial profile."""
    out: dict[str, str] = {}
    for extra, requirements in extras.items():
        verdict = "allowed"
        for req in requirements:
            name = re.split(r"[<>=!~;\[@ ]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")
            if name in blocked_names:
                verdict = "blocked"
                break
        out[extra] = verdict
    return out
