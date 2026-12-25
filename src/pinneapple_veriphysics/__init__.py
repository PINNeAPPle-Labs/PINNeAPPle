"""pinneapple_veriphysics — the verification and evidence layer of Veriphysics, as part of PINNeAPPle.

What a run produces and how it is reported, built only from objects the analysis modules already computed (no number or verdict
of its own):

=========================  ==============================================================================================
``decision``               ``DecisionRecord``: recommendation, trust score and coverage, per-check evidence, alternatives
``evidence_report``        the Evidence Report as a PDF (needs the optional ``reportlab``)
``applicability``          the applicability map: evidence chain, 8-item checklist and the variable envelope that was tested
``scope``                  the scope of use: which uses a result serves, where it fails and why (beyond approve / reject)
``robustness``             measured robustness studies (does the verdict survive perturbing the problem?)
``recommend``              formulate a problem and recommend a solver family and architecture from the verification catalog
``execution_log``          a collector for what each step did (shown next to the result)
``example_cases``          worked example problems for the recommender
``ledger``                 the evidence ledger: a check reads "passed" only with an intact record of its run
``validation_lab``         ``pinneapple check`` grouped into numerical verification, validation against data and
                           physical consistency, with a ledger entry per outcome (the Validation Lab app)
``evidence_package``       engineering evidence report (HTML, PDF) and zip package from other tools' outputs
``usecase``                the use-case specification: decision, decision quantity, tolerance and consequence
``findings``               each signal explained (what happened / why it matters / what is unknown / what to do next)
``maturity``               maturity and gap assessment on two axes: scientific maturity and industrial readiness
``validation_case``        the validation case, its append-only revisions, expert reviews and the evidence registry
``dossier``                the validation dossier: the case as the document an engineer files and a reviewer signs
``surrogate_gates``        accuracy, conservation, boundary conditions and the PDE residual of a *trained model*
``model_adapter``          bring your own model: one adapter for torch / ONNX / remote / callable / stateful models,
                           and the audit of what the adapter declares
``external_model``         a model with no dataset and no record behind it: a declared input/output schema, a batch
                           built from it, every check the model alone can decide, and NOT RUN with its reason for
                           every check it cannot
``history_domain``         a validated domain for models with memory: states, paths and admissible transitions
``thermodynamics``         the laws checked from outside the model: dissipation, entropy production, tangent, and a
                           residual map along a path
``constitutive``             the solver's three questions answered by probing: one yield surface, associated flow,
                           Kuhn-Tucker complementarity
``contracts``              the physics contract as a file, and the verdict against the checks it requires
``domain_expansion``       what to run next, and the rule that a domain grows only with a new independent validation
``multiscale``             Hill-Mandel energy consistency and the Voigt/Reuss bounds of an effective property
``constitutive_reference`` reference constitutive laws (J2 with combined hardening) used as oracle by the checks
``check_record``           one record per check that ran, in the vocabulary of ``findings``
``evidence_graph``         what was verified, at which content hash, against which dependencies, what is now stale,
                           what each scope walks (self / components / interfaces / recursive / full_pipeline /
                           runtime) and what a pipeline gate refuses; ``register_verifier`` is how a kind joins it
``verifiers``              the verifiers the library ships, imported once so the graph finds them by kind
``structural_dynamics``    the equation of motion, the energy balance (and why it is not independent evidence), passivity,
                           the agreement with an independent method, the frequency, amplitude and phase, identifiability,
                           the balance at a junction between two elements, and whether a record can be measured from
=========================  ==============================================================================================

Most of these render what other modules computed. The three checks added for history-dependent models
(``model_adapter``, ``history_domain``, ``thermodynamics``) do compute -- distances, inequalities, residuals -- and
follow the same rule from the other side: they measure against a declared criterion, they say which check did not
run, and none of them decides that a model is correct.

Veriphysics (the product) keeps the job queue, the HTTP API, billing and the web app, and imports this package.
"""
from __future__ import annotations

import importlib as _importlib

__all__ = ["decision", "evidence_report", "applicability", "scope", "robustness", "recommend", "execution_log",
           "example_cases", "ledger", "validation_lab", "evidence_package", "usecase", "findings", "maturity",
           "validation_case", "dossier", "surrogate_gates", "validated_domain", "model_adapter", "external_model",
           "history_domain",
           "thermodynamics", "constitutive", "contracts", "domain_expansion", "multiscale",
           "constitutive_reference", "check_record", "structural_dynamics", "evidence_graph", "verifiers",
           "metrology", "stages", "remediation", "advise", "RemediationContext", "RemediationBudget", "RemediationReport", "context_from_lpm_card"]


def __getattr__(name: str):
    if name in {"advise", "RemediationContext", "RemediationBudget", "RemediationReport", "context_from_lpm_card"}:
        return getattr(_importlib.import_module(f"{__name__}.remediation"), name)
    if name in __all__:
        return _importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
