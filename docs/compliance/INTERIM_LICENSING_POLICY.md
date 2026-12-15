# CHORDIQ — Interim Licensing and Architecture Decision

**Date:** 2026-12-15

**Status:** Interim engineering and compliance policy — pending formal legal review.

This document records the rights holder's interim position. It is not a legal opinion and does not replace
counsel's review. It distinguishes **execution** (using a program, including commercially) from **distribution**
(conveying a combined program or a binary artifact), which the previous policy folded into one verdict.

## 1. JAX-Fluids

- Retain JAX-Fluids as an optional research backend.
- Permit internal research, development and commercial computation.
- Prohibit commercial distribution of artifacts containing the in-process JAX-Fluids integration until legal review
  is completed.
- Introduce an independent worker architecture using standardised CLI, file-based or network interfaces.
- Permit hosted SaaS execution conditionally, provided that no GPL-covered combined program is conveyed to
  customers.
- Preserve the Apache-2.0 licensing of independently developed PINNeAPPle components.

## 2. OpenFOAM and CalculiX

- Retain both external solver adapters in PINNeAPPle.
- Permit commercial use through independent executable processes.
- Maintain file-based communication and prohibit direct linking or incorporation of GPL-covered solver code into
  proprietary components.
- Permit customer-managed solver installations.
- Keep GPL solver binaries excluded from the default commercial distribution.
- Evaluate independently distributed solver containers under their respective GPL compliance requirements.

Commercial distribution of independent GPL components is not categorically prohibited and does not inherently
require a separate commercial licence.

## 3. Generated scientific assets

Simulation outputs, datasets, surrogate models, neural-network weights and digital twins may be independently
licensed and commercially exploited, provided they do not incorporate protected GPL-covered material or violate
applicable third-party rights. Using OpenFOAM or CalculiX to generate data does not, by itself, make the generated
data or a model trained on it GPL.

## 4. Compliance program

The compliance engine must distinguish:

- internal execution;
- hosted SaaS execution;
- customer-managed installation;
- in-process integration;
- independent-process integration;
- binary redistribution;
- combined-work distribution;
- generated scientific assets.

Commercial release gates must continue blocking unauthorised bundled distributions. Separate SBOMs, licence
notices, source-code obligations and dependency records must exist for independently distributed solver components.

## 5. Implementation status

The existing gates already keep the distribution blocks: no commercial artifact installs JAX-Fluids in-process,
and OpenFOAM/CalculiX stay separate executables. The operation matrix above is recorded as policy; the code that
evaluates every operation separately is the next engineering step (the current engine still reports the `usage`
verdict and the commercial-profile boundary).

## 6. Legal review

Formal legal review remains required for unresolved combined-work and redistribution scenarios. Commercial
exceptions, when necessary, must be recorded in `exceptions.json` with their scope, applicable versions, authorised
distribution models and expiration conditions. No internal engineering decision overrides third-party licensing
obligations.

## 7. Operating summary

| Operation | JAX-Fluids | OpenFOAM | CalculiX |
|---|---|---|---|
| Internal research | allow | allow | allow |
| Internal commercial use | allow | allow | allow |
| Hosted SaaS | conditional | allow | allow |
| Customer-managed installation | conditional | allow | allow |
| Adapter via separate process | conditional | allow | allow |
| In-process distribution | block | block | block |
| Independent GPL container | conditional | conditional | conditional |
| Dataset generation | allow | allow | allow |
| Surrogate training | allow | allow | allow |

## References

- GNU GPL v3: <https://www.gnu.org/licenses/gpl-3.0.en.html>
- GNU GPL v2: <https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html>
- GNU GPL FAQ: <https://www.gnu.org/licenses/gpl-faq.html>
- Apache Software Foundation, GPL compatibility: <https://www.apache.org/licenses/GPL-compatibility.html>
- Lei brasileira de software, Lei nº 9.609/1998: <https://www.planalto.gov.br/ccivil_03/leis/l9609.htm>

Apache-2.0 is compatible with GPL-3.0 in one direction; it is not compatible with GPL-2.0-only. That is why the
components stay independent and the default commercial image does not carry GPL executables.
