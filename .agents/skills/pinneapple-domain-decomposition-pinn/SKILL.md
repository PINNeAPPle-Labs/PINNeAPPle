---
name: pinneapple-domain-decomposition-pinn
description: Use domain-decomposition PINNs with overlapping subdomains and checked interface continuity.
license: Apache-2.0
---

# pinneapple-domain-decomposition-pinn

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect DomainDecompositionPINN partition/train, ensure full coverage and declared interface conditions; specify each subdomain geometry and forcing/boundaries.
2. Compare overlap predictions and flux continuity against reference, report training cost and subdomain failure; do not assume example's approximate reference is exact.

## Deliver

Subdomain/overlap map, interface jump/flux residual, reference accuracy and cost. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/04_domain_decomposition.py` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
