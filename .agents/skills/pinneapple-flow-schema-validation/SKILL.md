---
name: pinneapple-flow-schema-validation
description: Validate a computational workflow graph schema.
license: Apache-2.0
---

# pinneapple-flow-schema-validation

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Check node inputs, output types and dependency order.
2. Reject unbound or inconsistent edges.
3. Evaluate the smallest connected flow before larger runs.

## Deliver

Validated graph and error diagnostics. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/flow_schema.md` — primary workflow and evidence.
- `src/pinneapple_flow/__init__.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
