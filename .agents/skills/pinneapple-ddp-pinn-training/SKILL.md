---
name: pinneapple-ddp-pinn-training
description: Configure distributed data-parallel PINN training while preserving comparable physics checks.
license: Apache-2.0
---

# pinneapple-ddp-pinn-training

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect DDPPINNTrainer/DDPTrainerConfig, actual devices/process count and torch distributed environment.
2. Verify rank-aware data partition, seeds, synchronized metrics, checkpoint and single-process baseline.
3. Measure throughput on real hardware and preserve independent test/physics metrics; report actual CPU fallback instead of claiming GPU run.

## Deliver

DDP config, actual device/rank evidence, comparable runtime and physics checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/07_ddp_distributed.py` — primary workflow and evidence.
- `docs/program/usage/38-distributed-computing.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
