---
name: pinneapple-ddp-pinn-training
description: Configure distributed data-parallel PINN training while preserving comparable physics checks.
license: Apache-2.0
---

# pinneapple-ddp-pinn-training

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect DDPPINNTrainer/DDPTrainerConfig, actual devices/process count and torch distributed environment.
2. Verify rank-aware data partition, seeds, synchronized metrics, checkpoint and single-process baseline.
3. Measure throughput on real hardware and preserve independent test/physics metrics; report actual CPU fallback instead of claiming GPU run.

## Deliver

DDP config, actual device/rank evidence, comparable runtime and physics checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/07_ddp_distributed.py` — primary workflow and evidence.
- `docs/program/usage/38-distributed-computing.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
