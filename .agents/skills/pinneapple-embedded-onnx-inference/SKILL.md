---
name: pinneapple-embedded-onnx-inference
description: Export a physics-aware ONNX inference graph and measure its runtime and residual flags on a target device.
license: Apache-2.0
---

# pinneapple-embedded-onnx-inference

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect EmbeddedSpec/Runtime/export/graph_summary and supported shapes.
2. Record graph opset, model/residual assumptions and input sensor contract; compare native/exported predictions and invalid/OOD sensor flags, measure latency/throughput on actual target with warmup.
3. Keep deployment/control claims within measured scope.

## Deliver

Export/parity and flag tests, target hardware latency, resource and fidelity limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/embedded_inference.md` — primary workflow and evidence.
- `examples/embedded/embedded_inference.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
