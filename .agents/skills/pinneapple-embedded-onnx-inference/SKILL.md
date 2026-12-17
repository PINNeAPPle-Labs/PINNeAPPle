---
name: pinneapple-embedded-onnx-inference
description: Export a physics-aware ONNX inference graph and measure its runtime and residual flags on a target device.
license: Apache-2.0
---

# pinneapple-embedded-onnx-inference

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect EmbeddedSpec/Runtime/export/graph_summary and supported shapes.
2. Record graph opset, model/residual assumptions and input sensor contract; compare native/exported predictions and invalid/OOD sensor flags, measure latency/throughput on actual target with warmup.
3. Keep deployment/control claims within measured scope.

## Deliver

Export/parity and flag tests, target hardware latency, resource and fidelity limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/embedded_inference.md` — primary workflow and evidence.
- `examples/embedded/embedded_inference.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
