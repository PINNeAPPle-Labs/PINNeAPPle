---
name: pinneapple-debug
description: Diagnose a PINNeAPPle failure before changing the physics: import errors, missing extras, shape and unit mismatches, NaN losses, out-of-memory, missing solver prerequisites and the macOS OpenMP segfault. Use when something runs but does not work, or stops without a traceback.
license: Apache-2.0
---

# pinneapple-debug

**Route** — this is a cross-cutting entry point: `pinneapple-discover` answers what the library can do, `pinneapple-veriphysics` answers whether a result may be used, and a specific workflow has its own skill in the catalog.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Read the error and find the first frame inside library code; a failure reported by a trainer usually started in the data or the configuration.
2. Classify it, then follow the one branch that matches. Import or attribute error: `pp.info()` names the missing extra; a name that exists in a guide but not in the installed release is a version gap, so compare `pp.__version__` with the checkout ref. Shape, dtype or unit problem: audit the dataset, the coordinate frames and the field order before touching the model. NaN or diverging loss: check scaling, boundary rows and the baseline before the architecture. Out of memory: batch and grid first, then anything kept on the graph. `Segmentation fault: 11` with no traceback on macOS, after torch and xgboost load together: two OpenMP runtimes, and `pinneapple_core.runtime_env.check_openmp()` says which arrived first. Missing external solver: the bridge reports its prerequisite.
3. Reproduce with one command and a fixed seed, and keep the failing artefact — a fix that cannot be re-run is not a fix.
4. If the failure came from the repository gate, run `bash scripts/local_gate.sh` and read which stage failed. Fix the cause; never weaken the check to get green.

## Deliver

The failing command, the first library frame, the branch taken, and the measurement that proves the cause is the one you named. If the cause is environmental, give the dependency and the version that must change.

## Repository references

- `src/pinneapple_core/runtime_env.py` — the two-OpenMP diagnosis and its measurement.
- `src/pinneapple_core/onboarding/doctor.py` — what `pp.info()` and `pp.doctor()` actually check.
- `scripts/local_gate.sh` — the repository gate and its stages.
- `docs/api_stability.md` — which names a version gap can explain.
- `AGENTS.md` — what may not be silenced to make a failure go away.
