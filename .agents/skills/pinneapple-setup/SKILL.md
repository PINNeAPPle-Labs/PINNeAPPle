---
name: pinneapple-setup
description: Check that a machine is actually ready for PINNeAPPle and install only the extras the task needs. Use for a new environment, a missing optional dependency, a device or backend question, or when an agent has to state what it could not run here.
license: Apache-2.0
---

# pinneapple-setup

**Route** — this is a cross-cutting entry point: `pinneapple-discover` answers what the library can do, `pinneapple-veriphysics` answers whether a result may be used, and a specific workflow has its own skill in the catalog.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Establish what is installed, not what a guide says: `python -m pip show pinneapple`, `pp.__version__` and `git rev-parse HEAD` in the checkout. Record the pair, because the wheel and the branch disagree more often than not.
2. Run `pp.doctor(profile)` with the profile that matches the task — `start`, `cfd`, `research` or `enterprise` — and read what it reports missing. Each entry carries its own install line; install those, not every extra in the package.
3. Confirm the compute that is actually used: `pp.info()` reports the chosen device and the optional dependencies. A GPU present is not a GPU used, and a backend is confirmed by one small run, not by the device name.
4. On macOS, before mixing torch with a second OpenMP runtime (xgboost, some JAX builds), call `pinneapple_core.runtime_env.check_openmp()`: two libomp in one process segfault at the first parallel region, and the check raises `OpenMPConflict` naming the load order that decided it.
5. Write the environment into the deliverable — version, ref, extras, device — and list separately what remains impossible here.

## Deliver

A short environment block (installed version and ref, extras present and missing, device, external solvers available) plus the capabilities this machine cannot run, each with the dependency that would unblock it. A capability that appears in a guide but not in `pp.info()` is not available.

## Repository references

- `START_HERE.md` — what the repository expects from an environment, and its known limits.
- `src/pinneapple_core/onboarding/doctor.py` — the implementation of `pp.doctor` and its profiles.
- `src/pinneapple_core/runtime_env.py` — the OpenMP conflict check and what it measures.
- `AGENTS.md` — install conventions and what is never assumed.
