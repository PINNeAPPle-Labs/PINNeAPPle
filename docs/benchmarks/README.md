# Release benchmark evidence

Generate a versioned report from measured JSON records:

    python scripts/benchmark_release_report.py --version 1.0.2 --output docs/benchmarks/1.0.2.md evidence/*.json

Each JSON file must contain case, framework, metric, value, unit, seed, hardware, command, commit, environment, protocol and status. Failed runs use status=failure, value=null and an error field. Paper reproductions additionally supply reference and tolerance (absolute). Retain raw logs and datasets separately and identify them in the protocol. Do not compare unlike metrics or hardware.

## Reproduction tracking

| Case | Paper target | Measured | Tolerance | CI |
|---|---|---|---|---|
| X-TFC | Pending extraction | Pending | Pending | Pending |
| Gated X-TFC | Pending extraction | Pending | Pending | Pending |
| De Florio 2024 | Pending extraction | Pending | Pending | Pending |
| Schiassi 2020 | Pending extraction | Pending | Pending | Pending |

Cross-framework targets: the reference operator framework, the reference operator framework-Sym, a reference PINN library and a reference operator library. Run five matched seeds with held-out cases and identical data splits; report failures and baseline wins. No measurements are asserted here.

JOSS pre-review #11407 was declined at editorial screening; independent research adoption and documented impact are needed before resubmission.
