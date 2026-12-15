---
title: "a commercial multiphysics platform bridge through MPh (parameter sweeps → dataset)"
labels: [enhancement, interop]
---

**Who has it:** a commercial multiphysics platform 6.3/6.4 surrogate training, Model Manager; MPh (MIT, community) drives a commercial multiphysics platform's Java API from Python.

**What PINNeAPPle already has:** Nothing beyond mentions in the tool-recommendation tables.

**Proposal:** Optional bridge: open .mph, set parameters, solve, export scalars and fields to UPD/xarray; reuse the DOE samplers.

**Acceptance (rule D1 — independent reference):** Skipped without a a commercial multiphysics platform licence; with one, a parametric sweep of a shipped tutorial model reproduces a commercial multiphysics platform's own table to 1e-9.

**Origin:** mapping 2026-10-12: a commercial multiphysics platform
