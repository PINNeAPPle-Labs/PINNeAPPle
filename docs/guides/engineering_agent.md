# The engineering agent: a request, six typed tools, one report the trust layer signs off

`pinneapple_agent` runs one engineering request end to end and hands back a report whose decision was not written by
the agent. It is the Phase 7 agent of `docs/strategy/STRATEGY_PHYSICS_AI.md` built on the APIs the library already
has — the intent compiler and the study ladder of `pinneapple_intent`, the surrogate rung, the design search and
`pinneapple_analysis.trust.trust_report.TrustReport` — instead of on a new agent framework.

```python
import pinneapple as pp

run = pp.engineering_agent(
    "a 12 mm refractory wall, k = 0.5 W/mK, 300 degC inside, air at 25 degC outside, h = 12 W/m2K; "
    "how thin can it be and still keep the cold face at or below 60 degC?",
    out_dir="runs/wall", mode="physics_ai")
print(run.summary())      # APPROVED: 6 tool calls, 9/9 checks passed, 4.6 s
run.decision              # APPROVED | REVIEW | REJECT
run.calls.lines()         # one line per call, with the decision it declared
```

From the shell: `python -m pinneapple_agent "<request>" --out runs/wall [--physics-ai] [--optimize] [--json]`, and
`--tools` prints the schema of every tool.

## The six tools

| tool | what it calls | what the trust layer does with it |
|---|---|---|
| `problem` | `pinneapple_intent.compile_study`: a sentence becomes a typed contract with the provenance of every value | a value nobody gave becomes a question, never a number |
| `simulate` | `pinneapple_intent.run_study`: the closed form, the immersed solve and the refinement | the solver against the closed form and against refinement, both critical |
| `train` | the surrogate rung: a sweep through the solver, a regression fitted to it, its error on held-out designs | a non-critical check: a surrogate that misses reviews the study, it does not pass it |
| `optimize` | a search over one design value on the closed form, then a solve **at that value** | the solver at the reported design, critical: the number the report recommends is the solver's |
| `validate` | `TrustReport` over everything the run recorded | owns the decision: a contradicted critical check rejects, any other contradicted check reviews |
| `report` | `EngineeringReport`, written from the log | has no decision field: the decision is computed from the validation and the log |

Nothing in the toolbox changes the boundary conditions, the limits or the tolerances: the tools take a request, a
mode and, at most, a design question. The rest comes from the request and from the family's own declared physics.

## Every call is typed and logged

Each tool declares its schema — one `Param` per argument with its kind, its unit and its closed set of values — and
`Registry.check` refuses, before anything runs, an unknown tool, an unknown argument, an argument of the wrong type,
a missing required argument, and a step whose prerequisite has not run. A refusal is recorded as a failed call, never
skipped silently.

Every call is one line of `calls.jsonl`, with its inputs, its whole output and the decision it declared:

```json
{"step": 3, "tool": "optimize", "inputs": {"prefer": "smallest", "limit": 333.15, "limit_sense": "at_most"},
 "ok": true, "decision": "confirmed", "seconds": 0.01,
 "output": {"variable": "thickness", "value": 0.2857, "shown": "285.7 mm",
            "analytic_qoi": 333.15, "solver_qoi": 347.29, "relative_error": 0.0424, "meets_limit": true, "...": "..."}}
```

`run.calls` is the same list as objects; `report.md` prints it as the table "What the agent did".

## The decision cannot be talked into APPROVED

`EngineeringReport` has no `decision` field. The decision is a property:

1. the validation step's `TrustReport.decisao` — the library's rule, unchanged;
2. narrowed, never widened: a required tool that did not run, a call that failed, or a number in the report that no
   tool returned turns `APPROVED` into `REVIEW`;
3. `report.blockers` lists every reason, the trust layer's own first.

So the sequence of calls cannot matter: a model that plans `problem → simulate → report` and skips `validate` gets a
report, and the report says `REVIEW` with the missing step as the reason. A study whose solver misses the closed form,
or whose laminar law was applied above `Re = 2300`, comes back `REJECT` because the family's own critical check
contradicted — see `docs/guides/intent_to_study.md` for what those checks are.

## Two planners, one toolbox

* `EngineeringPlanner` (default) — deterministic, no network: `problem → simulate → [train] → [optimize] → validate →
  report`, with the optional steps decided from the request (`mode="physics_ai"`, and a design question read by
  `read_design`: "how thin can it be … at or below 60 degC").
* `LLMStepPlanner` (the library's, with `provider=` or `llm=`) — the model chooses each next step from the same
  toolbox, with the same schema refusals; the required steps are enforced by the report afterwards, not by trusting
  the plan.

The model plans; the deterministic compiler, the solvers and the trust layer check and decide.

## What it does not do

* It does not carry a result further than the family's own limitations: they are printed in the report.
* It does not invent a benchmark result. The demo cases are the library's own families (a wall, a pipe, a beam), and
  every number in the report is one a tool returned.
* It does not pick a solver or a mesh for a new kind of physics: a request outside the installed families is refused
  with what it would need, and `docs/guides/intent_to_study.md` shows how to add a family.
