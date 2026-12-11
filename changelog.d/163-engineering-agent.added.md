- **Engineering agent over the platform's typed APIs** (#163): `pinneapple_agent` takes a request in words to a
  validated report, calling six typed tools — `problem`, `simulate`, `train`, `optimize`, `validate`, `report` — each
  one over an API the library already owns: `pinneapple_intent.compile_study` for the contract,
  `pinneapple_intent.run_study` for the solver ladder, its surrogate rung for the fit, the closed form plus the solver
  for the design search, and `pinneapple_analysis.trust.trust_report.TrustReport` for the decision. Every call is
  checked against a schema (unknown tool, unknown argument, wrong type, unmet prerequisite are refused before it runs)
  and logged with its inputs, its whole output and the decision it declared, to `calls.jsonl` next to the report. The
  report has no `decision` field: it is a computed property read from the validation and the call log, so a step whose
  checks failed, a required tool that did not run and a number no tool returned all end in `REVIEW` — the trust layer
  decides and the report narrows it, never widens it. Two planners over the same toolbox: deterministic
  (`EngineeringPlanner`, no model, fully testable) and the library `LLMStepPlanner` with the required steps enforced
  afterwards. `run_agent(...)` is the entry point, `python -m pinneapple_agent "<request>" --out DIR` the same from
  the shell.
