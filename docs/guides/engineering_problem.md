# The engineering problem: requirements, citations and the evidence for each

`pinneapple_intent.engineering` keeps the engineering problem around a study: what was asked for, the page it was
asked on, the physics that implies, and — for every requirement — the simulation, metric and artifact that answer it.
It is the document a reviewer signs, and it is versioned (`pinneapple.engineering`, `schema_version: 1`) so a filed
problem stays readable after the library moves.

It does not re-model anything the library already has. The study is a `StudyContract` (by id), the run is its
`StudyRun` (by the metrics it measured), the validation is a VeriPhysics `ValidationCase` (by `case_id`), and the
units come from `pinneapple_data.physical_units`. What this adds is the *requirement* — a bound, the sentence it came
from, and the state it is in when nobody has bounded it yet — and the *trace* that ties one to the other.

## A worked example, with the numbers

The customer's spec says the cold face of a furnace wall stays below 90 °C. The study is the heat-wall family.

```python
import pinneapple_intent as I
from pinneapple_intent.engineering import Bound, Citation, EngineeringProblem, Requirement, Trace

WALL = "a 12 mm steel wall with k = 200 W/mK, 300 degC inside and air at 25 degC outside with h = 12 W/m2K"
contract = I.compile_study(WALL)                      # pinneapple_intent, unchanged
run = I.run_study(contract, out_dir="tl1")            # writes contract.json, run.json, report.md, trust.md

problem = EngineeringProblem(title="Forno TL1 - parede", goal="a face fria fica segura")
problem = problem.with_requirement(Requirement(
    "REQ-001", text="the cold face shall stay below 90 degC",
    name="cold_face_temperature", relation="max", limit=Bound(90, "degC"),
    citations=(Citation("Forno TL1 spec", "§4.2, p. 7", "the cold face shall stay below 90 degC", "2026-12-09"),)))
problem = problem.with_run(run, traces=[Trace("REQ-001", "SIM-heat_wall", "cold_face_temperature", "report")])
```

Forward — from the requirement to the evidence:

```python
(evidence,) = problem.evidence_for("REQ-001")
evidence.satisfied          # False
evidence.metric.value       # 572.953 K, from the convergence rung
evidence.message
# 'REQ-001 requires cold_face_temperature <= 90 degC; SIM-heat_wall (convergence) reports
#  cold_face_temperature = 572.953 K, 209.803 K above the upper bound: NOT satisfied'
```

Backward — from the artifact to the requirements it claims to satisfy:

```python
[artifacts for the requirement]   problem.artifacts_for("REQ-001")            # ['tl1/report.md']
[requirements for the artifact]   [r.requirement_id for r in problem.requirements_for_artifact("report")]   # ['REQ-001']
```

`problem.report()` prints the whole thing as Markdown: one row per requirement with its bound, its citation, the
metric that answers it and the artifact that carries it, then the conflicts and what is still unresolved.

## Conflicts

`problem.conflicts()` returns every pair of claims that cannot both hold, with both sides and both numbers:

```
REQ-001 requires cold_face_temperature <= 90 degC and REQ-002 requires cold face temperature >= 120 degC:
on cold_face_temperature both cannot hold -- REQ-002 forces at least 120 degC while REQ-001 allows at most
90 degC, 30 degC apart
```

Three kinds, and no more:

| kind | what it catches |
|---|---|
| `bounds` | two bounds on one quantity whose intervals do not intersect, including a single `between 10 mm and 2 mm` whose lower bound is above its upper |
| `units` | two requirements on one quantity written in different dimensions — `12 mm` and `3 kg/s` are not two limits, they are two mistakes |
| `trace_units` | a metric offered as evidence that is not the dimension the requirement bounds, so a thermal resistance cannot answer a temperature |

Two bounds in the *same* direction (`<= 90 degC` and `<= 65 degC`) are deliberately not a conflict: the tighter one
wins, which refines the claim instead of contradicting it.

A conflict is reported, never raised. A contradictory specification is a real state of a real project; refusing to
load it would only hide it.

## Requirements that are not bounded yet

A requirement that exists and cannot be checked is explicit, not missing and not guessed:

```python
problem = EngineeringProblem.from_text("""
    REQ-005  the unit shall be quieter than the previous one  [§5]
""", document="spec")
problem.requirement("REQ-005").status      # 'unresolved'
problem.requirement("REQ-005").question    # why the reader could not bound it
problem.notes                              # 'line 2: not parsed into a bound (...); kept as REQ-005'
```

`status="unresolved"` may not carry a limit — a bound on an unresolved requirement would be a guess — and
`problem.unresolved()` lists them while `problem.coverage()["unresolved"]` counts them.

## The adapters

| from | to | what it reads |
|---|---|---|
| YAML / JSON | `EngineeringProblem.read(path)` / `from_dict` | the whole document, migrating older `schema_version` on the way in |
| text | `EngineeringProblem.from_text(text, document=..., page=...)` | **one requirement per line** (see below) |
| a study | `EngineeringProblem.from_study_contract(contract)` | equations, assumptions, limitations, references and the fidelity ladder, out of the contract |
| a run | `Simulation.from_run(run)` | the metrics each rung measured, with their units, and the files it wrote |
| a validation | `Simulation.from_case(case)` | the check verdicts by `check_id` and the reference errors in percent |
| a draft | `EngineeringProblem.from_problem_spec(spec)` | the free-text constraints of a `ProblemSpec`, migrated |

The text form, and exactly what it parses:

```
REQ-004  max  cold_face_temperature  90 degC  [§4.2, p. 7]  "the cold face shall stay below 90 degC"
REQ-005  min  wall_thickness  12 mm  [§2.1]
REQ-006  between  wall_thickness  12 mm and 20 mm  [§2.2]
```

`max`/`<=`/`at most`, `min`/`>=`/`at least`, `=`/`equals`, `between ... and ...`; the trailing `[...]` is the locator
and the quoted words are the citation's quote. **It does not read PDFs** — extract the text first (`pdftotext
-layout`), pass the page with `page=`, and the citation records the page hash so the quote can be found again. It does
not read tables, units spelled in words (`ninety degrees Celsius`), or a line stating two bounds; every line it could
not bound becomes an `unresolved` requirement and is listed in `problem.notes`.

## Versions and migration

The document says `schema: pinneapple.engineering` and `schema_version: 1`. Migration is forward-only and is a single
function, `EngineeringProblem.migrate(doc)`:

* **version 0** is the shape this repository already produces: requirements as free text with no unit, no relation
  and no citation — exactly `ProblemSpec.physics.constraints` and `ProblemSpec.assumptions` today.
  `from_problem_spec` builds that document and returns the migrated one, so the draft path *is* the migration path
  and the two cannot drift. Every line becomes `status="unresolved"`; **no bound is invented**;
* **version 1** is this module;
* a **newer** version is refused with the versions this library reads.

`problem.migrations` records what the migration decided
(`"v0 -> v1: 2 free-text requirement(s) migrated with status 'unresolved'; no bound was invented"`), so a reader can
tell a parsed requirement from a line of prose nobody has bounded yet.

## What it will not do

It does not run anything: a simulation enters from a run that already happened or a case that was already assessed,
and whether a check passed is copied from the thing that ran it, never recomputed here. And it does not replace the
rest of the library: `StudyContract` still owns the study, `pinneapple_veriphysics` still owns the verdict,
`pinneapple_analysis.design_study` still owns the optimisation wire format. This document indexes them.

## Where the example lives

The example is the docstring at the top of `pinneapple_intent/engineering.py` and the tests in
`tests/test_engineering_schema.py`, which run the heat wall end to end and assert the numbers above. It is not an
`examples/` folder: that gate (`scripts/check_experiment_manifests.py`) is red on `main` with ten pre-existing
problems, and adding a folder that cannot pass it would make the count eleven.
