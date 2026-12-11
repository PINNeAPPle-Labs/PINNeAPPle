# Text to simulation, text to Physics AI

`pinneapple_intent` turns a sentence into a physics study that can be run, checked and replayed. It is the entry point
the library did not have: `pp.design` designs a part, `pp.recommend` suggests a preset, `pinneapple_flow.plan`
proposes a graph of library calls — this one compiles the request into a **typed, versioned contract**, runs the
fidelity ladder against real solvers, decides with the library's own trust rule, and writes the files that let
someone else reproduce the run without an agent.

```python
import pinneapple as pp

run = pp.study("a 12 mm steel wall with k = 200 W/mK, 300 degC inside and air at 25 degC outside with h = 12 W/m2K")
print(run.summary())
# Steady heat conduction through a wall, cooled by convection: cold_face_temperature = 572.953 K (APPROVED); 6/6 ...
run.files["report"]        # report.md, next to contract.json, run.json and trust.md
```

```python
pp.study("a heat sink for a 40 W chip")     # -> a contract with status needs_clarification and its questions
pp.study("a 20 mm pipe, 3 m long, carrying 0.5 L/min of water, viscosity 1 mPa*s")
pp.study("a cantilever beam 0.5 m long with E = 210 GPa, 20 mm deep, carrying 500 N at the tip")
pp.study("a cantilever beam 0.5 m long with E = 210 GPa carrying 500 N",
         answers={"height": "20 mm"})       # answer the question and run
```

```bash
pinneapple-intent families
python -m pinneapple_intent run "a 20 mm pipe, 3 m long, carrying 0.5 L/min of water, viscosity 1 mPa*s" --out runs/pipe
python -m pinneapple_intent replay runs/pipe --strict
```

## What it answers with

`compile_study` returns one of two objects, and never a guess:

| object | when |
|---|---|
| `StudyContract`, `status == "ready"` | every critical value is stated, answered, or defaulted with a source |
| `StudyContract`, `status == "needs_clarification"` | a critical value nobody gave: `contract.questions` lists what is missing, and the runner refuses to run it |
| `OutOfScope` | nothing covers the request. `kind` is `refused` (weapons), `needs` (with what would be required) or `no_template` (the families that do exist are listed) |

`text-to-science` is recognised and refused with what it would need: the literature stage (search, cite, compare
published results) is not part of this release, and saying so is better than pretending a simulation is a paper
reproduction.

## The contract

`StudyContract` (`pinneapple.study/1`) is the whole capability. It carries the sentence, the family, the equations,
the assumptions, the limitations, the references, the ladder, and every value with its provenance:

| provenance | meaning |
|---|---|
| `stated` | the user wrote it; `quote` is the text it was read from |
| `answered` | given in reply to a follow-up question |
| `defaulted` | the family filled it; `source` says from where (a datasheet, a convention, a fixed dimension) |
| `missing` | nobody gave it and there is no safe default — this is what becomes a question |

`contract.id` is the SHA-256 of the document without its timestamp, so two compilations of the same sentence share an
id and a run can be tied to the exact contract that produced it. `contract.write(path)` / `StudyContract.read(path)`
round-trip through JSON.

## The fidelity ladder

Every family runs the same shape of study, from cheap-and-exact to expensive-and-approximate:

| rung | what it is |
|---|---|
| `analytic` | the closed form, with its assumptions stated and its reference cited |
| `numerical` | a real solver in the library, on the case's own geometry |
| `convergence` | the same solver on a coarse and a fine grid, so the discretisation error is **measured**, not assumed |
| `surrogate` | `physics_ai` mode only, in one of two kinds: `response_surface` (a sweep through the solver, a regression fitted to it, and its error on designs held out of the fit) or `field` (a model of the solution field itself, compared with the alternatives at equal budget and held to the physics gates — see [the field rung](#the-field-rung)) |

The grid spacing is derived from the case (`family.spacing(contract, rung)`), not fixed: a grid that does not resolve
the section is the most common reason a solver appears to "disagree" with a closed form it should reproduce.

## The field rung

`pp.study(text, mode="physics_ai", surrogate_kind="field")` — or `--surrogate field` on the command line — trains a
model of the **field** the solver produced instead of a regression on one scalar, and reports the comparison that
makes it a result:

1. the solver's solution is exported as a `PhysicsDataBundle` (`pinneapple_intent.field.FieldSweep`): one field per
   design, on one common coordinate, with the governing equation and the Dirichlet condition the gates read;
2. every candidate (`ridge`, `mlp`, `fno`, `pinn`) is trained on it **at equal budget** through
   `pinneapple_arena.regimes.run_regime_arena` — one split shared by every method and seed, the same optimiser steps,
   the same stopping rule, the model seed varied while the data is not;
3. each prediction is scored on designs held out of its fit and put through
   `pinneapple_veriphysics.surrogate_gates`: the relative L2, the Dirichlet face, the equation's residual, and whatever
   the family adds (the wall's conduction/convection balance, for instance);
4. the rule is stated in the report and enforced: **the lowest held-out error among the candidates that kept the
   physics**. A model that is close in L2 and breaks the equation is reported with its numbers and is not the answer;
   when none is eligible the study is `REVIEW`.

The residual limit is twice the residual of the solver's own fields, measured in the same run and reported as the
first row of the table: a prediction is compared against the discretisation error of the data it learned from, because
a gate the reference itself cannot pass decides nothing.

On the heat wall (40 thicknesses, 16 cells across each, 150 optimiser steps, 2 seeds) the table is:

| method | held-out relative L2 | residual | balance | fit time | selected |
|---|---|---|---|---|---|
| the solver's own fields | — | 0.104 (the floor) | 3e-4 | — | — |
| ridge (96 parameters) | 6.9e-4 | pass | pass | 0.26 s | yes |
| MLP (10 008) | 4.6e-3 | **fail** (0.6) | **fail** | 0.08 s | — |
| FNO (30 145) | 1.2e-2 | **fail** (2.7) | **fail** | 0.75 s | — |
| PINN (12 737) | 4.0e-2 | **fail** | **fail** | 0.62 s | — |
| response surface (the cheap rung) | — | — | — | 0.30 s | — |

The honest reading: on this family the linear-in-the-design model wins, the neural candidates are close in L2 and
break the equation, and the cheap rung's answer to the study's own question (the cold-face temperature, 2.3e-6
relative) is within a factor of seven of the field model's (3.0e-7) at the same cost. That is a measurement, not a
preference — the rung reports it either way, and on a family whose field carries more structure the order can be the
other one.

## The checks and the decision

`family.compare(measurements)` produces the cross-rung checks — the solver against the closed form, the quantity of
interest under refinement, the surrogate on held-out designs — and each rung contributes its own (energy balance,
equilibrium of the discrete system, the Reynolds number against the model's range). They are turned into
`pinneapple_analysis.trust.trust_report.Check` objects and decided by `TrustReport`, so a study and a model deployment
answer to the same rule: a failed critical check is `REJECT`, a failed non-critical one is `REVIEW`, and a rung that
did not run lowers coverage instead of passing silently.

The checks that carry criticality: the solver against the closed form, the change under refinement, the slenderness
range Euler-Bernoulli applies to, and the Reynolds number where the laminar law holds. A study that asks for
5 L/min through a 20 mm pipe is **rejected**, because the answer it would compute is the answer to a different
problem.

## Replay

```python
from pinneapple_intent import replay

result = replay("runs/pipe")             # re-runs contract.json and compares every recorded number
print(result.summary(), result.differences, result.integrity)
```

The replay compares the contract's hash with the one the run recorded (catching a contract edited after the run),
re-runs the same ladder with the same seed, and reports every output that did not come back the same. It needs the
run folder and nothing else: no agent, no sentence, no network.

## The installed families

| family | quantity of interest | analytic rung | numerical rung |
|---|---|---|---|
| `heat_wall` | cold-face temperature [K] | series resistance (Incropera & DeWitt ch. 3) | `pinneapple_simulation.immersed.solve_heat` |
| `laminar_pipe` | pressure drop [Pa] | Hagen-Poiseuille | finite differences on the radial momentum balance |
| `cantilever_beam` | tip deflection [m] | Euler-Bernoulli, plane strain | `pinneapple_simulation.immersed.solve_elasticity` |

## Writing a family

A family is the unit a new domain plugs in with. Subclass `StudyFamily`, set the declaration, implement `evaluate`:

```python
from pinneapple_design.intent.spec import Slot
from pinneapple_intent import Measurement, StudyFamily, check, register
from pinneapple_intent.family import ANALYTIC, NUMERICAL


class MyCase(StudyFamily):
    name = "my_case"
    title = "What it answers"
    domain = "heat transfer"
    objective = "the quantity of interest"
    qoi = "my_quantity"
    qoi_unit = "K"
    qoi_label = "the quantity"
    keywords = {"my": 1.0, "words": 0.8}
    equations = ("the governing equation",)
    assumptions = ("what the closed form assumes",)
    limitations = ("what this study does not cover",)
    references = ("the source of the closed form",)
    slots = (Slot("my_input", "my input", unit="m", keywords=("input",), critical=True,
                  question="What is my input?"),)

    def analytic_label(self):
        return "the closed form"

    def evaluate(self, rung, contract, *, workdir=None, options=None):
        value = contract["my_input"] * 2.0
        return Measurement(rung=rung, outputs={self.qoi: value}, units={self.qoi: "K"},
                           checks=[check("the value is finite", value == value)])


register(MyCase())
```

Then `pp.compile_study("... words ...")` selects it and `pp.study(...)` runs its ladder. Two rules a family cannot
break, because the report is built from them:

- **Never invent a number.** A value comes from a closed form, a solver call, a cited reference, or the contract.
- **Never return a rung without its checks.** A number without the checks that make it a result is not a result.

## Text to science: from a source to a reproduced number

`compile_study(..., mode="science")` still answers `needs` with a reason, because a sentence alone cannot be checked
against anything. Given the source, `pinneapple_intent.science` does the work:

```python
from pinneapple_intent import science

src = science.Source.from_path("paper.txt")          # or .pdf, with pypdf installed
contract = science.compile_reproduction("reproduce the Nusselt number", src)
run = science.run_reproduction(contract, out_dir="runs/nusselt")
run.decision                                          # 'APPROVED' only if every claim was checked and agreed
```

What makes the answer trustworthy is what it refuses:

- a claim is read with the character span it came from, and a span that no longer holds its quote
  (`quote == text[start:end]`) refuses the run instead of answering;
- the value comes from a call this library names — `pinneapple_physics.closed_form.heat_exchanger.gnielinski` for the
  fully developed laminar Nusselt number, `...pipe_flow.laminar` for the laminar friction factor — and the registry
  records the range that call was measured over, so a claim outside it is `out_of_validity`, not agreement;
- a number that matches while the assumptions do not is reported in those words: 3.66 is the constant-wall-temperature
  value and 4.36 is the constant-heat-flux one, so a sentence that omits the assumption is a coincidence, not a
  reproduction;
- a condition the source never states is a question, never a default;
- the tolerance is the precision the source printed (3.66 → ±0.005), so the difference is reported even when it passes;
- `replay` re-checks the source hash before re-reading a claim — a reproduction against a different document is not a
  reproduction, and it says so.

## What this does not do yet

- **Retrieval, hypothesis generation, and any judgement about the paper** are out of scope on purpose: they help a
  human choose a source and do not make a claim verifiable.
- The reader is deterministic and narrow: a sentence becomes a claim only when it names a quantity the registry knows
  and prints a number for it. Two quantities are registered today; each new one is an entry with a real call, a
  validity range and the assumptions that call makes.
- The `field` surrogate rung is wired for one family so far (the heat wall), and its candidates are the ones
  `pinneapple_analysis.surrogate.methods` trains — a PINN, an FNO, a DeepONet and two classical fits. SIREN and the
  rest of the `pinneapple_neural` registry are reachable through `pinneapple_arena.pointwise`, which is a different
  protocol (equal epochs, no equal-compute budget) and is not what this rung runs.
- Three families ship. The registry makes a fourth a module, not a rewrite, but the physics of each one is real work:
  every rung needs a closed form and a solver that can be checked against it.
