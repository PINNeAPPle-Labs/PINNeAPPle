# Design studies as documents: templates, a sentence, and one Flow node

`pinneapple_analysis.design_study` describes a Physics AI study once, as a `pinneapple-design-study/v1` document, and
runs it once. The document says six things and nothing else: what kind of study it is (`optimize`, `surrogate`,
`pinn`, `inverse`, `twin`), what is varied, who evaluates it, what to achieve, how much may be spent, and what counts
as verified. This guide covers the two things a Studio needs beside the schema — **the studies that already exist as
documents** and **the way a sentence becomes one** — and the Flow node that runs either.

```python
from pinneapple_analysis.design_study import templates

templates.names()                       # the seven documents that ship with the library
study = templates.load_template("wing_vlm")
print(study.kind, study.evaluator.tool)  # optimize  vlm.wing_planform

run = templates.run_template("wing_vlm")   # bind the evaluator the document names and run it
print(run.status, run.trust["decision"])   # done  APPROVED
run.pareto[0]["params"], run.pareto[0]["verified"]
```

## The templates

Each one is a JSON file inside the package (`pinneapple_analysis/design_study/templates/`), so a user copies it,
edits it and runs it; a study that worked is saved back as one. Every template names its evaluator twice: the
`evaluator` section says what a report would say (`openfoam.external_flow`, `vlm.wing_planform`), and
`metadata.evaluator_ref` names the callable this repository can bind to it right now.

| Template | Kind | Evaluator | Runs here |
|---|---|---|---|
| `wing_vlm` | optimize | `vlm.wing_planform` (finite-wing model) | yes |
| `heatsink` | optimize | `convection.fin_array_laminar` (parallel-plate model) | yes |
| `polar_surrogate` | surrogate | `aero.thin_airfoil_polar` | yes |
| `beam_fdm` | optimize | `beam.euler_bernoulli_fdm` (finite differences) | yes |
| `slab_pinn` | pinn | `heat.slab_analytic` (analytic field, fitted by a PINN) | yes |
| `race_car_openfoam` | optimize | `openfoam.external_flow` (`ExternalFlow`: STL → snappyHexMesh → simpleFoam) | needs OpenFOAM |
| `stl_ffd_morph` | optimize | `openfoam.external_flow` on an FFD-morphed STL | needs OpenFOAM |

The five that run are the same studies `pinneapple_analysis.design_study.examples` builds in code; a test keeps each
document equal to its builder, so editing one without the other fails. The two that need a solver parse and describe
the study and say what they require — `templates.template_evaluator` refuses them with that requirement rather than
inventing an answer.

`templates.catalogue()` is what a wizard lists before opening anything: name, title, kind, tool, how many variables
and outputs, whether it runs here, and the document's digest.

## A sentence

`study_from_text` reads a sentence, finds the template it is about, and fills only the fields the sentence states —
a speed for a condition, a percentage for a limit, a sense for an objective. Everything else keeps the template's
value, and the draft says which is which.

```python
from pinneapple_analysis.design_study.text import study_from_text

draft = study_from_text("Minimise the drag of the wing, keeping the mass within 5 % of the reference")
draft.template                              # 'wing_vlm'
draft.provenance["constraints"]             # 'stated'
[c.describe() for c in draft.study.constraints]
# ['lift coefficient >= 0.55', 'mass_kg <= 1.05 x baseline']
```

The rules that matter, because they are the ones a wrong number comes from:

* a percentage binds to the output **it follows**, not to one mentioned earlier in the sentence;
* "10 % less mass" is `0.9 × baseline` and "3 % more mass" is `1.03 × baseline`; "within 5 %" is a tolerance and
  reads `1.05 × baseline`;
* a number lands in a condition only when the sentence names that condition's word ("speed 40 m/s") or when exactly
  one condition ends in that unit ("40 m/s"); a unit three conditions end in ("0.2 m") binds nothing;
* a number that binds to nothing is kept in the draft with its quote and reported as `unused` — it is never dropped
  in silence, and never guessed into a field;
* a sentence the library has no template for, or one that fits two, is refused with the templates that exist.

The numbers are read by `pinneapple_design.intent.parse.find_quantities`, the parser `pinneapple_intent.compile`
already uses for text-to-simulation: one parser, two consumers. A model can be plugged in behind `extractor` (anything
with `extract(text, schema) -> dict`), and whatever it proposes is re-validated; the deterministic pass runs with no
network and no model at all.

## The Flow node

`design.study` takes exactly one of three inputs — the document (`study`), a `template` name, or a `sentence` — runs
the study and reports the answer: the verdict and the trust decision, the Pareto front as a table with each member
marked measured or predicted, the rejected designs with the reason, and, for a sentence, every number it read under
`read.<field>`. A hand-written document is refused there with the tool it names: the node binds the evaluator a
template carries, and it does not invent the one a document asks for.

```python
flow.add("study", "design.study", {"sentence": "Minimise the drag of the wing, keeping the mass within 5 %"})
```

## What this pass does not do

* the evaluator of a hand-written document has to be bound by the caller (`run_study(study, evaluator)`); only the
  templates bring their own;
* `inverse` and `twin` studies are described by the schema and refused by `run_study` with what is missing;
* the race-car and STL templates are documents, not runs: they need OpenFOAM on the machine, and no test executes them;
* the text reading is deterministic and covers the vocabulary the templates use; it is not a general-purpose
  natural-language reader, and it says so by refusing rather than by filling a field it did not understand.
