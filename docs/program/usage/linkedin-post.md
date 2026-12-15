# LinkedIn post — walkthrough document

Post text to publish with `PINNeAPPle-walkthrough.pdf` (built by `scripts/program/linkedin_document.py`).

---

Most physics-ML demos answer one question: does the surrogate fit the training data?

The question an engineer actually asks is the other one: **when should I trust this number enough to sign it?** That
is what PINNeAPPle is built around, and it is what this document shows — nine things the library does, each with the
code that does it and the output that code printed on the machine it ran on.

Inside, one chapter each for:

→ **Training a surrogate** — one doorway to the 108 registered architectures: build, train, predict, evaluate, save,
load, export. A model that cannot take your data is refused before it is built, with the reason and the alternatives.

→ **Running a simulation and reading what it wrote** — OpenFOAM, CalculiX and FEniCSx behind six methods, fields back
in one schema with provenance naming the backend. A solver that is not installed reports *blocked* in the probe's own
words, never a run that produced numbers.

→ **Uncertainty on a prediction from a model you did not train** — a plain `torch.nn.Module`, no dataset, no wrapper.
Split conformal, coverage measured: 0.905 delivered against 0.9 asked for, and the verdict still **rejects** because
the lower confidence bound (0.864) sits under the target. A point estimate that hits its target is not evidence that
it does.

→ **VeriPhysics** — verification, validation and application acceptance, stage by stage. A check that could not run is
NOT RUN, never a pass.

→ **Generate CAD / read a drawing** — the drawing check finds a contour that never closes and names the entity,
instead of a mesher failing an hour later.

→ **Build a mesh and read it back**, **create a digital twin**, and **send the result to Blender or to a browser**
carrying the field and the palette.

Every code block in the document is executed by the repository's own checker before it is allowed into a template, so
what you see is measured rather than illustrated — including the refusals, which are the part that tells you the
library is doing something instead of agreeing with you.

The full reference is 44 use cases, one per phase of the program, in `docs/program/usage/` — and it is a README, not a
PDF nobody opens.

Code: github.com/PINNeAPPle-Labs/PINNeAPPle
Site: pinneapple-labs.github.io

#PhysicsInformedML #ScientificComputing #CFD #DigitalTwin #Simulation #MachineLearning #UncertaintyQuantification
#OpenSource #Engineering

---

## Notes for posting

- The document is 14 pages: LinkedIn renders PDFs as a swipeable carousel.
- Numbers quoted above come from the run that built the document: `100 of 108 build and answer` (phase 12), coverage
  `0.905` with lower bound `0.864` (phase 20). Re-run `python scripts/program/usage_check.py` before quoting them
  again on a different machine.
- If a shorter post is wanted, keep the first two paragraphs and the three arrows marked **surrogate**, **simulation**
  and **uncertainty**.
