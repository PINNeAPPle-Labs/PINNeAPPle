# LinkedIn post — walkthrough document

Post text to publish with `PINNeAPPle-walkthrough.pdf` (built by `scripts/program/linkedin_document.py`, figures by
`scripts/program/walkthrough_figures.py`).

---

**A guide to start with PINNeAPPle: from a drawing to a digital twin, in ten steps.**

Most physics-ML demos end where the interesting part begins — the surrogate fits, the plot is pretty, and nobody asks
what happens when the next case walks in.

So I wrote the walkthrough I wished existed when I started: ten steps in the order you actually do them, each with the
code that runs it and the output that code printed on the machine it ran on.

What is inside:

**1–2. Geometry.** A parametric plate that checks its own drawing — contours closed end to end, dimensions compared
with the distance they annotate, a STEP round trip that must measure the same. Then the same check the other way
round, on a DXF that arrives from a supplier with a contour that never closes: it names the entity, instead of a
mesher failing an hour later.

**3. Mesh.** The container and gmsh behind one name, with quality and conversion between formats, so a case does not
depend on which mesher the machine happens to have.

**4. Run the case, and read what the solver wrote.** OpenFOAM, CalculiX and FEniCSx behind one contract of six
methods, fields back in one schema with provenance naming the backend. A solver that is not installed reports
*blocked*, never a run that produced numbers.

**5. Train your surrogate.** One doorway to every registered architecture: build, train, predict, evaluate, save,
load, export — the same six verbs whether it is a Fourier operator or a graph network, and a refusal, with the
alternatives, when the model cannot take your data.

**6. Uncertainty.** A model somebody else trained, no dataset and no wrapper, behind the same framework: conformal
intervals, coverage measured. In the figure the interval delivers 0.905 against 0.9 asked for — and the verdict still
**rejects**, because the lower confidence bound (0.864) sits under the target. A point estimate that hits its target
is not evidence that it does.

**7. Verify before you sign.** VeriPhysics runs verification, validation and application acceptance stage by stage. A
check that could not run is NOT RUN, never a pass.

**8. Keep it alive as a digital twin.** State, prediction and assimilation in one object: observations arrive, the
state moves, the history it keeps is what the next step reads.

**9. Put it behind a boundary, then deploy.** A request is checked against the fields, the units and the fitted
envelope, and comes back as one of four outcomes — answered, fallback to the solver, abstained, rejected. A wrong unit
is refused, never converted quietly.

**10. Show it.** Blender, a self-contained browser page, or a Unity project that opens on the result with the field in
vertex colours.

Every block in the document is executed by the repository's own checker before it is allowed into a template, and
every figure is drawn from an object the library returned — a scene, a solver's arrays, a loss curve, a
`CheckReport`, a twin's history, or the process log of the run itself. Including the refusals: they are the part that
tells you the library is doing something instead of agreeing with you.

The full reference is 44 use cases, one per phase of the program, and it is a README, not a PDF nobody opens.

Code: github.com/PINNeAPPle-Labs/PINNeAPPle
Docs: github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/docs/program/usage/README.md
Site: pinneapple-labs.github.io

#PhysicsInformedML #ScientificComputing #CFD #DigitalTwin #Simulation #MachineLearning #UncertaintyQuantification
#OpenSource #Engineering

---

## Notes for posting

- The document is 20 pages: LinkedIn renders PDFs as a swipeable carousel, so the ten chapters read as ten slides.
- Numbers quoted come from the run that built it (coverage 0.905 vs 0.9 nominal, lower bound 0.864, verdict
  `reject`). Re-run `python scripts/program/usage_check.py` before quoting them again on another machine.
- For a shorter post, keep the first three paragraphs and the steps in bold.
