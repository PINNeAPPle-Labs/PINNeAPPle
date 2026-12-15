- **Docs:** `scripts/program/linkedin_document.py` builds a twenty-page walkthrough — a guide to start, in ten steps
  in the order a case goes: geometry, reading a drawing that arrived, mesh, the solver's output, the surrogate,
  uncertainty, verification, the twin, the serving boundary, and the viewer. Each step carries one verified code block
  and *that* block's output, and one figure drawn by `scripts/program/walkthrough_figures.py` from an object the
  library returned (a `Scene`, a solver's arrays, a loss curve, a conformal interval, a `CheckReport`, a twin history)
  or, where the honest picture is text, from the process log the run printed. The page follows the site palette and
  opens on a dark masthead; the post text is `docs/program/usage/linkedin-post.md`.
