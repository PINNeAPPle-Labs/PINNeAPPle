- **`pinneapple_intent.science`**: text to science, from a source to a reproduced number (#1862).
  `science.Source.from_path` reads a text file (or a PDF, with `pypdf`) into text with a sha256 and page boundaries;
  `compile_reproduction(request, source)` reads the claims the request names, each with the character span it came
  from, and asks a question instead of defaulting a condition the source never states; `run_reproduction` reproduces
  each claim with a named call in this library (`pipe_flow.laminar`, `heat_exchanger.gnielinski`), compares it inside
  the precision the source printed, reports the difference even when it passes, and decides through the library's
  `TrustReport`. It refuses rather than guesses: a span that no longer holds its quote stops the run, a claim outside
  the call's validity range is `out_of_validity` rather than agreement, and a number that matches while the
  assumptions do not is reported as a coincidence. `replay` re-checks the source hash before re-reading a claim.
  `compile_study(..., mode="science")` still answers `needs` — a sentence alone has nothing to be checked against —
  and now names this stage as the way to supply the source.
