**`docs/program/usage/`** — one usage template per phase of the 44-phase program: what the phase gives you, the code
that uses it, what to expect, and where the code lives. The templates are the source of the guide as well as the
documentation: `scripts/program/usage_guide.py` renders all of them into one document (cover, index, one section per
case, code and expectations), so a PDF for distribution cannot drift from the files.

Every python block is **executed** by `scripts/program/usage_check.py`, which extracts the blocks, runs each in a fresh
interpreter from the repository root and fails the command on the first one that does not run. A block that needs
software this repository does not ship says so above itself (`<!-- requires: openfoam -->`) and is reported as skipped
with the requirement named, instead of quietly passing. `tests/test_program_usage_templates.py` makes that a gate: all
44 phases present, no placeholder (`...`) left in a block, every block runs, and the guide builds.

Writing the templates turned up one trap worth fixing: `pp.surrogate.load` was the *pipeline's* loader, so a reader who
followed the six verbs and called it on a checkpoint written by `Surrogate.save` got a manifest error. It now decides
on the path — a file goes to the interface, a directory to the pipeline's loader.
