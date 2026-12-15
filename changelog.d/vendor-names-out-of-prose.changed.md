**Third-party vendor and product names are out of the prose.** Documentation, comments, docstrings and report text no
longer name a competing vendor or its products: a feature-gap table compares against "a commercial CAE platform", a
benchmark against "the reference operator framework", a hardware note against "a 120 GB accelerator". What the library
*runs* keeps its spelling, because a renamed import is a broken feature and a renamed package in an install command is
an instruction that installs nothing.

`scripts/maintenance/strip_vendor_names.py` is the sweep, and it is deliberately narrow: for `.py` it rewrites only
comment tokens and docstrings, found with `tokenize`, so identifiers, registry keys and string literals are untouched;
for `.md`/`.rst`/`.txt`/`.json` it rewrites the file, and it skips any line that is a command. A citation is never
rewritten either: the benchmark registry keeps each paper's published title exactly as the paper has it, because a
rewritten title cites a paper that does not exist. `--check` reports the counts per pattern and a sample of the
rewritten sentences; `--apply` writes. Measured on this tree: 3 741 replacements across 620 tracked files, no
identifier or import touched, and a second `--check` finds nothing left to change.
