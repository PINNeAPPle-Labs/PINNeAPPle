The dataclass sweep in `tests/test_breadth_six_packages.py` read `f.type` directly, and every module
with `from __future__ import annotations` stores the *source string* there, so the placeholder helper
matched substrings: `"float" in "Sequence[float]"` produced `1.0` for a `Sequence[float]` field,
`"int" in "<class '...internal_flow.Route'>"` produced `1` for a dataclass field, and `Any` produced
`None` for a required slot (`MCDropoutHead(model=None)` died on `.modules()`). Six dataclasses failed
for that reason alone.

The annotations are now resolved with `get_type_hints`, containers produce a real container of a
resolved element (`Sequence[float]` -> `[1.0]`, `Mapping[str, float]` -> `{"test": 1.0}`), a
dataclass-typed field is built out of its own placeholders (bounded depth), and an annotation that
could not be resolved is matched on whole names rather than substrings. A required `Any` field now
skips honestly instead of guessing `None`. Same sweep, same discipline: the file goes from a
segmentation fault to `1396 passed, 253 skipped`.
