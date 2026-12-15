The library packages drop from 5 673 ruff findings to 1 170. Everything the checker can prove equivalent was applied
mechanically across 781 files; everything that needs a decision per finding was left alone, in the files it lives in,
rather than papered over with a `noqa`.

What the sweep did, in the order the steps depend on each other:

- imports sorted and annotations modernised (`List[int]` -> `list[int]`, `Optional[X]` -> `X | None`, deprecated
  `typing` imports, `%`-formatting) -- 3 541 findings;
- statements that shared a line split onto their own (`a = 1; b = 2`, `if x: return`, with the body indented one
  level deeper than the header) -- 540 findings;
- the module docstring moved in front of `from __future__ import annotations`, which is where Python says it belongs.
  In 93 files the docstring was *below* that import, so the module had no docstring at all and every import after it
  was "not at top of file" -- 490 findings, and the modules now answer `help()`;
- unused imports removed -- 601 -- checked against the whole repository first: for every name that stopped being
  imported, nothing else imported it *through* that module, so no re-export was broken (693 names, 0 broken);
- `zip()` calls state `strict=False`, which is what they already did;
- unused bindings prefixed with `_` (141) instead of being deleted, so the assignment and its side effect stay,
  except the three that are read after their loop, where the name is kept with a `noqa` that says so;
- lambda assignments became `def`s and `warnings.warn` states its `stacklevel` (63);
- `raise` inside an `except` says `from err` (19).

Two `pyproject.toml` narrowings, both documented there: a package initializer now ignores `F401` and `E402`. Its job
is to gather and re-export names, and the checker cannot tell a re-export from an unused import.

The undefined names were the only class of finding that could be a live defect, and two were:
`pinneapple_llm/research.py` called `_call_anthropic`/`_call_openai`, which do not exist in this repository, so the
summarisation branch raised `NameError` the moment it ran; it now goes through the dispatcher's `call_llm` like every
other LLM call. The rest were annotations naming imports that were never made (`ArrayLike`, `torch`, `ModelZoo`) and
now have them under `TYPE_CHECKING`. `pinneapple_futures/numerics.py` returned `"iterations": it` where `it` was
never defined.

What is left -- 1 170 findings, in the files that also carried them before this change -- needs one decision each and
is listed by category rather than hidden: 58 ambiguous names (`l` in a comprehension), 25 calls in default arguments,
22 raises without a cause, 17 `Optional` annotations ruff will not rewrite itself, 16 availability imports that should
say `find_spec`, 13 closures over loop variables, and a long tail. Files that would still fail `ruff check` after the
sweep were left untouched, so the lint stage stays honest: `ruff check` over this diff passes.

Verified rather than assumed: all 50 `pinneapple*` packages import; `scripts/program/usage_check.py` executes all 78
code blocks in the usage templates and all 78 pass; `compileall` is clean; the 693 dropped imports were checked
against every `from ... import` in the repository.
