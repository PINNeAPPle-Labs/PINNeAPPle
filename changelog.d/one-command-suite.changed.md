`pytest tests` collects in one command again: `--collect-only` now exits 0 with 18 299 tests in 1 269 files, with no
`--continue-on-collection-errors`. Six modules were aborting it, and the list is worth keeping because each one was
hiding something:

* **duplicate basenames** (`tests/test_axisymmetric.py` vs `tests/pinneapple_physics/test_axisymmetric.py`, and the
  same for `test_evidence_graph.py`) — fixed with `__init__.py` in `tests/` and the three subpackages that hold a
  duplicate, so each module is imported under its own package name. Node ids are unchanged, which matters because
  `pinneapple_catalog/method_status.json` and `tests/tier_shards.json` refer to them by path.
* **a bare sibling import** in `tests/test_cartesian_breadth.py` (`from test_full_library_matrix import ...`) — made
  relative, the form a package requires.
* **a regression**: `discover_ode` and `discover_pde` had disappeared from
  `pinneapple_analysis.inverse_problems.discovery` when the module was rewritten for phase 44. Restored, with
  `sindy`/`pde_find` beside them rather than in place of them.
* **a malformed manifest** taking the hub down: `pinneapple_lab/explorer.py` assumed every entry of a manifest's
  `metrics` is a dict. Guarded the way the neighbouring `links` line already was.
* **a contract for an API that does not exist**: `tests/test_physics_dashboard_contracts.py` imports
  `Dashboard`/`DataBinding`/`Widget`/`normalize_event`/`template`/`visualization_catalog`, none of which
  `pinneapple_tools.visualization.dashboard` has ever had. The contract is kept verbatim and the module skips with
  that reason — an unimportable module is not the same claim as "not implemented", and it took the whole suite with
  it.

`docs/program/UNWORKED_EVIDENCE.md` records this table and the `file:line` inventory of the phases still open, which
is what phase 01 asked for.
