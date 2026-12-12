# Industrial closed-loop workflows

Discover existing bundled workflows with `pinneapple_flow.industrial_catalog.catalog()` and `recommend(description)`.
Both Flow Studio and Hub expose GET /api/industrial-workflows?q=.
The planner includes recommendations alongside generated proposals. Gallery examples can be opened in Studio.
Recommendations are lexical matches, not evidence of suitability or approval.

Use `pinneapple_core.workflows.industrial.closed_loop` with a trusted local reference solver, required checks, assumptions, study callable and optional surrogate factory. The baseline is timed and graded before architecture recommendation. The selected candidate is evaluated again with the reference solver. Missing execution or checks do not imply approval.

Domain coverage is limited to actual bundled flows. A domain keyword without a matching flow is a coverage gap, not a successful run. Domain-specific industrial adapters in separate PRs require integration after merge. No new numerical benchmark measurements are claimed here.

Manual tests (CI not required):
```sh
pytest tests/test_industrial_catalog.py tests/test_industrial_closed_loop.py tests/test_flow_studio_api.py tests/test_hub_app.py -q
```
