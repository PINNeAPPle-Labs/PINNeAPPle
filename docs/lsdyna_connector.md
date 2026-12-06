# LS-DYNA connector (experimental)

Install PINNeAPPle and optionally `pip install lasso-python`. A separately installed and licensed LS-DYNA executable is required only for execution. Use trusted decks in fresh isolated directories; includes and external paths are the user's responsibility.

```python
from pinneapple_simulation.external_solvers.lsdyna import run_case, export_dataset, read_binout
# Or use an existing d3plot without a solver license.
result = run_case("case/model.k", "/path/to/ls-dyna", ncpu=4)
export_dataset(result, "dataset", units={"length": "mm", "time": "ms", "mass": "kg"})
```

Units above are illustrative; declare the actual consistent system of the source deck. Arrays retain original topology and native fields; no interpolation or unit conversion. Dataset is NPZ plus provenance JSON, not yet a UPD bundle.

## Acceptance gates before industrial use

- Validate against authorized real SMP and MPP runs, including split d3plot files and binout.
- Implement ExternalSolver contract, registration, cancellation, status and termination diagnostics.
- Add safe keyword/include staging and parameterized DOE, preserving cards and IDs.
- Map arrays to UPD, preserve shell/solid topology, deletion masks, part IDs and time.
- Add full-resolution VTK/PyVista animation and Studio integration.
- Verify energy balance, hourglass energy, mass scaling, contact penetration and reference force/displacement curves with case-specific tolerances.
- Train and evaluate crash surrogates on held-out designs, with OOD and uncertainty gates.
- Never mark data approved based only on successful import or process exit.

References: https://github.com/open-lasso-python/lasso-python and https://github.com/ansys/pydyna.
