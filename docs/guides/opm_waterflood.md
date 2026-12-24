# Run a Cartesian oil/water reservoir in OPM Flow

This optional adapter invokes a real installed OPM Flow executable. Unlike
the native illustrative incompressible 1-D displacement model, it generates a
compressible two-phase dead-oil/water Eclipse-compatible METRIC deck with a
uniform Cartesian grid, injection and production wells, PVT and relative
permeability tables. It is **not SPE10**, a gas-injection model, or a
validation against field measurements.

```python
from pinneapple_simulation.oilfield import OpmWaterflood, run_opm_waterflood

cfg = OpmWaterflood(nx=8, ny=2, nz=2, report_days=(1., 3., 7.))
result = run_opm_waterflood(cfg, "fresh-flow-run", executable="flow")
print(result.pressure_pa.shape, result.time_s)
```

Install Flow independently from [the OPM project](https://opm-project.org/).
The run directory must be empty. The adapter checks the executable's version,
records the deck and unformatted unified-restart hashes, and leaves the
complete deck, restart and log in the directory. It refuses a missing binary,
nonzero exit, invalid or incomplete output rather than generating substitute
fields.

The result arrays use axes `(report_time, x, y, depth)`, cell centers, SI
pressure and time, and dimensionless water and complementary oil saturation.
Depth is positive downward. The run does not invent a time-zero snapshot if
the solver did not write it. Flow can truncate an absolute report date to
whole seconds. The returned time axis preserves actual report times; compare
it to the input `config.report_days`. Validation accepts exact timestamps or
one-second whole-second truncation (with a tiny capped numerical allowance),
never missing, collapsed or reordered reports.
Restart decoding follows the Eclipse binary record
format and OPM's public INTEHEAD/DOUBHEAD vector conventions; only this generated,
fully active grid in METRIC units is supported. Arbitrary decks, inactive cells,
local grid refinements, three-phase or compositional simulations need their own
field contract and are not silently accepted.

For SPE10 data already produced by a separately documented campaign, see
`pinneapple_neural.lpm_real_reservoir.ReservoirOpm`; that path reads existing
solver results and does not run a simulated replacement. The present bridge
does not establish grid convergence, material balance, or predictive accuracy
for a real reservoir. Test fixtures validate decoding and rejection behavior
only. To run the optional real solver test set `OPM_FLOW_TEST_EXECUTABLE` to
the installed binary and run
`pytest tests/pinneapple_simulation/test_opm_waterflood.py`.

## Measured smoke case

The default deck was run with OPM Flow 2024.10 (one CPU thread, 32
cells, three report intervals). It reached the final 7-day report after
three timesteps and seven Newton iterations, and Flow printed its end-of-run
marker. No simulation warnings were emitted (the isolated Linux runtime
reported a CPU-topology discovery message). Report times were 86,400, 259,200
and 604,800 seconds, with arrays of shape (3, 8, 2, 2).
At day seven pressure was 19.369–21.912 MPa and water saturation was
0.19629–0.26048. The deck SHA-256 was
`6dc18557790d4ccbcfe53b4d8e64ae4f4deb008d76ee68729af71aff27d9f99b`.
These measurements verify execution and extraction, not field-scale
validation or a comparison to independent reference data.

For nonuniform grids, spatial rock/initial fields, configurable PVT tables,
multiple wells, production-only and immiscible gas/water/oil cases, schedule
changes, numerical options and trusted native decks, see
[Configurable OPM reservoir simulation](opm_configurable_reservoir.md).
