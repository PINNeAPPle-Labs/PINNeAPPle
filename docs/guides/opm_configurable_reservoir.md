# Configurable reservoir simulation with OPM Flow

The existing simple `OpmWaterflood` example remains unchanged. The
`pinneapple_simulation.oilfield` package also provides a configurable
native Flow integration: independently specify the grid, cell rock properties,
fluid tables, well completions and operational schedule. It executes an
installed OPM Flow executable, not a proxy or an analytical substitute.

## Capabilities and limits

| Capability | Generated typed case |
|---|---|
| Geometry | Fully active rectilinear cells, independently nonuniform axis widths, 1D/2D slices or 3D, depth positive down |
| Rock | Scalar or spatial (i,j,k) porosity and directional PERMX/PERMY/PERMZ in mD; one PVT/rock/SAT region |
| Oil/water | Compressible dead oil with configurable PVDO, PVTW, rock compressibility, density and SWOF including capillary pressure |
| Gas | Optional **immiscible** oil/water/gas with configurable PVDG and SGOF; no DISGAS, VAPOIL, compositional EOS, or CO₂ storage assumptions |
| Initial state | Scalar or cellwise pressure (bar), water and optional gas saturation |
| Wells | Multiple named wells, arbitrary fixed integer completion cells, diameter; water or gas injection (gas case only) |
| Controls | RATE/BHP injection; BHP/ORAT/WRAT/LRAT production and GRAT in gas case; rate pressure constraint; OPEN/SHUT per interval |
| Schedule | Explicit absolute report days, all well controls per interval, native adaptive time stepping (optional) |
| Numerical options | CPU threads, CPRW/ILU0/DILU, Newton and linear iteration limits, MB/CNV tolerances; no arbitrary flags or ignored convergence failure |
| Results | SI pressure and time, cell centres, water/oil and optional gas saturation, native summary vectors with explicit units and well names |
| Evidence | Actual deck, version and whitelisted CLI arguments, complete native outputs and log; SHA-256 of each regular output artifact |

The generated route does not support faulted/corner-point or inactive-cell
grids, multiple PVT/saturation regions, dynamic completion changes,
multi-segment wells, group controls, fracture networks, geomechanics,
dissolved-gas black oil, chemical EOR or compositional flow. For
reviewed native self-contained decks, the lower-level runner below preserves
Flow's own outputs without implying that a particular physics, keyword, deck
or geometry has been tested or has a general PINNeAPPle field adapter.

## Heterogeneous waterflood

Use the generated typed route for native simulation and machine-readable
structured fields. Arrays are indexed `(i,j,k)` (zero-based in Python);
the deck writes the Eclipse i-fastest order. Scalars broadcast to the grid.
Every well is defined once. Each schedule interval ends at its specified
absolute day and provides every well's control at interval start. Rate targets
are at surface conditions (m³/day); production codes select oil, water,
gas or total liquid surface rate, not reservoir-volume rate. Flow can
switch to the BHP constraint rather than meet the nominal rate; inspect the
actual summary vectors.

```python
import numpy as np
from pinneapple_simulation.oilfield import (
    OpmCartesianGrid, OpmControl, OpmDeadOilFluid, OpmNumerics,
    OpmReservoirCase, OpmScheduleInterval, OpmWell, run_opm_reservoir,
)

grid = OpmCartesianGrid((10., 20., 25., 15., 20.), (30.,), (4., 7.))
kx = np.broadcast_to(np.array([60., 120.]).reshape(1, 1, 2), grid.shape)
fluid = OpmDeadOilFluid(
    oil_density_kg_m3=820., water_density_kg_m3=1020.,
    pvtw=(200., 1., 3e-5, 1.2, 0.),
    pvdo=((50., 1.05, 2.5), (200., 1.02, 2.6), (400., .99, 2.8)),
    swof=((.1, 0., 1., 1.), (.35, .1, .5, .5), (.7, .65, .1, .05), (.95, 1., 0., 0.)),
)
case = OpmReservoirCase(
    grid=grid, fluid=fluid, porosity=np.linspace(.16, .25, 10).reshape(grid.shape),
    permx_md=kx, permy_md=25., permz_md=8.,
    initial_pressure_bar=210., initial_water=.25,
    wells=(OpmWell("INJ", "injector", ((0, 0, 0),)),
           OpmWell("PROD", "producer", ((4, 0, 1),))),
    schedule=(
        OpmScheduleInterval(.5, {"INJ": OpmControl("BHP", 220.),
                                 "PROD": OpmControl("ORAT", 4., 185.)}),
        OpmScheduleInterval(1.5, {"INJ": OpmControl("RATE", 8., 300.),
                                  "PROD": OpmControl("BHP", 190.)}),
        OpmScheduleInterval(3., {"INJ": OpmControl("RATE", 8., 300., "SHUT"),
                                 "PROD": OpmControl("BHP", 188.)}),
    ),
)
res = run_opm_reservoir(case, "fresh-waterflood", executable="flow", threads=1)
print(res.pressure_pa.shape, res.time_s / 86400.)
rate, unit = res.summary.series("WWIR", "INJ")  # native SM3/DAY
print(rate, unit)
print(res.native.version, res.native.arguments, res.native.hashes["RESERVOIR.DATA"])
```

`res.pressure_pa`, `res.water_saturation`, `res.oil_saturation` and, only
for a gas case, `res.gas_saturation` are indexed
`(report_time, i, j, k)`. Native pressure is converted from bar to Pa and
native report days to seconds. Flow 2024.10 can quantize an absolute report
date to whole seconds. For example, a schedule at 7/3, 14/3, and 7 days
produced native timestamps 201599, 403199, and 604799 seconds instead of
nominal 201600, 403200, and 604800. The result retains these native values
in `res.time_s`; `res.requested_time_s` contains the requested schedule
without an invented initial snapshot. Validation requires exact coverage or
whole-second truncation at most 1 second behind each absolute requested
time (with only a tiny capped numerical allowance, not cumulative tolerance).
Missing, collapsed, misordered, or substantially shifted reports are rejected.
`res.summary` is a separate native summary
record axis that may contain internal mini-steps; it is not assumed equal to
the restart-time axis. Its report coverage is checked against the **actual**
restart dates at native REAL summary precision. It retains column metadata and the actual source units
(e.g. SM3/DAY, SM3, BARSA), including per-well BHP, rates and cumulative
production/injection. No inferred initial snapshot or missing input field is
fabricated. Summary unit labels are not converted silently; its `time_s`
property explicitly converts `TIME/DAYS`.

## Producer-only depletion

There need not be an injector. A production-only case can change controls
from pressure to liquid rate:

```python
case = OpmReservoirCase(
    grid=OpmCartesianGrid((20.,) * 5, (20.,), (8.,)),
    wells=(OpmWell("PROD", "producer", ((4, 0, 0),)),),
    schedule=(
        OpmScheduleInterval(.2, {"PROD": OpmControl("BHP", 192.)}),
        OpmScheduleInterval(1., {"PROD": OpmControl("LRAT", 3., 180.)}),
    ),
)
res = run_opm_reservoir(
    case, "fresh-depletion", numerics=OpmNumerics(
        adaptive_time_stepping=False, linear_solver="ilu0",
        max_newton_iterations=25, linear_max_iterations=100,
        tolerance_mb=1e-8, tolerance_cnv=1e-3,
    ),
)
```

The supported explicit linear solvers are CPRW, ILU0 and DILU; an unknown
option or solver failure is not silently replaced. AMG was advertised by
the test runtime's help text but not registered in its preconditioner factory,
so it is deliberately not whitelisted by this adapter.

## Immiscible oil/water/gas injection

```python
from pinneapple_simulation.oilfield import OpmImmiscibleGasFluid

case = OpmReservoirCase(
    grid=OpmCartesianGrid((20.,) * 5, (20.,) * 2, (8.,)),
    fluid=OpmImmiscibleGasFluid(),
    initial_gas=.1, initial_water=.2,
    wells=(
        OpmWell("GINJ", "injector", ((0, 0, 0),), injection_phase="gas"),
        OpmWell("WINJ", "injector", ((0, 1, 0),)),
        OpmWell("PROD", "producer", ((4, 0, 0), (4, 1, 0))),
    ),
    schedule=tuple(
        OpmScheduleInterval(day, {
            "GINJ": OpmControl("RATE", gas_rate, 350.),
            "WINJ": OpmControl("RATE", 5., 350.),
            "PROD": OpmControl("BHP", 192.),
        }) for day, gas_rate in ((1., 2000.), (3., 2500.))
    ),
)
res = run_opm_reservoir(case, "fresh-gas-water")
print(res.gas_saturation.shape, res.summary.series("WGIR", "GINJ"))
```

The gas phase is **immiscible**, with explicit PVDG/SGOF tables and initial
gas saturation. It is not a full dissolved-gas black-oil or gas composition
model.

## Trusted native decks and provenance

Use the escape hatch for a trusted, self-contained ASCII Eclipse input file
that has been independently reviewed for the installed version of Flow. This
function is not an untrusted-deck or process sandbox. It conservatively
refuses external-file and Python-action keywords (including INCLUDE,
RESTART input, PATHS and PYACTION), and rejects unknown numerical options.
It does not add missing deck components, patch physical inputs, interpret
arbitrary deck geometry or enable unsupported keywords.

```python
from pathlib import Path
from pinneapple_simulation.oilfield import run_opm_deck, read_opm_summary

# A trusted self-contained deck you have reviewed and authored/authorized.
native = run_opm_deck(
    Path("CUSTOM.DATA").read_text(encoding="ascii"),
    "fresh-native", trusted=True, executable="flow", timeout_s=300,
)
print(native.version, native.hashes)
# For supported unified binary summaries only; native units retained.
summary = read_opm_summary(native)
```

The work directory must be empty. The native path returns artifact names
and hashes, not arbitrary mesh fields. By default, a unified restart is
required (set `require_restart=False` only for intentional summary-only
decks with a native recognized summary output). The input stays unchanged;
missing binaries, timeout, nonzero exits, absent completion markers,
malformed or incompatible results fail closed. The helper supports binary
unified SMSPEC/UNSMRY summary decoding, not every Eclipse output variant.

## Native runtime evidence

On Linux CPU, OPM Flow **2024.10** executed all of the following using the
public PINNeAPPle entry points (one OpenMP thread). Native output artifacts,
not mock simulations, yielded these synthetic smoke-case measurements:

| Scenario | Report days | Final native field/summary observations |
|---|---|---|
| Nonuniform layered anisotropic 5×1×2 waterflood, capillary curve and shut-in | 0.5, 1.5, 3 | pressure 19.177–19.435 MPa; Sw 0.24957–0.29168; rate stage 8 SM3/day, shut-in 0 |
| Producer-only 5×1×1 depletion; ILU0, fixed report steps, explicit MB/CNV tolerances | 0.2, 1 | pressure 19.057–19.567 MPa, native liquid production final 3 SM3/day |
| Immiscible gas and water simultaneous injection, 5×2×1, three wells | 1, 3 | pressure 19.290–19.891 MPa, Sg 0.08120–0.10764, Sw 0.19778–0.22170; gas targets 2000/2500 SM3/day, water rate 5 |
| Immiscible gas pressure/rate injection, producer GRAT→WRAT | 1, 3 | native gas production 2000 SM3/day at first report; water production 1 SM3/day at final report |
| Prior waterflood deck through native escape hatch | 1, 3, 7 | native summary final injection 10 SM3/day; deck/restart/summary artifact integrity checked |
| Producer-only with CPRW and DILU options | 0.2, 1 | both runs finished; 19.055–19.572 MPa final pressure |

Run tests with a local installed executable:

```bash
OPM_FLOW_TEST_EXECUTABLE="$(command -v flow)" pytest \
  tests/pinneapple_simulation/test_opm_cases.py \
  tests/pinneapple_simulation/test_opm_waterflood.py
```

These are real numerical execution, field/units/provenance and control
regression tests. The phase complement is a field contract, **not an
independent material-balance proof**. There is no field-data calibration,
mesh/time convergence campaign, full black-oil verification, SPE10
reproduction, economic prediction or production-readiness claim.

References: [OPM Flow overview](https://opm-project.org/?page_id=19),
[OPM Flow release 2024.10](https://opm-project.org/?p=1778),
and [OPM Flow manual](https://opm-project.org/?page_id=955).
