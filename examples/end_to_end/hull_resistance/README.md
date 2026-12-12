# Hull resistance and hull fields, end to end

A FastPhysics-style study on a parametric family of hulls: a resistance case in OpenFOAM for each design, a surrogate
trained on those cases, the speed-up measured, and a VeriPhysics parecer for the CFD and for the surrogate. Guide:
[docs/guides/hull_resistance_surrogate.md](../../../docs/guides/hull_resistance_surrogate.md).

```bash
# 1. the campaign: Wigley on three meshes, the parecer, then the DOE (this solves; hours, not minutes)
python examples/end_to_end/hull_resistance/01_cfd_campaign.py
HULL_DOE=24 HULL_PROCS=8 python examples/end_to_end/hull_resistance/01_cfd_campaign.py

# 2. the page: reads a finished case, writes the dashboard, the 3-D scene and the dossier -- no solver started
HULL_RUN=~/Documents/GitHub/pin-runs/wigley-long \
HULL_OUT=~/Documents/GitHub/pin-runs/hull-studio \
python examples/end_to_end/hull_resistance/02_studio_pipeline.py
```

`02` is the run behind the Studio dashboard: it reads the reference case, writes (but does not run) the double-body
screening case, plans the DOE, writes the parecer and renders the figures, the studio scene and one self-contained
page with the results and the next steps. It exits 0 only when the verification layer supports the result.

Environment: OpenFOAM v2606 (the macOS cask works: `brew install --cask openfoam`; `foam_bashrc()` finds it), 8 cores.
Each campaign case is about 100 000 cells and 8 s of physical time, roughly ten minutes of wall clock; a case that
already has its record is not run again, so the campaign survives being stopped.

## What is measured, and where it lands

| Stage | Script | Output |
|---|---|---|
| validation (three meshes) + DOE | `01_cfd_campaign.py` | `results/validation.json`, `runs/results/*.json`, `runs/validation/veriphysics.html` |
| the page of a finished run | `02_studio_pipeline.py` | `dashboard.html`, `scene/scene.html`, `veriphysics.html`, `pipeline.json`, the five figures |

`runs/` is written where `HULL_RUNS` points (default: next to this file) and is not committed: a case directory is
gigabytes, and the record of each run — parameters, outputs, timing, the checks — is what the study reads.

## The two routes

`ShipResistance` (interFoam, VOF free surface) resolves the wave pattern and the wave resistance and costs hours per
case; `ShipDoubleBody` (steady RANS on the hull mirrored at the waterline) resolves the pressure, the friction and the
form factor and costs minutes. The screening route is what a campaign can afford to fill; the reference route is what
the surrogate is checked against. `pinneapple_autolab.domains.ship` exposes both as `Simulator`s
(`ShipHull`, `ShipHullDoubleBody`), so a campaign is one line different. The guide explains when each one is the right
one to quote.
