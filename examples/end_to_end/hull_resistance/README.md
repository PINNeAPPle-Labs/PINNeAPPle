# Hull resistance and hull fields, end to end

A FastPhysics-style study on a parametric family of hulls: a resistance case in OpenFOAM for each design, a surrogate
trained on those cases, the speed-up measured, and a VeriPhysics parecer for the CFD and for the surrogate. Guide:
[docs/guides/hull_resistance_surrogate.md](../../../docs/guides/hull_resistance_surrogate.md).

```bash
python examples/end_to_end/hull_resistance/01_cfd_campaign.py     # Wigley on three meshes + 12 DOE cases (OpenFOAM)
HULL_DOE=24 HULL_PROCS=8 python examples/end_to_end/hull_resistance/01_cfd_campaign.py
```

Environment: OpenFOAM v2606 (the macOS cask works: `brew install --cask openfoam`; `foam_bashrc()` finds it), 8 cores.
Each campaign case is about 100 000 cells and 8 s of physical time, roughly ten minutes of wall clock; a case that
already has its record is not run again, so the campaign survives being stopped.

## What is measured, and where it lands

| Stage | Script | Output |
|---|---|---|
| validation (three meshes) + DOE | `01_cfd_campaign.py` | `results/validation.json`, `runs/results/*.json`, `runs/validation/veriphysics.html` |

`runs/` is written where `HULL_RUNS` points (default: next to this file) and is not committed: a case directory is
gigabytes, and the record of each run — parameters, outputs, timing, the checks — is what the study reads.
