PINNeAPPle 1.2.0 Beta — Physics data exchange and solver interoperability

### Added

- Exchange nodal fields between solvers, models and surrogate pipelines using PhysicsDataBundle. Transfer between rectilinear grids and linear triangle or tetrahedral meshes, with per-stage VeriPhysics reports and required evidence checks (#3753).
- Solver adapters for FormaMech, PyFEM and Dawn. Optional SMART surface conditioning and Blender Anything scene import (#3740, #3742, #3746, #3752).
- Qwen, DeepSeek and Kimi in Agent Workbench and provider dispatch (#3748).
- Optional 3D adapters, calibrated KNN screening, guarded CFD warm starts, Transolver-3, PDEformer-2 and multi-objective optimization workflows (#3749, #3750).
- Interfaces for ROSS, SimulAI, GeoSlicer and Fatiando a Terra, with a Petrobras 3W reconstruction example (#3751).
- `pinneapple_simulation.pipelines.perforated_plate`: a static structural dataset whose geometry changes from design to design (plates with one to three holes of varying outline, displacement and von Mises stress from `SolidFEM`), for the point-cloud surrogates of fieldbench. `benchmarks/perforated_plates.py` makes the data, trains the chosen rows and prints the table (#1753).
- Fieldbench row `ptv3`: the authors' Point Transformer V3 code (vendored from its last MIT commit) for static and transient fields, behind the same interface as the other point rows. `scale="paper"` is the published architecture; the default `scale="small"` is an adaptation of it (four stages instead of five, 11 blocks instead of 22, patches of 128 points instead of 1,024, LayerNorm instead of BatchNorm), so its scores are not those of the published model. `ptv3_light` is the same model with narrower channels, at about the size of `transolver`. Both need `spconv`, `addict` and a CUDA GPU; without them the rows are listed as unavailable with the reason. Adapted by Ahmed Yassin ([jrHoss](https://github.com/jrHoss)) (#1753).
- Extend the common campaign Result.evaluate to caller-provided independent Arena reference grids through the existing trainer evaluator, refusing exact reuse of known grids, and optionally attach explicit frozen-model evaluation to the common JSON trial report.
- Add optional conditional TPE and seeded random sampling to the unified surrogate campaign, with numeric/logarithmic ranges, categorical constructor choices, duplicate proposal detection, honest missing-Optuna fallback, and validation feedback at matched initial fidelity. Extend core CI regression coverage to the merged structural and surrogate workflows.
- Accept existing VeriPhysics CheckReport validation and frozen-test gates in FieldBench campaigns, require declared check names and finite complete pass records, retain rejected-trial evidence, and keep engineering qualification distinct from search and test scores.

### Fixed

- Register FormaMech in the shared backend catalog so class discovery and solver lookup agree.
- Resolve the structured FEM whole-boundary tag and reject unrecognized tags, including the Poisson solve path exercised through MCP (#3741).

### Known issues

- Mesh transfer assumes matching coordinate frames and units. It does not conservatively remap cell data. Physical checks need appropriate evidence. Optional integrations may require external installations, checkpoints or credentials.

[Full comparison](https://github.com/PINNeAPPle-Labs/PINNeAPPle/compare/v1.1.1...v1.2.0)
