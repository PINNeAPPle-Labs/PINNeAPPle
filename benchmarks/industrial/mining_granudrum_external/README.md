# Native DEM rotating-drum experimental-reference screening — REJECT

This is a negative screening result, **not validation, commercial qualification, training data admission, or a production calibration**. No solver change or parameter fitting to the measured target was made.

## Independent physical reference

Hoffmann, Lentz & Kirsch, *Dynamic Calibration of DEM Simulations Using Rotating Drum Experiments Using the Mean Absolute Error* (2026), [DOI 10.1002/cite.70104](https://doi.org/10.1002/cite.70104), [CC BY author PDF](https://d-nb.info/1395839328/34). Their real physical measurements for 5 mm stainless-steel spheres at 40 rpm, on 100 images: mean dynamic repose angle 39.47° and roughness index 1.77. Only published scalar means are compared; no experimental frames, per-condition uncertainty, or independently measured batch contact parameters were obtained. The native image analysis approximates the published measurement procedure using 404×404 pixels and central half-diameter ROI, but preprocessing equivalence is unverified.

Nominal apparatus dimensions D=84 mm/depth=20 mm/55 mL bulk half-fill are from Neveu, Francqui & Lumay, *Measuring powder flow properties in a rotating drum*, [Measurement 200 (2022), article 111548](https://doi.org/10.1016/j.measurement.2022.111548) and [manufacturer](https://www.granutools.com/en/granudrum). The frozen preregistration cites the article number incorrectly as 111546; the correct publication is 111548. This is a bibliographic correction, not a change to the declared physical assumptions or criteria. The particular fill and configuration of the 2026 experiment were not independently confirmed.

## Actual native execution

Exact solver source commit `6b80f273570f49d0e61700dac6cec3451b408902`; Python 3.12, NumPy 2.3.5. Native `World`, `RotatingDrum`, Hertz/Cundall-Strack contacts; 500 spheres, 48 facets, softened modulus 25 MPa, nominal coefficients. The model is not the published Rocky linear/hysteretic and Type C rolling formulation. See frozen preregistration for assumptions and gates. Each run settled 0.15 s and rotated 3.0 s at 40 rpm, including 20 measurement frames in the final revolution.

| Quantity | Physical target or gate | dt 40 μs | dt 20 μs |
| --- | ---: | ---: | ---: |
| Dynamic angle | 39.47°, ±5° | 11.4191° | 12.3861° |
| Roughness index | 1.77, ±0.20 | 3.12413 | 3.11547 |
| Peak penetration/radius | ≤5% | 7.776% | 7.253% |
| Split-window angle difference | ≤5° | 0.578° | 0.943° |
| Escaped steps | 0 | 0 | 0 |
| Measurement frames | ≥20 | 20 | 20 |
| Steps | actual | 78,750 | 157,500 |

Half-step change of angle 0.96695° (≤2°) and roughness 0.008663 (≤0.1) passes the declared timestep sensitivity limits, but this is not full convergence. Three physical/numerical gates fail in both runs, and the independent condition-match gate fails. REJECT remains the result. No change to calibration was done after seeing the target.

![Actual numerical time series vs published physical scalar means](comparison_actual.png)

![Actual final coarse native DEM frame, particles colored by speed](mining_granudrum_actual.jpg)

The Blender 4.3.2 preview uses actual final coarse particles at t=3.15 s, radius 2.5 mm. Color maps speed from 0 to 0.538279 m/s (blue to pale yellow); schematic boundary rings show the nominal drum, not measured apparatus CAD. No interpolation or continuous field is invented. The original PNG SHA256 is 18dc0a5784c2165111f9d7f687aa410902fe16bf4ab110e9b23e25c0afcedb5b; the archived JPEG is a lossy encoding of that render (SHA256 ec248943b979e8ad2e4fa36a86b62ced3a0bd2e127de76a95528aee67b2e20ec). Render script regenerates the original PNG and editable Blender scene.

## Reproduction

From this benchmark directory, make a local symbolic link `core` to a separate checkout at the exact source commit. Install NumPy 2.3.5 and Matplotlib; these scripts import the exact NumPy-only core granular module without requiring unrelated optional backends.

```bash
git -C /path/to/exact-core rev-parse HEAD  # must be 6b80f273570f49d0e61700dac6cec3451b408902
ln -s /path/to/exact-core core
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_experiment.py
DEM_DT=2e-5 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_experiment.py
python evaluate.py
python plot_evidence.py
mkdir -p render
blender -b -P render_actual.py -- actual_frames_dt4em05.npz render
```

The included NPZ files retain initial and settled positions, all 20 measured simulation frames, velocities, timestamps and radius; these are *simulation* trajectories, not experimental observations. See comparison_metrics.json for SHA256 and exact per-run evidence. Workstation wall times 246.2 and 462.3 seconds, not standardized performance measurements. The preregistration SHA256 is 4395799381e74f3f6f5c51e958c6d1b9e75c456c2cfb2a9d4cfdc11264d97dbd.

## Next experiment and monitored pilot

A separately documented open study, Hlosta et al., [Processes Part 1, 8(2):222](https://doi.org/10.3390/pr8020222), [Part 2, 8(2):184](https://doi.org/10.3390/pr8020184), provides physical particle/contact measurements (e.g. 5 mm steel spheres, measured density and restitution/friction), PMMA drum dimensions and several independent PIV/mixing operating conditions. Authors' calibrated parameters are not independent physical measurements for the calibration target. Obtain exact per-condition fill masses/counts, material-specific contact geometry and raw PIV/mixing arrays before locking a separate comparison. It is a candidate for qualification, not completed qualification.

For a monitored civilian granular pilot, measure actual feed size/shape/density, fill/mass, moisture as applicable, contact friction/rolling/restitution, CAD/liner material, and calibrated experimental repeatability. Separate calibration from held-out rotational speeds/fills and use independent measurements (angle, torque/power, throughput or segregation according to scope). Preagree tolerances and uncertainty; check timestep, stiffness/overlap and wall geometry convergence, longer steady windows and multiple seeds. No unsupervised process decisions or certification while physical and scope gates fail.
