# IIT Bombay wedge-shaped hopper: reproducible research case

Primary reference: J. Yogi and D. V. Khakhar, *Granular flow in a quasi-two-dimensional wedge-shaped hopper: experiments and simulations*, J. Fluid Mech. 1027 A14 (2026), [DOI](https://doi.org/10.1017/jfm.2025.11066), CC BY 4.0. This is a **research reproduction, not qualified equipment design**. The original run used LAMMPS and Hookean normal/tangential springs with frictional history; the existing PINNeAPPle native Hertz/volume law is deliberately not substituted.

## What is executed today

Install an independently verified LAMMPS binary with the GRANULAR package on PATH (tested LAMMPS 22 Jul 2025 Update 4; matching MPI runtime is required). From a clean environment with PINNeAPPle installed:

```sh
python -m pinneapple_simulation.granular.iit_bombay_hopper run \
  --out work/iit-smoke25 --opening-mm 25 --particles 600 --steps 12000
python -m pinneapple_simulation.granular.iit_bombay_hopper prepare \
  --paper --opening-mm 25 --out work/iit-full25
# Dedicated scientific worker, not a bounded interactive Studio worker:
python -m pinneapple_simulation.granular.iit_bombay_hopper run \
  --paper --opening-mm 25 --timeout 172800 --out work/iit-full25-run
```

The 600-particle test (seed 11; full 385 mm high / 12 mm thick / half-angle 20°, 25 mm aperture) executes a short 0.0144 s genuine DEM transient. It begins with prescribed downward speed in a deliberately undersized charge, **not** a steady flow. Local LAMMPS run preserved total mass 5.16233 g exactly and net crossing mass 0.445641 g; resulting transient flux ~0.03095 kg/s must not be compared with the steady laboratory flux. It exports raw coordinates, velocities, mass crossing by y image count, radial profile bins, input deck, material properties and hashes. Position trajectories are sampled for bounded visualization; mass and profile calculations use all particles.

Paper mode prepares 120,000 polydisperse glass spheres (measured diameter 1.86 ± 0.17 mm, density 2470 kg/m³) in the paper rig. Wall friction coefficients are frozen to glass 0.15, side 0.4, grain 0.4, from the authors' 25 mm calibration; (k_n=5686) N/m, (k_t=2k_n/3), (\gamma_n=4044) s⁻¹, timestep 1.2 μs, periodic y. The original particle state and exact damping setup are unavailable: start with a seeded overlap-free packing, grow reduced diameters with DEM, warm up at least 2 s, collect 500,000 steps (0.6 s). Do not treat this reconstruction as bitwise author reproduction. The 120k deck actually initialized and reached step 1000 without particle loss in a bounded 20 s start test; complete runs were **not executed**. Cost estimate from startup is many hours on one CPU, and dense packing may increase cost. No automated expensive full run.

## Measured reference: JFM, not PRE

Figure 22 explicitly reports 0.229 kg/s for GS1.5, 25 mm. Figure 19(a) blue GS1.5 square symbols are six discrete experimental measurements (not fitted curves). The packaged JSON records digitization of the published PNG (2853 × 1638 px, SHA-256 and URL) by blue horizontal marker-edge centers and linear y-axis conversion, using the study's particle density (2470 kg/m³). Plot-reading bound ±0.00159 kg/s is **not experimental uncertainty**.

| Opening mm | Digitized kg/s | Role |
|---:|---:|---|
|10|0.04229|Proposed holdout|
|15|0.10206|Proposed holdout|
|20|0.16003|Proposed holdout|
|25|0.22893 (caption: 0.229)|Author calibration|
|30|0.28691|Proposed holdout|
|35|0.37864|Proposed holdout|

Full-mode error is reported only for a matching aperture. No approval or qualification follows even from a close value: hold out the other apertures without retuning, check an independent time-step refinement, packing sensitivity, residence-time/steady-state stability and radial velocity measurements. The output remains REVIEW.

## Separate PRE experimental dataset audit

[Zenodo 20554446](https://doi.org/10.5281/zenodo.20554446), Yogi and Khakhar, CC BY 4.0, belongs to the later *Physical Review E* 114, 015418 [article](https://doi.org/10.1103/1ryw-6q89), with data at and below the exit for 20/30 mm. This is **not** a matching JFM dataset. The periodic JFM rig cannot model below-exit free fall; PRE measurement coordinate scaling and point selection need explicit confirmation. Do not overlay PRE dimensionless/raw data and JFM SI trajectories.

Download the experimental (not simulation) workbook, `quasi2D-expt.numbers`, MD5 `c701fb415580d6ffa6d9fc9945bce0fe`, SHA-256 `5944aa8f407cc0a1978fb6bb9036daee6c6dda45220a5b6387d32621d0c4b4db`. With optional `numbers-parser` installed:

```sh
python -m pinneapple_simulation.granular.iit_bombay_hopper extract-pre \
  --source downloads/quasi2D-expt.numbers --out work/pre-audit
```

Two independent readers (Numbers Parser and LibreOffice-to-XLSX) confirmed fragmented text cells (for example `-9.811828 0` followed by `.464454 0` and `.006055 6`). Each profile contains only 43/160 fully numeric rows; each 2D map has 1849/25600. The numeric-only subset does not cover the exit. The adapter preserves all source cells in raw CSV exports, writes numeric-only CSVs separately and records exact counts and hashes. Do not reinterpret or concatenate the text fragments into purported measurements. The packaged data audit provides 86 original numeric profile rows for inspection, not a qualification dataset. No synthetic substitute, invented measurement or empirical fit is called a DEM prediction.


## Subsequent full-scale investigation — paused, not qualified (31 December 2026)

A separate 120,000-grain research execution was stopped at the user's request; it did not reach the full steady-state averaging window. The original return treatment encountered a numerical/return-boundary failure. A separate alternate unidirectional-return sensitivity branch is **not source-exact and is not the default implementation above**. Its last verified native restart was step 1,175,000, last logged step 1,189,000; about 0.6756 s of the fresh 2 s warm-up completed, 120,000 particles and mass 1.0228007182455716 kg retained, 56 reflections, no sampled reverse count. No steady-state measurement exists and there is no new physical comparison or certification. A zero-step restart restore probe passed; the solver is stopped. Recovery data and independent replay instructions are being preserved separately (no GPL plugin source or binary is included in this Apache-licensed module). Keep the initial public-paper reconstruction, bounded smoke, prepare-only deck, alternate return sensitivity and any future steady-state experiment distinct. Do not interpret transient values as measured steady mass flow.
