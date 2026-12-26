# Experimental benchmark: PINNeAPPle native laminar pipe finite volume

**Measured evidence:** ten published single-phase experimental friction-factor observations from two experimental groups. Native finite-volume results are close to those measurements: relative L2 1.96986%, mean absolute relative error 1.42654%, maximum pointwise relative error 3.43919%. This is a useful empirical check of a reduced, ideal fully-developed pipe solver; there is no uncertainty-bounded acceptance decision or general 3D Navier–Stokes qualification.

## Data provenance
Hogendoorn, W.J.; Chandra, B.; Krishnan, V.; Poelma, C. (2021), *Data underlying the research of laminar-turbulent transition in single-phase and particle-laden pipe flow*. 4TU.ResearchData. https://doi.org/10.4121/16586954.v1 , CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Official landing: https://data.4tu.nl/articles/_/16586954/1 . Source ZIP downloaded from that landing page. Only the two unmodified single-phase data tables and original README are included:
* 10.00 ± 0.01 mm circular pipe, saline water, tcurve_single-phase_01.txt: MD5 b81c75db5ad10eb2396ecafac580040a.
* 19.98 ± 0.06 mm circular pipe, glycerin (dataset's label; water-glycerine mixture described in thesis), tcurve_single-phase_02.txt: MD5 4accf931441813fccbedd9f40d0bb373.
* Metadata Readme.txt, MD5 7ee0e7c7f93ef89089b8368db4982952.
All three verified byte-for-byte against published MD5; no measured numbers modified. The data source provides experimental pairs Re versus dimensionless Darcy friction factor, not raw pressure in Pa, flow rates or per-observation uncertainty.

See authors' doctoral dissertation, *Suspension dynamics in transitional pipe flow*, §4.2–4.3 (2021), https://doi.org/10.4233/uuid:e3f9d78b-8ff0-49a7-8018-142b351ea4de , https://repository.tudelft.nl/file/File_000e0783-5a7e-4524-9139-cb376ec75500 . It documents differential pressure readings far downstream of the inlet (125D–250D or 125D–200D after the disturbance) and controlled transition near Re=2000 in the 10mm pipe. The laminar-only eligibility rule (Re<1800) was declared before comparison; every point inside this rule is used. Minimum available Re=783: we do not claim lower-Re experimental evidence. Diameter reported uncertainty as above; methods mention flow-based Re uncertainty below 0.5% for first setup and a flow meter ±0.1% for second. Full friction factor uncertainty for the raw observations is not specified, so no confidence interval or agreement-within-uncertainty claim is attempted.

## Native numerical model and independent observable
Steady, fully-developed, incompressible laminar Newtonian flow in a straight circular pipe, no-slip wall and symmetric axis. The radius is nondimensionalized by diameter; the axial velocity by bulk velocity; density=1 in reference scales; viscosity=1/Re. For prescribed experimental Reynolds number, solve a linear finite-volume annular axial-momentum balance with a reference unit pressure gradient. Scale the resulting numerical velocity and gradient to enforce bulk velocity = 1 through the independently specified flow constraint. The solved dimensionless gradient defines Darcy friction factor as twice the gradient. No friction-factor correlation or measured f is used by the solver. No fitting. No unreported physical viscosity, density, flow-rate, or pressure drop in SI units is invented. The dataset contains already dimensionless measured Re and f; these share experimental flow measurements, hence their measurement errors may be correlated.
A separate numerical verification test compares the mesh result with the analytic laminar formula, but the formula is never used to supply simulated f.

## Results
40 finite-volume solves in 8/16/32/64 annular cells per point. Ten independent reported condition rows from two experimental groups (not ten independent experimental rigs).

| Experimental group | n | Re range | Relative L2 f error | Mean abs relative error |
|---|---:|---:|---:|---:|
| Saline water, 10mm | 3 | 1329–1681 | 0.72822% | 0.64482% |
| Glycerin, 19.98mm | 7 | 783–1773 | 2.16187% | 1.76156% |
| Combined | 10 | 783–1773 | 1.96986% | 1.42654% |

Finest grid comparison: MAE in Darcy f 0.000756978; RMSE 0.001054105; max abs relative error 3.439189%. 32→64 annular-cell friction discrepancy 0.0731707% in both groups. Max force, work and local momentum balance relative defects 4.8902e-15, 8.8202e-15 and 1.4557e-13 across all 40 solves. No unmeasured experimental profiles are claimed: NPZ fields store native axial velocity shapes and computed friction factors only. This validates neither the onset of turbulence nor developing, transient, curved, multiphase, high-Re or general 3D CFD flow.

## Reproduction
Archive:
```sh
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python run.py --out outputs
```
Repository checkout:
```sh
python -m unittest discover -s tests -p test_native_laminar_pipe.py -v
python benchmarks/native_laminar_pipe/run.py --out /tmp/pipe_output
```
Requires NumPy, SciPy, matplotlib and the local/installed PINNeAPPle package. Source raw text files, metrics, measured-vs-predicted CSV, NPZ solver outputs, tests, plot and checksums are included in the evidence archive.

Evidence archive SHA256: `b84d74be295ac5eaaa953e060f37415acd1ccdd181effd1302f1af87963b2189` (the full evidence ZIP is separate from this code PR).
