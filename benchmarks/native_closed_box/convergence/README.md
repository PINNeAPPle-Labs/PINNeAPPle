# Issue #4054: staged baseline reproduction

**Baseline reproduction: PASS. Spatial convergence: REVIEW.** This stage addresses the maintainer's requested reproducible baseline before further refinement, not the complete acceptance criteria of [#4054](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/4054).

The existing native closed-box solver and benchmark inputs remain unchanged. This is the unperturbed laboratory water cavity in [Guermond et al. (2002), JFM 450, 169–199](https://people.tamu.edu/~guermond/PUBLICATIONS/guermond_migeon_quartapelle_JFM_2002.pdf), DOI 10.1017/S0022112001006383, Re=1000. The 72 locked, digitized velocity markers are sampled from one case, not 72 independent repetitions. No paper pages or original figures are redistributed. All plots here are freshly produced from the retained numeric data.

## Frozen inputs and staged origin

`study_protocol.json` records the exact source hashes, physical inputs and prospective numerical acceptance rules. The protocol was locally committed before the fresh n16 run and staged re-scoring; the earlier benchmark results were already public and the prior n24/n32/n40 reproductions were already known. It is not a blind preregistration of those historical results. Tolerances apply prospectively to later refinement; no tolerances were adjusted after re-scoring.

The exact native solver, driver, comparator, observation CSV, published summary and test blobs match the earlier reproduction source commit `0d690d30bdb1505d81018c7a8fe13a4161925da1` and current main `b0ec0a401955824f86c70a0f0ae68a35db3b9376`. The approved LF observation digest is `0ff9ee448bf39b959bae2b982bb4e08863030d25d6973f3f348b7244b9920326`; the existing LF/CRLF byte-equivalence lock remains unchanged.

- **n16:** fresh native execution on current main's exact benchmark blobs, one cloud CPU, all numerical libraries single-threaded, 11.979 s observed solver time.
- **n24 and n32:** earlier independent native runs, restored from the prior evidence archive whose SHA-256 is recorded in `execution_provenance.json`; all 20 archive members matched its hash manifest. Re-scored now; not rerun here.
- **n40:** earlier independent native run, restored from the prior evidence archive; all 10 member hashes verified. Re-scored now; not rerun here.
- **n48 and n32 half-step:** published numerical reference results in #4052, not independently completed in this staged reproduction. A prior interrupted n48 attempt is not a result.

Actual output fields, diagnostics, source checksums and environment/command logs are preserved in the evidence package. Large full field arrays are not duplicated in Git. The compact `baseline_results.json`, `baseline_measured_predicted.csv`, `execution_provenance.json`, and plots here are generated from those fields; the exact array SHA-256 values are in the report and provenance receipts. No new catalogue item has been registered: existing #4053's archived original results remain the published catalogue entry, and this stage only reproduces existing grids.

## Reproduced numerical and measurement comparison

All 178 numeric summaries from the unchanged `compare.py` (global, per-plane, per-time, and adjacent-grid pair metrics) agree with the committed published summary within `rel_tol=1e-8`, `abs_tol=1e-13`; the maximum absolute difference is 3.33e−16. Runtime depends on the machine, not a numerical acceptance check.

| Mesh | Cells | Steps | Solver runtime (s) | Relative L2 (72 markers) | RMSE (mm/s) |
|---|---:|---:|---:|---:|---:|
| 16×16×32 | 8,192 | 1,602 | 11.979 (fresh) | 31.6532% | 1.233019 |
| 24×24×48 | 27,648 | 2,400 | 71.623 (prior) | 20.3201% | 0.791548 |
| 32×32×64 | 65,536 | 3,198 | 235.867 (prior) | 13.5650% | 0.528412 |
| 40×40×80 | 128,000 | 4,002 | 447.569 (prior) | 10.9800% | 0.427715 |

| Adjacent grid pair | Profile relative L2 change | Common-volume relative L2 change |
|---|---:|---:|
| n16 → n24 | 16.2905% | 23.3787% |
| n24 → n32 | 10.2947% | 14.0305% |
| n32 → n40 | 5.7280% | 7.6430% |

The staged checker independently recalculates divergence and net boundary flux from final staggered faces and checks their arithmetic average matches the saved final cell-centred velocity. Across n16–40, the largest final divergence is 4.934e−15 U/B, all final normal-wall velocities and signed net boundary fluxes are exactly zero, and the face-to-cell maximum difference is zero in the saved precision. Reported whole-run divergence and CFL also pass the frozen thresholds. The existing arithmetic momentum-update defect is **not** a measured physical force balance.

![Actual measured marker comparison and native n40 profiles](baseline_profile_comparison.png)

![Actual native n40 velocity field slices at nondimensional time 12](baseline_native_3d_slices.png)

The report includes an exploratory fixed-support unequal-grid difference-direction diagnostic. The adjacent difference vectors are not sufficiently aligned for a single credible leading-error order (profile cosines 0.558 and 0.837; common fixed-volume cosines 0.792 and 0.831); therefore no observed asymptotic order or Grid Convergence Index is reported. This diagnostic uses a 0.9 alignment heuristic and is not an acceptance gate.

The existing paper reports relative measurement accuracy better than 3%, while the extracted marker locations/velocities have explicit digitization allowances in the CSV. Descriptively, the computed profile within each marker's horizontal allowance overlaps its illustrative vertical allowance (digitization plus 3% of marker magnitude) for 27/72, 42/72, 56/72, and 64/72 markers, respectively. These are not confidence intervals, independent trials or a validation threshold. Numerical spatial sensitivity persists, and boundary geometry/acceleration, modelling and digitization/measurement effects cannot yet be separated. The primary paper notes boundary sensitivity. The earlier published n32 half-step difference is very small, but it is reference-only here and does not establish time independence at the finest grid claimed in a subsequent study. Pressure correction and spanwise velocity are not independently measured in this comparison. No VeriPhysics qualification, mesh independence, or industrial certification is claimed.

## Reproduction instructions

Use the existing source/data and the installed NumPy, SciPy and Matplotlib dependencies. Run from the repository root. Keep generated fields outside the committed output directory, use one CPU and cap execution time based on available resources. This command is for the staged n16–40 benchmark only; the staged run reused verified n24–40 arrays rather than recomputing them.

```sh
mkdir -p /absolute/path/to/cavity-stage/outputs
cp benchmarks/native_closed_box/{run_native.py,compare.py,measured_profiles.csv} /absolute/path/to/cavity-stage/
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
repo_root="$PWD"
cd /absolute/path/to/cavity-stage
# Run each mesh only if resource/time budget permits, or supply its verified retained NPZ + diagnostics.
python -B run_native.py 16
python -B run_native.py 24
python -B run_native.py 32
python -B run_native.py 40
python -B compare.py
python -B "$repo_root/benchmarks/native_closed_box/convergence/check_baseline.py" \
  --outputs outputs --report outputs/staged_baseline_report.json
```

`check_baseline.py` uses the unchanged comparator and locked source hashes, verifies exact numerical coverage, array shape/time/Cartesian coordinates, finite fields, final conservation independently from face arrays, prediction CSV parity, and independently recomputes all three adjacent-grid profile and common-volume metrics from loaded fields. The relative L2 comparison uses the same locked marker vectors and coarse-cell-centre interior support as the unchanged comparator, with all three velocity components at the three locked observation times and no wall extrapolation. Both recorded pair values must match the recomputed values within the frozen relative tolerance of 1e-8 and absolute tolerance of 1e-13; the spatial verdict consumes only recomputed values. The reviewed compact JSON adds these independently verified pair records; the original raw archive and its historical report remain unchanged. It performs no solver run. The retained raw prediction CSV uses CRLF; its Git-side copy uses LF with identical parsed rows. Artifact SHA-256 values identify the retained runs; fresh run compression metadata and timings may differ, while numeric reproduction must satisfy the declared tolerance. The existing solver history/cell-count limits remain intact.

Focused tests on current exact source: eight upstream native closed-box tests (including locked CSV refusal and conservative projection) pass; seven tiny evidence-checker tests pass (including two review regressions for tampered pair records, changed interior fields and undefined pair metrics), without solver calls in the latter. Full package/CFD catalog or hosted CI was not executed in the source-only cloud environment; no public archive upload or catalogue registration was attempted.

Next work after review: independently reproduce n48 with a bounded CPU/time budget; assess the prospective next refinement and same-grid half-step only after completing and checking that evidence. Existing #4053 public compact catalogue remains the reference to the earlier full study, not a newly validated duplicate. The stage is suitable for review while the full convergence issue remains open.
