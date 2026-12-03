# Zhu, Liu & Yan (2021): NIST melt-pool benchmark

Reference audit started for [issue #3150](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3150). [Paper](https://doi.org/10.1007/s00466-020-01952-9) · [Author preprint](https://zeliangliu.com/publication/zhu-2020-machine/preprint.pdf) · [AMB2018-02 official protocol](https://www.nist.gov/ambench/amb2018-02-description).

`reference_cases.json` records the published test conditions and melt-pool lengths from Tables 3–4. The values were independently cross-checked against the [NIST CBM length challenge table](https://www.nist.gov/ambench/chal-amb2018-02-mp-length); the ± values denote standard deviations, not confidence intervals. Do not substitute the AMMT measurements: their machine, scan and power calibration differ. It distinguishes the experimental lengths from the paper's PINN and FEM predictions. The NIST scans are on bare IN625 plate, not a multi-layer powder build. This is extraction of reference targets, not a new prediction or CFD run.

The [authors' public code](https://github.com/QimingZhu1992/PINN-AM/tree/25776531a1817a17091cdefac03931a60d8c5ea9) documents a 1D demo. The 3D FEM snapshots used as supervision for the NIST case have not been confirmed at that location. Do not equate independently published NIST measurements with the authors' training fields. Prioritize the Case B thermal comparison in Figs. 8–9 and the three-case length comparison in Table 4. Verify the underlying measurement files, beam conventions and thermal threshold against the original protocol before fitting. If original training fields cannot be obtained, label any alternative a methodological replication and disclose its provenance. Keep the paper row unchecked until there are executed PINNeAPPle results and an evidence report.

The analytic 1D arm has an executed [replication and figure](RESULTS_1D.md). The AMB2018-02 3D arm is still open.

The 3D-arm surface-length metric has an executed [conduction-only baseline](RESULTS_CONDUCTION.md), distinct from the missing supervised thermal-fluid reproduction.

The [3D thermal-only enthalpy control](RESULTS_ENTHALPY.md) was also run. Energy balance and a refinement pair passed, but the modeled temperatures remain invalid near the heat source.
