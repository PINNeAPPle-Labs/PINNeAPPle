# Civil low-load simply supported teaching beam

Original lab geometry factory and line supports, including rigid-mode suppression. The legacy larger pressure is replaced with 100 Pa before either solver executes; original larger-load case remains unexecuted/unvalidated. Ordinary civil low-load educational example, not a structural rating or optimization. Matching built-in incompatible-mode hexahedral model and native CalculiX C3D8I use identical consistent nodal traction and support constraints. Distinct support topology from #225 cantilever.

Run `python benchmarks/industrial/civil_simply_supported/run.py --out results/tier0 --tier 0`, likewise tiers 1 and 2, then `--out results --summary`. Native CCX required. Actual mesh, input decks, FRD, solver log, native and built-in fields, load and fixed mask archived.

Actual 80/640/3840 hexahedra (189/1025/4941 nodes), last uses original default spatial mesh. Native force residual ≤3.334e-7, moment ≤1.667e-7, support partition error ≤3.334e-7, fixed error zero; each support reaction ~30N. Built-in force ≤8.697e-13, moment ≤4.454e-13. CCX vs built-in maximum normalized displacement differences ≤3.250e-6, built-in condensed stiffness energy vs applied half-work residual ≤8.895e-13.

Midspan displacement .152266/.153552/.154093 µm vs independent Timoshenko .152524 µm (Euler–Bernoulli .148810 µm). Relative Timoshenko errors .1692%/.6744%/1.0286%: coarse analytical agreement is partly cancellation; do not claim monotone analytical error. Midspan fibre stress errors .6616%/.00648%/.16810%, not monotonic. Final two mesh displacement change .35185%, energy .58181%, both below 5% numerical sensitivity. No local support-point stress convergence/qualification (line supports singular). VeriPhysics 32 numerical gates pass, one experimental not run, REVIEW. Two tests including genuine native smoke, Ruff clean. No model/checkpoint: analytic/fixed teaching geometry sufficient; no redundant learned fit.

Native archive SHA256 `57cf197f69643f882dfe887062b954bc06c7d3751ec36b236fca291415e959fc`.
