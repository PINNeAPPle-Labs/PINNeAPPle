# NC50-inspired civil static connection research specimen

**Pesquisa de petróleo e gás civil. Geometria representativa, não reprodução
API certificada, não dimensionamento de conexão em operação.**

Primary scientific context: *Stress characteristics and sealing mechanism of
steel-titanium heterogeneous drill pipe joints*, Petroleum Science (2026),
[DOI 10.1016/j.petsci.2026.02.001](https://doi.org/10.1016/j.petsci.2026.02.001).
The paper identifies NC50 as a civil single-shoulder drill-pipe joint.
Its public landing page says open access/Creative Commons; the precise figure
and CAD redistribution terms were not established. No article figures, tables,
CAD, calibrated properties or numerical results were copied or reproduced.

Public identity/nominal terminology:
[API public Spec 7 addendum](https://www.api.org/publications-standards-and-statistics/standards/standards-addenda-and-errata/standards-addenda-and-errata/exploration-and-production-addenda-errata/~/media/Files/Publications/Addenda-and-Errata/7_Ad1.pdf)
and [public IF gauge manufacturer catalogue](https://www.fyougauges.com/if-internal-flush-rotary-shouldered-connection-thread-plug-and-ring-gages/).
NC50 is commonly identified with 4½ IF; public nominal pitch 4 TPI, diametric
taper 1:6. These are public descriptive facts only, not a copied standard
or complete gauge design. The radius, bore, shell and helical amplitude are
independently invented representative dimensions at a nominal scale. In
particular the rounded sinusoidal swept thread surface is **not** the standard
60° API profile, tolerance or gauging geometry. Six representative pitch
intervals with smooth runouts; distinct pin/collar and box solid meshes.
No licensed original geometry available. No legacy TC50 case altered.

## Use
```python
import pinneapple as pp
p = pp.presets.load("nc50_civil_static_research")
print(p.card())
r = p.run()
print(r.summary())               # actual CCX; REVIEW/REJECT, not eligibility
scene = p.scene(r)                # native fields on representative cutaway
```
```bash
python -m pinneapple_presets card nc50_civil_static_research
python -m pinneapple_presets run nc50_civil_static_research --json
python -m pinneapple_presets validate nc50_civil_static_research
python benchmarks/industrial/nc50_civil_research/run.py --out out/nc50 --extra
# Reaudit the same actual .inp/.dat/.frd outputs without generating new labels:
python benchmarks/industrial/nc50_civil_research/run.py --out out/nc50 --replay --extra
pytest -q tests/test_nc50_civil_research.py
```

Requires native CalculiX (tested 2.20), set `PINNEAPPLE_CCX` or make ccx
available locally. No fake fallback. Campaign saves original decks, strict
native manifests, solver logs, FRD/DAT, aligned field NPZ, config, verification,
undeformed 3D native stress cutaway and independent separated geometry view,
reaction history, interoperable actual VTK hex mesh. CLI temp work is cleaned
after extracting actual fields; use campaign for durable raw artifacts.

## Scope and numerical verification
Illustrative same isotropic linear-elastic material in both bodies; native
3D C3D8 static frictionless surface-to-surface contact on the smooth helical
interface and single shoulder. Lower fixture fixed and upper end constrained
in-plane, with one small prescribed compressive laboratory displacement.
No make-up, applied torque, rotation, allowable load/pressure, sealing,
fatigue, plasticity, fracture, wear, service prediction, product design,
industrial approval or validation against the paper's experiments.
The independent affine annular material patch is an exact check of the
linear-elastic FE implementation, not contact or API qualification.

Four actual meshes: 1728 / 5184 / 13824 / 27648 hex elements, 2592 / 6896 /
17232 / 34240 nodes. First three refine all three mesh directions; fourth
refines angular and axial interface resolution with the same four radial
cells. Predeclared 5% last-step sensitivity screens applied to all result
metrics, without changing thresholds after observing results. First
three-mesh study rejects local thread axial force (6.52%) and peak nodal
von Mises (8.07%); global fixture reaction 1.33%, bulk energy 1.39%, stress
p95 .96%, shoulder force .72% last changes. Fourth study independently
reduces all six changes below 5%: fixture .706%, bulk .702%, stress p95 .150%,
thread3.82%, shoulder .326%, peak2.93%. This is useful evidence of interface
sensitivity, **not** a blanket 3D convergence or local stress guarantee.
First failures retained, whole numerical audit REJECT (45 passed, 2 failed, 2 not run). Single default
run returns REVIEW only for its mesh-specific checks.

Native reported reaction balance at printed precision; contact force balance
≤6.49e-7, support moment closure ≤3.84e-7, independent bulk Gauss strain-energy
integration versus native internal energy ≤9.90e-8. Bulk energy alone does not
include contact penalty storage; external work versus bulk residual ~7.2%,
explicitly retained. Approximate penalty energy from native extrapolated
contact pressure/opening and face quadrature yields ~4.00%→2.51% discrepancy
(not exact total contact-energy closure). Independent annular patch relative
force error 4.04e-16, displacement 1.71e-7, energy 1.83e-13. All 4 native
static increments completed on each mesh. Four tests (including JSON CLI and raw archive tamper checks) and native default
public CLI executed. No real experimental data or learned model; multiple
mesh levels of one geometry are **not** independent training cases. Actual
mesh/fields and parameterization are available to support a future separate
well-designed dataset campaign, not a model claim.

The reference geometry and code are newly generated, not manufacturing data.
No geometry suitable for safety-critical use or compatibility acceptance.
