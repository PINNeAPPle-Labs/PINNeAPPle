# Five answers to the same case

One published case, five methods, five plausible answers — and the question a decision actually asks: **which of
them is right, and what does the check that says so run on?**

The reference is the [AirfRANS](https://doi.org/10.5281/zenodo.6526593) release: a public dataset of steady
Reynolds-averaged solutions over a family of NACA sections, with the force coefficients each simulation produced. The
case name encodes the section, the incidence and the freestream, so a case can be rebuilt exactly — and the answer the
release measured is the answer the methods are judged against.

```bash
export AIRFRANS_SUPPORT=/path/to/fluidsbench/support/airfrans      # the scoring support of the release
export FOAM_BASHRC=/Applications/OpenFOAM-v2606.app/Contents/Resources/etc/bashrc

python examples/end_to_end/airfrans_verification/01_cases.py       # six cases, and the truth for each
python examples/end_to_end/airfrans_verification/02_simulate.py --workers 2
python examples/end_to_end/airfrans_verification/03_validate.py    # the verification layer, one dossier per method
python examples/end_to_end/airfrans_verification/04_report.py      # figures, report.md, experiment.json
```

## The five methods

| method | what it assumes | what it cannot represent |
|---|---|---|
| **Potential flow** (Hess-Smith panels) | the flow is inviscid and irrotational outside a thin sheet | every viscous effect |
| **+ integral boundary layer** (Thwaites/Head) | the layer's displacement effect on the pressure is negligible | separation, the wake, pressure drag |
| **Laminar RANS** (OpenFOAM, no turbulence model) | the layer stays laminar at Re ~ 2–6 × 10⁶ | turbulent transport |
| **RANS k-omega SST, wall-function mesh** | the wall functions carry the near-wall region | the wall shear at y⁺ ~ 230 |
| **RANS k-omega SST, wall-refined mesh** | the near-wall region is fine enough for them | transition, unsteadiness |

Each returns the same four numbers — lift, drag, and the pressure and viscous parts of drag — plus the surface pressure
and the field on a fixed lattice, so one method's answer lines up with the next.

## The judge

`03_validate.py` hands every method's answers to `pinneapple_veriphysics.validation_case`, which discovers what it can
from evidence rather than from a declaration:

* **numerical verification** — did the solver finish, did `checkMesh` pass, are the coefficients finite, does the
  no-penetration condition hold on the panels;
* **physical consistency** — no-slip at the wall, drag as the sum of its pressure and viscous parts, friction that is
  not negative, a stagnation point that reaches Cp = 1, and the lift the pressure integrates to against the lift the
  prescribed circulation implies;
* **validation** — the worst lift and drag error over the cases against the release, at the tolerance declared before
  the first run (10 %), with the Reynolds range the reference covers;
* **provenance and applicability** — the digests of the code and of the tables, and the range the reference supports.

The layer writes one validation dossier per method (`results/dossiers/*.html`) and never authorises use on its own: the
most it says without a recorded expert decision is *review required*, which is the point.

## What the run shows

`results/report.md` carries the numbers. The headline: every method whose answers the data rejects is rejected by the
layer, the method that agrees with the release is not, and where the layer rejects, it names the check that failed
rather than only the size of the error. The inviscid answer is the interesting one — it has no boundary layer to get
wrong and still fails, on the comparison between the lift its pressure integrates to and the lift its circulation
implies.

## The data, and what is not committed

The scoring support of the release (the ground-truth force tables and the boundary-layer profiles) is not in this
repository: `01_cases.py` reads it from `AIRFRANS_SUPPORT` and records the SHA-256 of every table it opened, so a
number in `results/` can be traced to the file it came from. The OpenFOAM cases, meshes and fields go to `_runs/`,
also not committed. What is committed is `results/`: the case identities and their truth, one record per method and
case, the verification, the dossiers, the figures and the report.

## Limits

* The reference is a RANS solution on the release's own meshes, so agreeing with it measures agreement with another
  RANS computation, not with a measurement.
* Six cases of the 189 four-digit sections the release publishes; the five-digit family is not built here.
* Only the integrated coefficients are validated. The release also publishes boundary-layer profiles at four chordwise
  stations, and a method could match the forces while missing the flow.
