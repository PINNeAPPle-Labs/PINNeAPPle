# Native elastoplastic component material coupon (CalculiX)

The optional native CCX 2.20 route exercises **real implicit nonlinear
structural dynamics**, density/inertia, finite geometry, and bilinear isotropic
hardening under slow axial compression and unloading. This is a civilian
automotive material-characterization coupon, not a crashworthiness,
plastic-folding, contact, or failure model.

```python
from pinneapple_simulation.external_solvers.calculix.elastoplastic_coupon import (
    ElastoplasticCoupon, run_elastoplastic_coupon,
)

r = run_elastoplastic_coupon(ElastoplasticCoupon(
    young_modulus=2e9,
    yield_stress=10e6,
    hardening_modulus=100e6,
    peak_compression=.015,
    nx=4,
), "runs/material_coupon_01")
print(r.metrics)
print(r.equivalent_plastic_strain.shape, r.stress_pa.shape)
```

An installed `ccx` is required. Each run uses the existing checked native
runner and a fresh working directory. Input deck and native result provenance,
FRD nodal values, material stress/strain, equivalent plastic strain, velocity,
displacement, force, work and native energy histories are retained. The
compressed `coupon_fields.npz` stores time, initial coordinates, node IDs,
element IDs, connectivity and the physical arrays; its SHA256 and the native
manifest are stored in `coupon_metrics.json`. A numerical screen is a
comparison to the explicit analytical estimates and independently integrated
work, **not** a general engineering safety certification.

## Loading and independent checks

The geometry is a rectangular C3D8 coupon, free to move laterally. Axial
rigid motion is fixed at the root; two additional node constraints remove
lateral rigid modes. The first nonlinear dynamic step smoothly compresses
the tip by the selected fraction. In the second step, the tip displacement
constraint is removed. A smooth compressive force unloading ramp starts at
the independently estimated nominal peak force and ends at zero force.
Permanent shortening is measured, **not imposed** at the end.

For E, initial yield Y, isotropic hardening H and compressive true-strain
magnitude e = -ln(1 - engineering compression), the independent uniaxial
estimate is ep = (E e - Y)/(E + H), sigma = Y + H ep. Residual shortening
is estimated from plastic strain; hardening-inclusive plastic work is
V(Y ep + H ep²/2). The script also integrates the actual native nodal loads
against actual nodal displacement increments (including the unloading).
The recovered work is compared with the peak elastic energy estimate.

CCX's absolute recorded internal energy can change offset across the
transition from prescribed displacement to applied force. The workflow
does **not** treat it as a continuous global energy balance. It records the
transition discontinuity, compares loading and unloading energy changes
within each step, and checks the independent measured mechanical work
against the analytical plastic work. That work includes hardening work,
not measured irreversible heat or damage. Kinetic energy remains small
relative to plastic work by design; this is not a high-rate response test.

## Optional LPM data import

The field archive is directly usable as native-data supervision through the
existing `pp.lpm.case` custom problem API. For final-state training, use the
initial surface point cloud (metres) with outward normals, and query at the
original FRD nodes to avoid invented interpolation. For a rectangular coupon,
one may use normalized sums of the incident outward face normals at edges
and corners. As an example for a callback that receives the requested
`DesignSpec` and builds its matching coupon:

```python
import numpy as np
import pinneapple as pp

x = r.native.frd.coordinates
lo, hi = x.min(axis=0), x.max(axis=0)
normals = np.isclose(x, hi).astype(float) - np.isclose(x, lo).astype(float)
surface = np.any(normals != 0., axis=1)
n = normals[surface]
n /= np.linalg.norm(n, axis=1, keepdims=True)
target = r.equivalent_plastic_strain[-1]  # (N, 1), dimensionless
case = pp.lpm.case(spec, points=x[surface], normals=n, query=x, target=target)
```

Specify `fields={"equivalent_plastic_strain": "1"}` in the custom problem,
carry a solver-reference designation, and vary/record all geometry,
material and load parameters that affect the target. Keep the requested
spec unchanged and reuse the same geometry ID across operating cases/meshes.
Only admit successfully screened native runs. Do not use surrogate training
error or this screen as validation of contact impact, material failure, or a
production safety case. LPM training is outside this coupon demonstration.

## Scope and limits

Synthetic bilinear material cards; strains at or below 3%, positive
hardening, loading much slower than elastic wave transit; no contact,
damage, fracture, rate dependence, thermal coupling or measured material
calibration. Larger deformation, rapid loading and other material laws
require their own native decks and independent verification. No dynamic
elastoplastic contact/crash validation is implied.
