"""Stationary civilian road-car scale model in a viscous-liquid lab tunnel.

Synthetic passenger-car silhouette (body, cabin, four stationary wheels);
cell-centre voxelization of actual 3D obstacle. Reuses the verified
pressure-traction staggered Stokes reference. Not an Ahmed/Windsor case,
not high-Re air, moving ground/wheels, drag or road performance study.
"""

from dataclasses import dataclass

import numpy as np

from .civil_stationary_flow_distributor import FlowDistributorConfig
from .civil_stationary_flow_distributor import audit as stokes_audit
from .civil_stationary_flow_distributor import solve as stokes_solve

LIMITATIONS = (
    "Fixed civilian passenger road-car scale-model in a laboratory viscous "
    "liquid tunnel; synthetic body/cabin/static wheels and staircase geometry. "
    "Steady low-Re Stokes, fixed no-slip walls and ground, pressure traction. "
    "Not Ahmed/Windsor experimental benchmark, high-Re air, moving ground or "
    "wheels, drag/road performance, turbulence or industrial qualification."
)


@dataclass(frozen=True)
class CarScaleTunnelConfig:
    tunnel_length_m: float = 0.36
    tunnel_width_m: float = 0.20
    tunnel_height_m: float = 0.16
    car_length_m: float = 0.18
    car_width_m: float = 0.09
    car_height_m: float = 0.075
    viscosity_pa_s: float = 2.0
    density_kg_m3: float = 1000.0
    inlet_pressure_pa: float = 0.001
    nx: int = 18
    ny: int = 12
    nz: int = 12

    def base(self):
        return FlowDistributorConfig(
            length_m=self.tunnel_length_m,
            height_m=self.tunnel_width_m,
            width_m=self.tunnel_height_m,
            viscosity_pa_s=self.viscosity_pa_s,
            density_kg_m3=self.density_kg_m3,
            inlet_pressure_pa=self.inlet_pressure_pa,
            upper_outlet_fraction=0.0,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            divider=False,
        )

    def validate(self):
        self.base().validate()
        vals = (self.car_length_m, self.car_width_m, self.car_height_m)
        if not all(np.isfinite(x) and x > 0 for x in vals):
            raise ValueError("Positive finite stationary model geometry required")
        if not (
            0.42 <= self.car_length_m / self.tunnel_length_m <= 0.58
            and 0.38 <= self.car_width_m / self.tunnel_width_m <= 0.55
            and 0.36 <= self.car_height_m / self.tunnel_height_m <= 0.53
        ):
            raise ValueError("Outside stationary laboratory specimen envelope")


def _classify(c, X, Y, Z):
    # Fixed scaled schematic passenger-car silhouette, not a fitted
    # production geometry, no adjustable aero devices.
    L, W, H = c.car_length_m, c.car_width_m, c.car_height_m
    x = X - 0.5 * c.tunnel_length_m
    y = Y - 0.5 * c.tunnel_width_m
    body = (
        abs(x / (0.5 * L)) ** 4 + abs(y / (0.5 * W)) ** 4 + abs((Z - 0.39 * H) / (0.20 * H)) ** 4
    ) <= 1
    cabin = (
        abs((x + 0.04 * L) / (0.29 * L)) ** 4
        + abs(y / (0.41 * W)) ** 4
        + abs((Z - 0.70 * H) / (0.29 * H)) ** 4
    ) <= 1
    ids = np.zeros(X.shape, np.int8)
    ids[body] = 1
    ids[cabin] = 2
    r = 0.25 * H
    for i, xw in enumerate((-0.30 * L, 0.30 * L)):
        for j, yw in enumerate((-0.43 * W, 0.43 * W)):
            wheel = ((x - xw) ** 2 + (Z - r) ** 2 <= r * r) & (abs(y - yw) <= 0.11 * W)
            ids[wheel] = 3 + 2 * i + j
    return ids


def geometry(c, *, resolution=None):
    c.validate()
    dims = (c.nx, c.ny, c.nz) if resolution is None else resolution
    if any(type(n) is not int or n <= 0 for n in dims) or np.prod(dims) > 2000000:
        raise ValueError("Geometry sampling budget exceeded")
    size = (c.tunnel_length_m, c.tunnel_width_m, c.tunnel_height_m)
    axes = [(np.arange(n) + 0.5) * s / n for s, n in zip(size, dims, strict=True)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return _classify(c, X, Y, Z)


def solve(c=CarScaleTunnelConfig()):
    ids = geometry(c)
    if not np.any(ids):
        raise ValueError("Unresolved model geometry")
    r = stokes_solve(c.base(), fluid_mask=ids == 0)
    r["car_part_id"] = ids
    return r


def audit(c, r):
    ids = geometry(c)
    if not np.array_equal(ids, r["car_part_id"]):
        raise ValueError("Native stationary car geometry mismatch")
    d = stokes_audit(c.base(), r, fluid_mask=ids == 0)
    vol = c.tunnel_length_m * c.tunnel_width_m * c.tunnel_height_m / ids.size
    d.update(
        {
            "car_voxels": int(np.sum(ids > 0)),
            "voxel_solid_volume_m3": float(np.sum(ids > 0) * vol),
            "body_voxels": int(np.sum(ids == 1)),
            "cabin_voxels": int(np.sum(ids == 2)),
            "wheel_voxels": [int(np.sum(ids == j)) for j in range(3, 7)],
            "total_outflow_m3_s": float(d["lower_outlet_m3_s"] + d["upper_outlet_m3_s"]),
        }
    )
    # Generic kernel calculates lateral half-section flows; they are not
    # car outlets or a performance result and are not reported here.
    for key in ("lower_outlet_m3_s", "upper_outlet_m3_s", "upper_flow_fraction"):
        d.pop(key)
    return d


def voxel_volume_reference(c):
    """Independent finer geometric volume sampling, no continuum flow claim."""
    dims = (128, 80, 64)
    ids = geometry(c, resolution=dims)
    return float(np.mean(ids > 0) * c.tunnel_length_m * c.tunnel_width_m * c.tunnel_height_m)
