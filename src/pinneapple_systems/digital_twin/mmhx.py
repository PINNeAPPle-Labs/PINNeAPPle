"""Synthetic strip-fin study inspired by Meyer et al., Zenodo 22141959.

The isothermal flow and the prescribed-h fin model are independent. Neither
the lattice nor the assumed thermal dimensions describe the measured core.
"""
from functools import lru_cache
from itertools import product

import numpy as np


@lru_cache(maxsize=4)
def cell(thickness=1, *, fins=True, scale=1, strip=10, offset=6):
    """Periodic D3Q19 BGK flow with Guo forcing and halfway bounce-back.

    x and y repeat. Two staggered rows occupy the full height between
    plates. Report lattice units only; there is no mapping to test-bench flow.
    """
    if thickness not in (1, 2, 3):
        raise ValueError("Invalid lattice thickness")
    if scale not in (1, 2) or strip not in range(5, 12) or offset not in range(1, 12):
        raise ValueError("Unsupported mesh or stagger")
    shape = (24*scale, 12*scale, 6*scale+2)
    x, y, z = np.indices(shape)
    wall = (z == 0) | (z == shape[2]-1)
    if fins:
        wall |= ((x//scale % 12) < strip) & ((y//scale - (x // (12*scale))*offset) % 12 < thickness)
    fluid = ~wall
    c = np.array([i for i in product((-1, 0, 1), repeat=3) if sum(abs(v) for v in i) <= 2])
    w = np.array([1/3, 1/18, 1/36])[np.sum(c*c, axis=1)][:, None]
    omega, force = 1.25, 0.0003 / scale**3
    idx = np.arange(wall.size).reshape(shape)
    sites = idx[fluid]
    # Pull populations from upstream, or from the opposite local direction.
    pull = []
    for j, direction in enumerate(c):
        src = np.roll(idx, direction, axis=(0, 1, 2))[fluid]
        pull.append(np.where(wall.ravel()[src], (18-j)*wall.size+sites, j*wall.size+src))
    pull = np.array(pull)
    f = np.broadcast_to(w, pull.shape).copy()
    post = np.zeros((19, wall.size))
    old = np.zeros((3, len(sites)))
    for step in range(2400*scale**2+1):
        rho = f.sum(axis=0)
        u = c.T @ f
        u[0] += force/2
        u /= rho
        if step % 25 == 0:
            delta = float(np.linalg.norm(u-old) / np.linalg.norm(u))
            if delta < 1e-7 or step == 2400*scale**2:
                break
            old = u.copy()
        cu = c @ u
        eq = w*rho*(1 + 3*cu + 4.5*cu**2 - 1.5*(u*u).sum(axis=0))
        source = w*(1-omega/2)*force*(3*(c[:, :1]-u[0]) + 9*cu*c[:, :1])
        post[:, sites] = f + omega*(eq-f) + source
        f = post.ravel()[pull]
    vector = np.zeros((*shape, 3))
    vector[fluid] = u.T
    field = vector[..., 0]
    if not np.isfinite(vector).all():
        raise ArithmeticError("Nonfinite flow")
    return dict(shape=list(shape), velocity_xyz=vector.transpose(2, 1, 0, 3).tolist(),
                solid=wall.transpose(2, 1, 0).astype(int).tolist(), steps=step, change=delta, mean=float(u[0].mean()),
                flux=float(field.sum(axis=(1, 2)).mean()), drift=float(abs(rho.mean()-1)),
                mach=float(np.linalg.norm(u, axis=0).max()*np.sqrt(3)),
                slices=np.where(wall, -1, field).transpose(2, 1, 0)[1:-1].tolist())


def fin(k, h, thickness_mm):
    """Train a single-hidden-layer tanh network by physics collocation.

    Uniform straight half-fin, unit base excess temperature and insulated tip.
    theta = 1 + x*(2-x)*network((1-x)^2) embeds both boundary conditions.
    Hidden weights are fixed. Only output weights see the ODE, never labels.
    """
    beta = 2*h*.006**2/(k*thickness_mm*.001)
    centers = np.linspace(-.2, 1.2, 18)

    def features(x):
        v = (1-x[:, None])**2
        a = np.tanh(3*(v-centers))
        da = 3*(1-a*a)
        dda = -6*a*da
        phi = (1-v)*a
        second = 4*v*((1-v)*dda-2*da) + 2*((1-v)*da-a)
        return phi, second

    phi, dd = features(np.linspace(0, 1, 65))
    weights = np.linalg.lstsq(dd-beta*phi, np.full(65, beta), rcond=1e-12)[0]
    x = (np.arange(128)+.5)/128
    phi, dd = features(x)
    temp = 1 + phi @ weights
    m = np.sqrt(beta)
    exact = np.cosh(m*(1-x))/np.cosh(m)
    return dict(k=k, efficiency=float(np.tanh(m)/m), predicted=float(temp.mean()),
                profile=temp.tolist(), weights=weights.tolist(),
                relative_l2=float(np.linalg.norm(temp-exact)/np.linalg.norm(exact)),
                residual=float(np.max(np.abs(dd @ weights-beta*temp))))


def simulate(thickness_mm=.2, h=100):
    """Assumed pitch 2.4 mm, 0.2 mm lattice spacing, 12 mm thermal fin."""
    if type(thickness_mm) not in (int, float) or thickness_mm not in (.2, .4, .6):
        raise ValueError("Thickness must be 0.2, 0.4 or 0.6 mm")
    if type(h) not in (int, float) or not 10 <= h <= 500:
        raise ValueError("h outside screening range")
    flow = cell(round(thickness_mm/.2))
    materials = [fin(k, h, thickness_mm) for k in (16, 320)]
    checks = dict(steady=flow["change"] < 1e-7, mass=flow["drift"] < 1e-9,
                  low_mach=flow["mach"] < .1,
                  analytic=all(m["relative_l2"] < .001 for m in materials))
    return dict(inputs=dict(thickness_mm=thickness_mm, h=h), flow=flow,
                materials=materials, checks=checks, status="unvalidated",
                source="10.5281/zenodo.22141959", experimental_rows=0)


def vti(case):
    """VTK ImageData, x-fastest, spacing in mm, velocities in lattice units."""
    flow = case["flow"]
    vectors = np.asarray(flow["velocity_xyz"]).reshape(-1, 3)
    flags = np.asarray(flow["solid"]).ravel()
    nx, ny, nz = flow["shape"]
    extent = f"0 {nx-1} 0 {ny-1} 0 {nz-1}"
    values = " ".join(f"{v:.10g}" for v in vectors.ravel())
    mask = " ".join(map(str, flags))
    return f'''<?xml version="1.0"?>
<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">
<ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="0.2 0.2 0.2">
<Piece Extent="{extent}">
<PointData Vectors="velocity_lattice" Scalars="solid">
<DataArray type="Float64" Name="velocity_lattice" NumberOfComponents="3" format="ascii">{values}</DataArray>
<DataArray type="UInt8" Name="solid" format="ascii">{mask}</DataArray>
</PointData><CellData/></Piece></ImageData></VTKFile>'''
