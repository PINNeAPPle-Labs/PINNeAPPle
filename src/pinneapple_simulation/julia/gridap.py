"""Gridap.jl native finite element adapter for manufactured steady heat conduction."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .packages import PackageRuntime

PROJECT = Path(__file__).with_name("GridapProject.toml")
_SCRIPT = Path(__file__).with_name("gridap_heat.jl")


def rectangle_heat(runtime: PackageRuntime, *, nx: int = 16, ny: int = 16,
                   length: float = 1., height: float = 1., conductivity: float = 2.,
                   ambient: float = 293.15, amplitude: float = 10.) -> dict[str, Any]:
    """Solve -k*laplacian(T)=q on a rectangle with constant Dirichlet T_ambient.

    Manufactured positive temperature elevation sin(pi*x/L)*sin(pi*y/H).
    Coordinates [m], isotropic k [W/(m K)], temperature [K], volumetric
    source [W/m³], heat flux [W/m²]. Bilinear conforming Q1 FE on a
    Cartesian grid; actual quadrature-weighted field error from Julia.
    No arbitrary forcing, mixed BCs, transient, or industrial qualification.
    """
    for n in (nx,ny):
        if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or not 4<=n<=128:
            raise ValueError("mesh counts must be integers in [4,128]")
    if not all(np.isfinite(v) and v>0 for v in (length,height,conductivity,ambient,amplitude)):
        raise ValueError("physical parameters must be finite and positive")
    raw,meta=runtime._run("heat",{"parameters.txt":[nx,ny,length,height,conductivity,ambient,amplitude]},script=_SCRIPT)
    if raw.shape != (nx*ny,4):
        raise RuntimeError("invalid Gridap output dimensions")
    if not all(np.isfinite(float(meta[k])) for k in ("relative_l2_elevation", "source_integral", "boundary_integral")):
        raise RuntimeError("nonfinite Gridap diagnostic")
    pts,temperature,source=raw[:,:2],raw[:,2],raw[:,3]
    elevation=amplitude*np.sin(np.pi*pts[:,0]/length)*np.sin(np.pi*pts[:,1]/height)
    reference=ambient+elevation
    expected_source=conductivity*np.pi**2*(length**-2+height**-2)*elevation
    if not np.allclose(source,expected_source,rtol=1e-11,atol=1e-11):
        raise RuntimeError("Gridap source mismatch")
    return {"backend":"Gridap.jl","metadata":meta,"points":pts,"temperature":temperature,
            "source":source,"reference":reference,
            "relative_l2_elevation":float(meta["relative_l2_elevation"]),
            "max_abs_cell_center_error":float(np.max(np.abs(temperature-reference))),
            "source_integral":float(meta["source_integral"]),
            "exact_source_integral":float(4*conductivity*amplitude*(height/length+length/height)),
            "boundary_integral":float(meta["boundary_integral"])}
