"""Native conservative lab channel: exact solution, discrete balance, failure paths."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.native_wall_channel.run import Manufactured, mms_case, poiseuille_case, relative
from pinneapple_simulation.numerical_solvers.native_wall_channel import (
    WallChannelConfig,
    WallChannelFV,
    solve_wall_channel,
)


def test_manufactured_nonlinear_coupled_spatial_convergence():
    _,coarse,_,_,_,mc = mms_case(8,16)
    _,fine,_,_,_,mf = mms_case(16,64)
    for key in ("velocity_cell_relative_l2","velocity_face_relative_l2","pressure_relative_l2"):
        assert mf[key] < mc[key]/3.5
    assert mf["velocity_cell_relative_l2"] < .02
    assert mf["velocity_face_relative_l2"] < .002
    assert mf["pressure_relative_l2"] < .02
    assert mf["max_divergence_s_inv"] < 1e-11
    assert mf["max_momentum_step_relative"] < 1e-10
    assert mf["max_convection_power_w"] < 1e-12
    assert mf["max_pressure_power_w"] < 1e-12
    assert np.max(abs(fine.pressure_pa.mean(axis=(1,2,3)))) < 1e-12
    assert np.all(fine.faces_m_s[1][:,:,(0,-1),:] == 0)
    assert fine.velocity_m_s.shape == (2,16,16,16,3)
    assert np.all(np.max(abs(fine.velocity_m_s[-1]),axis=(0,1,2)) > 1e-3)
    assert len(coarse.hex_cells)==8**3 and len(fine.vertices_m)==17**3


def test_temporal_refinement_is_second_order_on_fixed_mesh():
    fields = [mms_case(8,steps)[1].velocity_m_s[-1] for steps in (8,16,32,128)]
    errors = [relative(v,fields[-1]) for v in fields[:-1]]
    assert errors[0] > 3.5*errors[1] > 3.5**2*errors[2]


def test_pressure_driven_startup_analytic():
    _,a,_,_,ma = poiseuille_case(8)
    _,b,_,_,mb = poiseuille_case(16)
    assert mb["velocity_relative_l2"] < ma["velocity_relative_l2"]
    assert mb["flow_per_width_relative"] < .5*ma["flow_per_width_relative"]
    assert mb["max_transverse_velocity_m_s"] == 0
    assert mb["max_pressure_pa"] == 0
    assert b.diagnostics["kinetic_energy_j"][-1] > 0
    assert all(a.diagnostics["viscous_power_w"] <= 0)


def test_noncubic_initial_projection_and_boundary_conditions():
    c=WallChannelConfig(shape=(6,8,10),lengths_m=(1.,.8,1.2),steps=16,record_every=16)
    solver=WallChannelFV(c)
    rng=np.random.default_rng(2026)
    q=tuple(rng.normal(0,.001,x.shape[:-1]) for x in solver.face_coordinates)
    q[1][:,(0,-1),:]=0
    corrected,p,relative_error=solver.project(q)
    h=c.spacing
    div=((np.roll(corrected[0],-1,axis=0)-corrected[0])/h[0]
         +np.diff(corrected[1],axis=1)/h[1]+(np.roll(corrected[2],-1,axis=2)-corrected[2])/h[2])
    assert abs(div).max()<1e-12 and relative_error<1e-12
    assert np.sum(p)<1e-10
    assert sum(np.linalg.norm(a)**2 for a in corrected) <= sum(np.linalg.norm(a)**2 for a in q)
    m=Manufactured(c)
    result=solve_wall_channel(c,initial=m.exact_faces(0.,solver.face_coordinates),force=m.force)
    assert result.velocity_m_s.shape==(2,6,8,10,3)
    assert max(result.diagnostics["divergence_max_s_inv"])<1e-11
    assert result.initial_projection_relative>0
    assert np.all(result.faces_m_s[1][:,:,(0,-1),:]==0)


def test_fail_closed_on_nonfinite_boundary_and_stability():
    with pytest.raises(ValueError,match="diffusion"):
        WallChannelConfig(shape=(32,32,32),duration_s=1.,steps=1)
    with pytest.raises(ValueError,match="Positive finite"):
        WallChannelConfig(viscosity_pa_s=float("nan"))
    c=WallChannelConfig(shape=(4,4,4),steps=8)
    solver=WallChannelFV(c)
    q=tuple(np.zeros(x.shape[:-1]) for x in solver.face_coordinates)
    q[1][:,0,:]=1
    with pytest.raises(ValueError,match="wall-normal"):
        solver.solve(initial=q)
    q[1][:,0,:]=0
    q[0][:]=100.
    with pytest.raises(RuntimeError,match="low-cell-Re/CFL"):
        solver.solve(initial=q)
    q[0][:]=float("nan")
    with pytest.raises(ValueError,match="Nonfinite"):
        solver.solve(initial=q)
