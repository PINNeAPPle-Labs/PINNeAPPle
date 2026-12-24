"""Latent coupled plate, limiting models, actual optional synthetic TDB."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.metallurgy.phase_plate import (
    PhasePlateConfig,
    solve_phase_plate,
)


def test_adiabatic_latent_heat_couples_temperature_and_phase():
    c=PhasePlateConfig(nx=6,nz=6,initial_k=800.,top_film_w_m2k=0.,bottom_film_w_m2k=0.,
        left_film_w_m2k=0.,right_film_w_m2k=0.,heat_duration_s=30.,soak_duration_s=30.,cool_duration_s=30.)
    r=solve_phase_plate(c,initial_beta=0.)
    assert r.beta_fraction[-1].mean()>0
    assert r.temperature_k[-1].mean()<c.initial_k
    H=c.volumetric_heat_capacity_j_m3k*r.temperature_k+c.latent_heat_j_m3*r.beta_fraction
    assert np.allclose(H,H[0],rtol=1e-10)
    assert r.diagnostics(c)["relative_energy_residual"]<1e-9


def test_zero_latent_symmetric_2d_plate_matches_existing_half_slab():
    from pinneapple_simulation.metallurgy.phase_heat_treatment import HeatTreatmentConfig,solve_heat_treatment
    c=PhasePlateConfig(nx=4,nz=24,latent_heat_j_m3=0.,top_film_w_m2k=180.,bottom_film_w_m2k=180.,
        left_film_w_m2k=0.,right_film_w_m2k=0.,bottom_offset_k=0.,left_offset_k=0.,right_offset_k=0.)
    r=solve_phase_plate(c)
    legacy=solve_heat_treatment(HeatTreatmentConfig(half_thickness_m=c.thickness_m/2,width_m=c.width_m,
        length_m=c.length_m,film_w_m2k=180.,cells=24,steps_per_stage=160))
    assert abs(r.temperature_k[-1].mean()-legacy.temperature_k[-1].mean())<4.
    assert np.max(abs(r.temperature_k[-1]-r.temperature_k[-1,:,::-1]))<1e-7


def test_native_plate_audit_and_tamper(tmp_path):
    from examples.industrial_lpm.phase_plate import simulate_native,audit_native
    c=PhasePlateConfig(nx=8,nz=6)
    _,q,y=simulate_native({}, {},tmp_path/"native",config=c)
    p=tmp_path/"native"/"native_fields.npz"
    phase,kin,energy=audit_native(p,{}, {},q,y,config=c)
    assert max(phase,kin,energy)<1e-9
    with np.load(p,allow_pickle=False) as a:
        altered={k:a[k] for k in a.files}
    altered["latent_inventory_j"]=altered["latent_inventory_j"].copy()
    altered["latent_inventory_j"][-1]+=1.
    np.savez_compressed(tmp_path/"tampered.npz",**altered)
    with pytest.raises(ValueError,match="energy ledger"):
        audit_native(tmp_path/"tampered.npz",{}, {},q,y,config=c)


def test_actual_optional_synthetic_tdb_closure_and_coupled_table(tmp_path):
    pytest.importorskip("pycalphad")
    from pinneapple_simulation.metallurgy.tdb_equilibrium import SYNTHETIC_TDB,binary_tdb_equilibrium
    p=tmp_path/"synthetic.tdb";p.write_text(SYNTHETIC_TDB)
    r=binary_tdb_equilibrium(p,"AL","NI",("ALPHA","BETA"),np.linspace(600.,1200.,7),.34)
    assert np.max(abs(r.amounts.sum(1)-1))<1e-6
    assert np.max(abs(r.b_component_amounts.sum(1)-.34))<1e-6
    tab=r.phase_table("BETA")
    assert tab.beta_fraction[-1]>tab.beta_fraction[0]
    c=PhasePlateConfig(nx=6,nz=6,heat_duration_s=30.,soak_duration_s=30.,cool_duration_s=30.)
    heat=solve_phase_plate(c,table=tab)
    assert heat.diagnostics(c)["relative_energy_residual"]<1e-9
