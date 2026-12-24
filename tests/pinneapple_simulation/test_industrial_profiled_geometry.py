"""Geometry contracts independent of external solver binaries.

Native engine campaigns are separate; geometry tests do not imply physics
correctness, convergence or model training.
"""
import numpy as np
import pytest

from examples.industrial_lpm.advanced_reservoir import eclipse_geometry, grid_arrays
from examples.industrial_lpm.advanced_structural import design
from examples.industrial_lpm.industrial_geometry import (
    curved_stiffened_panel, drill_tool_joint, furnace_lining, reservoir_geometry,
    validate_hex,
)

G_RES=dict(length_m=600.,width_m=450.,thickness_m=42.,dip_m=24.,dome_relief_m=15.)
O_RES=dict(base_permx_md=100.,channel_contrast=2.5,channel_width_fraction=.15,channel_meander=.15,
           injection_m3_day=140.,producer_bhp_bar=201.)
G_FURNACE=dict(hearth_radius_m=3.,height_m=16.,lining_thickness_m=.45,belly_ratio=1.25,throat_ratio=.70)
G_DRILL=dict(length_m=.5,outer_radius_m=.06,inner_radius_m=.04,upset_ratio=1.35)
G_HULL=dict(length_m=1.3,height_m=.8,curvature_radius_m=4.,plate_thickness_m=.03,rib_height_m=.055)


@pytest.mark.parametrize(("fn","g","counts"),[
    (furnace_lining,G_FURNACE,(7488,6400,4224)),
    (drill_tool_joint,G_DRILL,(1280,864,1536)),
    (reservoir_geometry,G_RES,(702,480,784)),
    (curved_stiffened_panel,G_HULL,(1131,672,1664)),
])
def test_native_domain_geometry(fn,g,counts,tmp_path):
    mesh=fn(g)[0]
    assert (len(mesh.nodes),len(mesh.cells),len(mesh.surface_triangles))==counts
    assert np.all(mesh.volumes>0) and np.allclose(np.linalg.norm(mesh.normals,axis=1),1.)
    mesh.export(tmp_path)
    with np.load(tmp_path/"geometry.npz") as d:
        assert np.array_equal(d["surface_triangles"],mesh.surface_triangles)
        assert np.array_equal(d["hex_cells"],mesh.cells)
    assert len([line for line in (tmp_path/"surface.obj").read_text().splitlines() if line.startswith("f ")])==counts[2]
    invalid=mesh.cells.copy();invalid[0,[0,1]]=invalid[0,[1,0]]
    with pytest.raises(ValueError):validate_hex(mesh.nodes,invalid)


def test_reservoir_corner_point_order_and_heterogeneity():
    mesh,grid,k,poro=grid_arrays(G_RES,O_RES)
    coord,z=eclipse_geometry(grid)
    assert len(coord)==13*9*6 and len(z)==480*8
    assert np.ptp(grid[:,:,0,2])>10. and np.ptp(grid[:,:,-1,2]-grid[:,:,0,2])>0
    assert k.shape==poro.shape==(12,8,5)
    assert np.max(k[:,:,2])<np.max(k[:,:,1])
    assert np.all((poro>0)&(poro<1))
    # Explicit i-fastest mapping of first and last cell corners.
    a=grid[0:2,0:2,0:2].reshape(-1,3)
    assert set(map(tuple,mesh.nodes[mesh.cells[0]]))==set(map(tuple,a))


def test_structural_decks_use_real_topology_and_loads():
    deck,mesh,load,support,_=design("drill_tool_joint",G_DRILL,dict(young_modulus_pa=205e9,poisson_ratio=.29,axial_force_n=8e4))
    assert np.isclose(load[:,2].sum(),8e4)
    assert "*ELEMENT, TYPE=C3D8" in deck and support.any()
    assert len(mesh.cells)==864
    _,mesh2,load2,support2,_=design("civil_stiffened_hull_panel",G_HULL,dict(young_modulus_pa=205e9,poisson_ratio=.29,top_submergence_m=2.))
    assert np.linalg.norm(load2.sum(0))>1000 and support2.any() and len(mesh2.cells)==672


def test_remaining_profiled_components():
    from examples.industrial_lpm.industrial_geometry import tapered_crash_box, profiled_material_coupon
    from examples.industrial_lpm.advanced_mechanics import _lumped_mass, crash_deck, coupon_deck
    g={"length_m":.15,"width_m":.045,"depth_m":.04,"wall_thickness_m":.0035,"waist_ratio":.8}
    m=tapered_crash_box(g)
    assert len(m.cells)==640 and len(m.nodes)==1008 and np.all(m.volumes>0)
    assert np.ptp(m.nodes[np.isclose(m.nodes[:,0],0),1])>np.ptp(m.nodes[np.isclose(m.nodes[:,0],.075),1])
    masses=_lumped_mass(m,1000.)
    assert np.all(masses>0) and np.isclose(masses.sum()/1000.,m.volumes.sum(),rtol=.02)
    deck,component,wall,end,gap=crash_deck(g,{"young_modulus_pa":1e8,"density_kg_m3":1000.,"speed_m_s":2.})
    assert "*DYNAMIC, EXPLICIT=2" in deck and "*CONTACT PAIR" in deck
    assert len(component.cells)==640 and wall.nodes[:,0].min()>component.nodes[:,0].max()
    assert end>gap/2.
    g={"length_m":.05,"grip_width_m":.01,"depth_m":.01,"gauge_ratio":.7}
    coupon=profiled_material_coupon(g)
    assert len(coupon.cells)==224 and len(coupon.nodes)==435
    assert np.ptp(coupon.nodes[np.isclose(coupon.nodes[:,0],0),1])>np.ptp(coupon.nodes[np.isclose(coupon.nodes[:,0],.025),1])
    deck,_,tip,displacement=coupon_deck(g,{"young_modulus_pa":2e9,"poisson_ratio":.3,"yield_stress_pa":1e7,"hardening_modulus_pa":1e8,"peak_compression":.015})
    assert "*PLASTIC, HARDENING=ISOTROPIC" in deck and "*BOUNDARY, OP=NEW" in deck and len(tip)>0 and displacement<0


def test_refined_double_pipe_native_candidate():
    from examples.industrial_lpm.advanced_cht import generate_inputs
    g={"inner_radius_m":.021,"wall_thickness_m":.003,"cold_gap_m":.015,"length_m":.55}
    o={"hot_mass_kg_s":.01,"cold_mass_kg_s":.013,"hot_inlet_k":325.,"cold_inlet_k":294.,"wall_conductivity_w_m_k":16.}
    p,files,n=generate_inputs(g,o)
    assert n==13312 and p["geometry"]["length_m"]==.55
    assert p["mesh"]["sectors"]==32 and "arc" in files["system/blockMeshDict"]
    assert "chtMultiRegionFoam" in files["system/controlDict"]
