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
