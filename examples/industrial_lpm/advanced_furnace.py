"""Profiled blast-furnace refractory solid, native DOLFINx conduction only.

Real tagged annular volume spans hearth, bosh, belly, stack and throat. No
reacting burden, gas, flow, slag, chemistry, cooling circuit or plant claims.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from .industrial_geometry import furnace_lining

CASE_NAME="furnace_lining"
STEPS=24


def tagged_domain(geometry):
    """Construct native first-order hexahedra; tag real external facets by vertex IDs."""
    from mpi4py import MPI
    from basix.ufl import element
    from dolfinx import mesh as dm
    import ufl
    from pinneapple_simulation.external_solvers.fenics import FenicsTaggedMesh

    generated,labels=furnace_lining(geometry)
    perm=[0,1,3,2,4,5,7,6]
    domain=dm.create_mesh(MPI.COMM_SELF,generated.cells[:,perm],generated.nodes,
                          ufl.Mesh(element("Lagrange","hexahedron",1,shape=(3,))))
    dim=domain.topology.dim;fdim=dim-1
    domain.topology.create_connectivity(fdim,dim)
    facets=np.sort(np.asarray(dm.exterior_facet_indices(domain.topology),dtype=np.int32))
    geo_dofs=dm.entities_to_geometry(domain,fdim,facets,False)
    input_ids=np.asarray(domain.geometry.input_global_indices)
    groups={"inside":1,"outside":2,"bottom":3,"top":4}
    expected={tuple(sorted(face)):groups[tag] for face,tag in zip(generated.surface_faces,labels,strict=True)}
    actual=[tuple(sorted(input_ids[row].tolist())) for row in geo_dofs]
    if len(actual)!=len(expected) or set(actual)!=set(expected):
        raise ValueError("native exterior does not match generated furnace topology")
    tags=dm.meshtags(domain,fdim,facets,np.array([expected[key] for key in actual],dtype=np.int32))
    if len(input_ids)!=len(generated.nodes) or set(input_ids.tolist())!=set(range(len(generated.nodes))) or not np.allclose(domain.geometry.x[:,:3],generated.nodes[input_ids],rtol=0,atol=1e-12):
        raise ValueError("native mesh does not retain generated physical domain nodes")
    return FenicsTaggedMesh(domain,tags,groups),generated,labels


def simulate_native(g,o,folder):
    from pinneapple_simulation.external_solvers.fenics import (FenicsLinearOptions,FenicsScalarBoundary,FenicsScalarProblem,FenicsTimeGrid,solve_native)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    domain,mesh,labels=tagged_domain(g)
    config=FenicsScalarProblem(mesh=domain,
        boundaries=(FenicsScalarBoundary("inside","robin",o["hot_bulk_k"],transfer=o["hot_film_w_m2_k"]),
                    FenicsScalarBoundary("outside","robin",o["cold_bulk_k"],transfer=o["cold_film_w_m2_k"])),
        conductivity=o["conductivity_w_m_k"],capacity=o["capacity_j_m3_k"],time=FenicsTimeGrid(o["report_time_s"]/STEPS,STEPS,initial=o["cold_bulk_k"]),
        options=FenicsLinearOptions(degree=1,include_cell_fields=True),field_name="temperature_k",field_units="K",flux_units="W/m^2")
    native=solve_native(config)
    q=np.asarray(native.coordinates);target=np.asarray(native.values[-1]);hist=np.asarray(native.values)
    if len(native.times)!=STEPS+1 or not np.isclose(native.times[-1],o["report_time_s"]) or target.shape!=(len(q),1) or not np.isfinite(hist).all() or any(d["ksp_reason"]<=0 for d in native.diagnostics):
        raise RuntimeError("incomplete native furnace reference")
    if hist.min()<o["cold_bulk_k"]-2. or hist.max()>o["hot_bulk_k"]+2.:
        raise RuntimeError("native furnace conduction history outside physical envelope; refusing LPM labels")
    if len(q)!=len(mesh.nodes) or len(native.connectivity)!=len(mesh.cells):raise ValueError("native furnace mesh count mismatch")
    mesh.export(folder)
    np.savez_compressed(folder/"native_fields.npz",dof_coordinates_m=q,dof_connectivity=native.connectivity,time_s=native.times,
                        temperature_k=hist,cell_coordinates_m=native.cell_coordinates,cell_heat_flux_w_m2=native.cell_values,lpm_query_m=q,lpm_temperature_k=target,
                        surface_group=labels)
    report={"solver":"DOLFINx/PETSc transient refractory conduction","version":native.provenance["dolfinx_version"],"source":native.provenance,
            "geometry_parameters":g,"operating_parameters":o,"geometry":"profiled faceted annular lining solid; real DOLFINx exterior tags and coordinate match verified",
            "boundary_groups":{key:int(np.count_nonzero(labels==key)) for key in np.unique(labels)},"n_hex_cells":len(mesh.cells),"n_surface_triangles":len(mesh.surface_triangles),
            "native_dof_count":len(q),"native_final_time_s":float(native.times[-1]),"native_temperature_min_k":float(hist.min()),"native_temperature_max_k":float(hist.max()),
            "volume_m3":float(mesh.volumes.sum()),"diagnostics":native.diagnostics,"limitations":"Simplified homogeneous refractory profile, Robin inner/outer prescribed bulk temperatures, insulated end caps; no coupled reaction, burden, radiation, cooling, material-layer interfaces, plant validation or production approval."}
    (folder/"provenance.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return mesh,q,target


def make(case_name,native_dir):
    import pinneapple as pp
    if case_name!=CASE_NAME:raise ValueError(case_name)
    problem=pp.lpm.problem(CASE_NAME,dim=3,title="Profiled blast furnace refractory lining: transient conduction",domain="industrial thermal engineering",
        fields={"temperature_k":"K"},field_scale=(1000.,),characteristic_length_m=16.,
        geometry_params={"hearth_radius_m":(2.7,3.4),"height_m":(14.,18.),"lining_thickness_m":(.38,.52),"belly_ratio":(1.18,1.32),"throat_ratio":(.65,.8)},
        operating_params={"conductivity_w_m_k":(1.5,2.5),"capacity_j_m3_k":(1.6e6,2.4e6),"hot_bulk_k":(1350.,1550.),"cold_bulk_k":(295.,320.),
                          "hot_film_w_m2_k":(50.,90.),"cold_film_w_m2_k":(8.,20.),"report_time_s":(1800.,7200.)},
        tolerance=.05,reference={"name":"DOLFINx native profiled refractory conduction","implements":"solver","provenance":"Actual native matched first-order hex domain, exterior tags, converged thermal histories","licence":"Apache-2.0"})
    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label):raise ValueError("unsafe native label")
        mesh,q,t=simulate_native(spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=mesh.points,normals=mesh.normals,query=q,target=t)
    return problem,simulate
