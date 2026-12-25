"""Offline 3-D evidence plates from hash-checked locked native LPM arrays.

The rendered primitive is an actual native query point, never interpolated data.
Geometry context is actual archived surface sampling; where available, mesh
connectivity is drawn without changing the query coordinates or field values.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

PRIMARY = {"cornerpoint_waterflood_balance":"water_saturation", "civil_profiled_lining_thermal": "final_temperature_rise_k", "countercurrent_axisymmetric_cht":"final_temperature_rise_k", "civil_profiled_plasticity": "equivalent_plastic_strain", "civil_drill_joint_static": "axial_displacement_m", "civil_warm_water_storage": "final_temperature_rise_k", "academic_wave_calibration_box": "scalar_final", "civil_biaxial_stress_invariant":"von_mises_pa", "civil_stepped_transient_solid": "peak_temperature_rise_k", "civil_solid_necked_coupon": "axial_displacement_m", "civil_grooved_annular_coupon":"axial_displacement_m", "civil_water_pipe_elastic_ring": "ux_m", "civil_thermoelastic_coupon":"temperature_rise_k", "civil_solid_heat_opening": "temperature_rise_k", "academic_riemann_conservation": "density", "abstract_three_state_bilinear_exchange": "state_a", "academic_disk_radial": "flux", "abstract_bounded_weak_parameter_integral": "integral", "academic_annular_harmonic": "scalar", "civil_static_annular_torsion": "ux_m", "civil_lining_thermal_bridges": "temperature_k", "abstract_linear_reaction_diffusion": "scalar_final", "academic_poisson_mixed": "scalar", "civil_plane_stress_tapered_coupon": "uy_m", "civil_plane_strain_hole": "ux_m", "abstract_two_compartment_transfer": "state_a", "civil_circular_pipe_openfoam": "ux_m_s", "civil_pcb_transient_sheet": "peak_temperature_rise_k", "abstract_bistable_diffusion": "scalar_final", "academic_periodic_taylor_green": "u", "academic_nfw_radial": "potential", "civil_phasefield_tensile_coupon": "damage", "civil_shelf_bracket": "uz_m", "civil_static_elasticity_coupon": "uz_m", "civil_cavity_openfoam": "ux_m_s", "academic_harmonic_rectangle": "scalar", "academic_lane_emden": "theta", "abstract_two_body_hamiltonian": "x1", "volterra_unit_exp": "scalar", "log_fredholm_product_integration": "scalar", "fredholm_unit_exp": "scalar", "fredholm_separable_exp": "scalar", "academic_heston_pde": "terminal_tau_call_over_strike", "civil_furnace_thermal_load": "peak_temperature_rise_k", "classroom_static_wire": "az_wb_m", "classroom_dielectric_differential": "potential_v", "low_voltage_layered_dielectric": "potential_v", "abstract_weak_integral_elliptic": "scalar", "abstract_rectangular_eigenvalues": "fundamental", "visible_glass_microrod": "intensity_normalized", "server_multi_thermal": "peak_temperature_rise_k", "civil_rack_ventilation": "peak_temperature_rise_k", "gray_angular_phonon_slab": "temperature_deviation_k", "cpu_package_cooldown": "peak_temperature_rise_k", "local_atmospheric_shallow_water": "height_anomaly_m", "civil_control_arm_cyclic_lab": "block1_equivalent_amplitude_pa", "civil_solid_rotor_pad_thermal": "peak_temperature_k", "european_log_price_call_put": "call_over_strike", "civil_axisymmetric_compression_coupon": "sigma_zz_pa", "civil_stationary_air_utility": "receiver_pressure_pa", "civil_stationary_building_box": "von_mises_pa", "civil_stationary_s809_low_re": "speed_m_s", "civil_spm_servo_magnetic": "flux_magnitude_t", "steel_footbridge_frame": "downward_deflection_m", "plate_fin_heatsink_conjugate": "temperature_k", "civil_water_distribution_eps": "pressure_head_m", "steam_pipe_insulation_multilayer": "temperature_k", "civil_pump_meridional_npsh": "pressure_abs_pa", "civil_water_main_transient": "pressure_abs_pa", "civil_formed_head_vessel": "von_mises_pa", "shell_tube_cooler_baffled": "temperature_k", "axisymmetric_pipe_integrity": "von_mises_pa", "layered_biot_2d": "peak_compaction_m", "thermal_gas_liquid_flowline": "temperature_k", "layered_compositional_2d": "vapor_volume_fraction", "reservoir_layered_history_match": "water_saturation", "civil_virtual_pulse_echo_3d": "echo_peak_pa", "machining_tool_holder_3d": "peak_temperature_k", "metal_hatch_additive": "peak_liquid_fraction", "multipass_welding_deposited": "peak_liquid_fraction", "refractory_recession_rz": "recession_m", "binary_phase_heat_treatment_refined": "beta_fraction", "steel_casting_graded": "liquid_fraction", "metal_rolling_bite_refined": "equivalent_plastic_strain", "iron_reduction_axisymmetric": "oxygen_removal_fraction", "integrated_pipe_integrity": "remaining_thickness_m", "layered_biot_consolidation": "peak_compaction_m", "transient_gas_liquid_flowline": "gas_volume_fraction", "binary_compositional_displacement": "co2_mole_fraction", "reservoir_history_match_fv": "water_saturation", "civil_virtual_pulse_echo": "echo_peak_pa", "machining_tool_wear": "temperature_k", "metal_layerwise_additive": "peak_liquid_fraction", "multipass_welding_section": "section_sigma_xx_pa", "sheet_punch_springback": "uz_residual_m", "refractory_recession_life": "temperature_k", "binary_phase_heat_treatment": "beta_fraction", "steel_continuous_casting": "liquid_fraction", "metal_rolling_bite": "equivalent_plastic_strain", "iron_reduction_shaft": "oxygen_removal_fraction", "exchanger_cht": "temperature_k", "furnace_wall": "temperature_k",
           "drill_pipe": "sigma_zz", "automotive_impact": "sigma_xx",
           "oil_reservoir": "water_saturation", "civil_hull_panel": "von_mises",
           "elastoplastic_coupon": "equivalent_plastic_strain", "oil_reservoir_corner_point": "water_saturation",
           "furnace_lining": "temperature_k", "drill_tool_joint": "sigma_zz",
           "civil_stiffened_hull_panel": "von_mises", "exchanger_double_pipe_refined": "temperature_k",
           "automotive_crash_box": "sigma_xx", "elastoplastic_profiled_coupon": "equivalent_plastic_strain",
           "civil_full_ship_axial_refined": "von_mises", "civil_full_ship": "von_mises", "automotive_full_car_impact": "von_mises",
           "civil_aerospace_ground_storage": "temperature_k"}


def _hash(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _write(p, data):
    p = Path(p)
    temp = p.with_suffix(p.suffix+".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(p)


def _checked(root, name, sha):
    p = (root/name).resolve()
    if not p.is_relative_to(root.resolve()) or _hash(p) != sha:
        raise ValueError(f"Missing or hash-mismatched artifact: {name}")
    return p


def _xyz(a, *, planar=False):
    a = np.asarray(a, dtype=float)
    if planar and a.ndim == 2 and a.shape[1] == 2:
        a = np.column_stack((a,np.zeros(len(a))))
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Finite native 3-D coordinates required")
    return a


def _range(a, b):
    lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    if lo == hi:
        pad = max(1e-12, abs(lo)*1e-6)
        return [lo-pad, hi+pad]
    return [lo, hi]


def _mesh_context(case, root, record):
    """Use archived mesh node/element arrays only; no guessed topology.

    Return edge endpoints for native C3D8 elements and rectilinear Q1 cells.
    Surface cloud remains explicit if no compatible connectivity is archived.
    """
    files = record.get("files", {})
    native = (root/record["native_dir"]).resolve()
    if not native.is_relative_to(root.resolve()):
        raise ValueError("Unsafe native artifact directory")
    # Advanced profiled variants archive actual source-matched geometry and
    # oriented exterior faces. Draw real exterior quad edges, not guessed
    # triangulation of cell centres. The sibling OBJ is the extracted surface.
    if case == "integrated_pipe_integrity":
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"])
            faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid archived initial pipe envelope")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":"Initial pipe annular envelope and actual axial section queries; final radius sections archived separately, not a 3-D FEA model",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case in {"transient_gas_liquid_flowline","thermal_gas_liquid_flowline","axisymmetric_pipe_integrity","civil_formed_head_vessel","countercurrent_axisymmetric_cht"}:
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"])
            faces=d["surface_triangles"]
        if faces.ndim!=2 or faces.shape[1]!=3 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid archived pipe envelope")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%3])))) for row in faces for i in range(3)})
        return xyz[np.asarray(edges)].tolist(),{"representation":("Revolved initial axisymmetric FE mesh envelope, initial logical-cell queries; final native geometry archived separately; not 3-D FEA" if case in {"axisymmetric_pipe_integrity","civil_formed_head_vessel"} else "Faceted inclined pipe display envelope, actual centerline cross-section averages; no 3-D CFD solution"),
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case in {"machining_tool_wear","machining_tool_holder_3d"}:
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"])
            faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid archived insert envelope")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":("Actual 3-D insert/holder thermal mesh, fixed wear geometry" if case=="machining_tool_holder_3d" else "Insert box envelope, actual 1-D normal-depth thermal queries; not a worn shape or 3-D solution"),
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case in {"refractory_recession_life", "refractory_recession_rz"}:
        name = "geometry.npz"
        p = _checked(native, name, files[name]["sha256"])
        with np.load(p, allow_pickle=False) as d:
            xyz = _xyz(d["vertices_m"])
            faces = d["surface_quad_faces"]
        if faces.ndim != 2 or faces.shape[1] != 4 or faces.min() < 0 or faces.max() >= len(xyz):
            raise ValueError("Invalid archived initial refractory envelope")
        edges = sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(), {
            "representation":"Initial annular reference envelope and layer-index mapped radial or r-z queries; final geometry archived separately, not 3-D solver data",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "binary_phase_heat_treatment_refined":
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"]);faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid refined heat-treatment plate geometry")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":"actual full-section 2D FV plate bricks, extruded uniform length; spatial thermal/phase gradients in width and thickness",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "binary_phase_heat_treatment":
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"]); faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid half-slab geometry")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":"half-slab FV bricks; actual query centres represent uniform transverse means",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case in {"metal_layerwise_additive", "metal_hatch_additive"}:
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"]);faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid final active additive coupon geometry")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":"final occupied active-layer 3-D FV geometry, historical cells masked until activation",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "layered_biot_2d":
        name="native_fields.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xz=d["nodes_xz_m"];tri=d["triangles"]
        if xz.ndim!=2 or xz.shape[1]!=2 or tri.ndim!=2 or tri.shape[1]!=3 or tri.min()<0 or tri.max()>=len(xz):
            raise ValueError("Invalid native 2D triangular topology")
        mid=record["geometry"]["thickness_m"]/2
        xyz=np.column_stack([xz[:,0],np.full(len(xz),mid),xz[:,1]])
        edges=sorted({tuple(sorted((int(r[i]),int(r[(i+1)%3])))) for r in tri for i in range(3)})
        return xyz[np.asarray(edges)].tolist(),{"representation":"Actual x-z plane-strain FE triangular mesh at fixed mid-thickness, not 3D field",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "layered_biot_consolidation":
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"]);faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid layered consolidation slab geometry")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":"Actual layered 1-D axial control volumes, transverse averages; not a deformed 3-D basin",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case in {"binary_compositional_displacement", "layered_compositional_2d"}:
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            xyz=_xyz(d["vertices_m"]);faces=d["surface_quad_faces"]
        if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
            raise ValueError("Invalid compositional FV slab geometry")
        edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(),{"representation":("Actual 2-D layered reservoir cells extruded through fixed thickness; transverse pressure/phase flow resolved" if case=="layered_compositional_2d" else "1-D axial FV slab control volumes; transverse means, not multidimensional pressure/phase field"),
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "civil_virtual_pulse_echo_3d":
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            f=d["faces_m"]
        if f.ndim!=3 or f.shape[1:]!=(4,3) or not np.isfinite(f).all():
            raise ValueError("Invalid archived 3D acoustic interface")
        segments=np.stack((f,np.roll(f,-1,axis=1)),axis=2).reshape(-1,2,3)
        return segments.tolist(),{"representation":"Actual rectangular coupon and voxel-staircase inclusion interface; probe query features, not volumetric surrogate field",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "civil_virtual_pulse_echo":
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            e=d["edges_m"]
        if e.ndim!=3 or e.shape[1:]!=(2,2) or not np.isfinite(e).all():
            raise ValueError("Invalid archived 2-D acoustic interface")
        segments=np.concatenate((e,np.zeros((*e.shape[:2],1))),axis=-1)
        return segments.tolist(),{"representation":"actual 2-D coupon outline and rasterized impedance interface; physical probe queries, not volumetric field",
            "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case in {"sheet_three_tool_bending", "sheet_three_tool_bending_frictionless"}:
        names=("geometry.npz","punch_geometry/geometry.npz","left_support_geometry/geometry.npz","right_support_geometry/geometry.npz","loaded_sheet/geometry.npz","released_sheet/geometry.npz")
        segments=[]
        for name in names:
            p=_checked(native,name,files[name]["sha256"])
            with np.load(p,allow_pickle=False) as d:
                xyz=_xyz(d["vertices_m"]);faces=d["surface_quad_faces"]
            if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
                raise ValueError("Invalid archived three-tool topology")
            edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
            segments.extend(xyz[np.asarray(edges)].tolist())
        return segments,{"representation":"Actual initial three tools and sheet; overlaid native loaded and released sheets (different snapshots, not simultaneous geometry)",
            "files":{name:files[name]["sha256"] for name in names}}
    if case == "sheet_punch_springback":
        names=("geometry.npz","punch_geometry/geometry.npz","released_sheet/geometry.npz")
        segments=[]
        for name in names:
            p=_checked(native,name,files[name]["sha256"])
            with np.load(p,allow_pickle=False) as d:
                xyz=_xyz(d["vertices_m"]); faces=d["surface_quad_faces"]
            if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
                raise ValueError("Invalid archived sheet topology")
            edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
            segments.extend(xyz[np.asarray(edges)].tolist())
        return segments,{"representation":"actual initial sheet, returned punch, and residual springback exterior mesh",
            "files":{name:files[name]["sha256"] for name in names}}
    if case == "metal_rolling_bite_refined":
        names=("geometry.npz","upper_roll/geometry.npz","lower_roll/geometry.npz","deformed_strip/geometry.npz")
        segments=[]
        for name in names:
            p=_checked(native,name,files[name]["sha256"])
            with np.load(p,allow_pickle=False) as d:
                xyz=_xyz(d["vertices_m"]);faces=d["surface_quad_faces"]
            if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
                raise ValueError("Invalid paired-roll native topology")
            edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
            segments.extend(xyz[np.asarray(edges)].tolist())
        return segments,{"representation":"actual full-cross-section half-bite strip and opposed rounded work-roll segments, including native deformed strip",
            "files":{name:files[name]["sha256"] for name in names}}
    if case == "metal_rolling_bite":
        names=("geometry.npz","roll_geometry/geometry.npz")
        segments=[]
        for name in names:
            p=_checked(native,name,files[name]["sha256"])
            with np.load(p,allow_pickle=False) as d:
                xyz=_xyz(d["vertices_m"]); faces=d["surface_quad_faces"]
            if faces.ndim!=2 or faces.shape[1]!=4 or faces.min()<0 or faces.max()>=len(xyz):
                raise ValueError("Invalid archived roll-bite topology")
            edges=sorted({tuple(sorted((int(row[i]),int(row[(i+1)%4])))) for row in faces for i in range(4)})
            segments.extend(xyz[np.asarray(edges)].tolist())
        return segments,{"representation":"actual undeformed symmetric strip and curved work-roll meshes",
            "files":{name:files[name]["sha256"] for name in names}}
    if case in {"iron_reduction_shaft", "iron_reduction_axisymmetric"}:
        name = "geometry.npz"
        p = _checked(native, name, files[name]["sha256"])
        with np.load(p, allow_pickle=False) as d:
            xyz = _xyz(d["vertices_m"])
            faces = d["surface_triangles"]
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= len(xyz):
            raise ValueError("Invalid archived cylindrical geometry surface")
        edges = sorted({tuple(sorted((int(row[i]), int(row[(i+1)%3])))) for row in faces for i in range(3)})
        return xyz[np.asarray(edges)].tolist(), {
            "representation": ("cylinder display surface; actual solver uses annular r-z cells, meridional values" if case == "iron_reduction_axisymmetric" else "cylinder display surface; actual solver uses axial slabs and cross-section averages"),
            "file": str(Path(record["native_dir"])/name), "sha256": files[name]["sha256"]}
    if case in {"reservoir_history_match_fv", "reservoir_layered_history_match", "multipass_welding_section", "multipass_welding_deposited", "steel_continuous_casting", "steel_casting_graded", "oil_reservoir_corner_point","cornerpoint_waterflood_balance", "furnace_lining", "drill_tool_joint", "civil_stiffened_hull_panel",
                "exchanger_double_pipe_refined", "automotive_crash_box", "elastoplastic_profiled_coupon", "civil_profiled_plasticity", "civil_profiled_lining_thermal",
                "civil_full_ship_axial_refined", "civil_full_ship", "automotive_full_car_impact", "civil_aerospace_ground_storage"}:
        name = "geometry.npz"
        p = _checked(native, name, files[name]["sha256"])
        with np.load(p, allow_pickle=False) as d:
            xyz = _xyz(d["vertices_m"])
            faces = d["surface_quad_faces"]
            if faces.ndim != 2 or faces.shape[1] != 4 or faces.min() < 0 or faces.max() >= len(xyz):
                raise ValueError("Invalid archived exterior mesh topology")
            edges = sorted({tuple(sorted((int(row[i]), int(row[(i+1)%4])))) for row in faces for i in range(4)})
        return xyz[np.asarray(edges)].tolist(), {
            "representation": "actual solver-domain exterior quadrilateral mesh edges",
            "file": str(Path(record["native_dir"])/name), "sha256": files[name]["sha256"]}
    # CalculiX C3D8/C3D8I generated deck is the native mesh source of truth.
    if case in {"civil_hull_panel", "elastoplastic_coupon", "drill_pipe", "automotive_impact"}:
        name = "ccx/job.inp"
        if name in files:
            p = _checked(native, name, files[name]["sha256"])
            nodes, cells, mode = {}, [], ""
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("**"):
                    continue
                if line.startswith("*"):
                    token = line.upper().replace(" ", "")
                    mode = "node" if token.split(",",1)[0] == "*NODE" else (
                        "hex" if token.startswith("*ELEMENT,") and any(
                            item in token.split(",") for item in ("TYPE=C3D8", "TYPE=C3D8I")) else "")
                    continue
                data = line.split(",")
                if mode == "node":
                    nodes[int(data[0])] = [float(x) for x in data[1:4]]
                if mode == "hex":
                    if len(data) != 9:
                        raise ValueError("Expected native 8-node hexahedra")
                    cells.append([int(x) for x in data[1:]])
            ij = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
            edge_ids = sorted({tuple(sorted((r[i],r[j]))) for r in cells for i,j in ij})
            if edge_ids:
                return [[nodes[i],nodes[j]] for i,j in edge_ids], {
                    "representation":"native CalculiX hexahedral mesh edges", "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    # Rectilinear OPM grid edges are archived as the native physical grid axes.
    if case == "oil_reservoir" and "geometry.npz" in files:
        name="geometry.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            axes=[d[k] for k in ("x_edges_m","y_edges_m","depth_below_top_edges_m")]
        import itertools
        edges=[]
        for idx in itertools.product(*(range(len(a)) for a in axes)):
            p=[float(a[i]) for a,i in zip(axes,idx,strict=True)]
            for j,a in enumerate(axes):
                if idx[j]+1<len(a):
                    q=p.copy();q[j]=float(a[idx[j]+1]);edges.append([p,q])
        return edges,{"representation":"archived native rectilinear OPM cell grid edges", "file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    if case == "furnace_wall" and "native_fields.npz" in files:
        name="native_fields.npz"
        p=_checked(native,name,files[name]["sha256"])
        with np.load(p,allow_pickle=False) as d:
            vertices=_xyz(d["dof_coordinates_m"])
            conn=d["dof_connectivity"]
        if conn.ndim!=2 or conn.shape[1] not in (4,8) or conn.min()<0 or conn.max()>=len(vertices):
            raise ValueError("Unsupported native FEM connectivity")
        edges=set()
        for row in conn:
            ij=[(i,j) for i in range(len(row)) for j in range(i+1,len(row))]
            if len(row)==8:
                ij=[(i,j) for i,j in ij if np.count_nonzero(np.abs(vertices[row[i]]-vertices[row[j]])>1e-10)==1]
                if len(ij)!=12:
                    raise ValueError("Native Q1 cell not rectilinear")
            edges.update(tuple(sorted((int(row[i]),int(row[j])))) for i,j in ij)
        return vertices[np.asarray(sorted(edges))].tolist(),{"representation":"archived native FEM cell edges","file":str(Path(record["native_dir"])/name),"sha256":files[name]["sha256"]}
    return [], {"representation": "native surface samples only; no topology reconstructed"}


def load_scene(out, label=None):
    """Use exactly one locked case, default deterministic first label (not best)."""
    out = Path(out).resolve()
    manifest = _json(out/"dataset/manifest.json")
    family = manifest["family"]
    records = {r["label"]:r for r in manifest["designs"]}
    view = _json(out/"model/view.json")
    locked = sorted(r["label"] for r in view["designs"] if r["split"] == "locked")
    if not locked or len(set(locked)) != len(locked):
        raise ValueError("Unique locked labels required")
    label = locked[0] if label is None else label
    if label not in locked:
        raise ValueError("Only locked held-out labels are renderable")
    record = records[label]
    report_path = out/"locked_veriphysics.json"
    verif = _json(report_path)
    evidence = _json(out/"model/industrial_veriphysics.json")
    if evidence["sha256"] != _hash(report_path) or evidence["verdict"] != verif["verdict"]:
        raise ValueError("VeriPhysics report does not match its saved pointer")
    report = next(r for r in verif["locked_case_reports"] if r["label"] == label)
    p = _checked(out, Path("locked_predictions")/(label+".npz"), report["prediction_sha256"])
    dataset = _checked(out/"dataset", record["file"], record["sha256"])
    with np.load(p, allow_pickle=False) as d, np.load(dataset, allow_pickle=False) as ds:
        raw_query = d["query_m"]
        planar = raw_query.ndim == 2 and raw_query.shape[1] == 2
        query = _xyz(raw_query,planar=planar)
        surface = _xyz(ds["points"]*family["characteristic_length_m"],planar=planar)
        expected = ds["query"]*family["characteristic_length_m"]
        reference = np.asarray(d["target"],dtype=float)
        pred = np.asarray(d["prediction"],dtype=float)
        if not np.array_equal(raw_query, expected) or not np.array_equal(reference, ds["target"]*np.asarray(family["field_scale"])):
            raise ValueError("Saved locked coordinates/reference differ from hashed dataset")
    names, units = family["field_names"], family["field_units"]
    if reference.shape != (len(query), len(names)) or reference.shape != pred.shape or not np.isfinite(reference).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite/misaligned locked field payload")
    raw_manifest = _json(out/"native_manifest.json")["cases"]
    edges, context = _mesh_context(family["name"], out, raw_manifest[label])
    values = []
    for j,(name,unit) in enumerate(zip(names,units,strict=True)):
        a,b = reference[:,j], pred[:,j]
        err = b-a
        extent = max(float(np.abs(err).max()),1e-12)
        values.append({"name":name,"unit":unit,"native":a.tolist(),"prediction":b.tolist(),"error":err.tolist(),
                       "scale":_range(a,b),"error_scale":[-extent,extent],
                       "rmse":float(np.sqrt(np.square(err).mean()))})
    scope = family["title"]
    return {"case":family["name"], "title":scope,"label":label,"geometry_id":record["geometry_id"],
            "geometry":record["geometry"],"operating":record["operating"],"query":query.tolist(),"surface":surface.tolist(),
            "edges":edges,"mesh_context":context,"coordinate_dimension":2 if planar or family["name"] in ("abstract_three_state_bilinear_exchange", "abstract_bounded_weak_parameter_integral", "academic_annular_harmonic", "abstract_linear_reaction_diffusion", "abstract_two_compartment_transfer", "academic_poisson_mixed", "abstract_bistable_diffusion", "academic_periodic_taylor_green", "academic_harmonic_rectangle", "abstract_rectangular_eigenvalues", "abstract_weak_integral_elliptic", "low_voltage_layered_dielectric", "classroom_dielectric_differential", "academic_heston_pde", "fredholm_separable_exp", "fredholm_unit_exp", "log_fredholm_product_integration", "volterra_unit_exp", "academic_disk_radial", "academic_riemann_conservation", "academic_lane_emden", "academic_nfw_radial", "abstract_two_body_hamiltonian") else 3,"fields":values,"verdict":verif["verdict"],
            "production_approved":False,"failed_checks":sum(r["status"]=="failed" for r in report["checks"]),
            "source_sha256":{"locked_prediction":_hash(p),"dataset":_hash(dataset),"veriphysics":_hash(report_path)},
            "default_field":names.index(PRIMARY.get(family["name"])) if PRIMARY.get(family["name"]) in names else 0,
            "note":("AXISYMMETRIC CIVIL STATIC MERIDIAN: r,0,z; revolved geometry context only, recovered nodal stress, not pointwise corner strength. " if family["name"] == "civil_drill_joint_static" else "AXISYMMETRIC MERIDIAN: r=0 water-bin values are cross-section volume averages, not point fields; insulation is annular cell average. No resolved water flow or full 3D physics. " if family["name"] == "civil_warm_water_storage" else "DIMENSIONLESS 3D MATHEMATICAL BOX: normalized x,y,z; no physical geometry or acoustic units. " if family["name"] == "academic_wave_calibration_box" else "DIMENSIONLESS PERIODIC SQUARE CHART: edges are periodic identifications, not walls; no physical geometry. " if family["name"] == "academic_periodic_taylor_green" else "NORMALIZED CLASSROOM OR MATHEMATICAL PLANAR DOMAIN: x and y are normalized coordinates; z=0 is display embedding. No metres or fabricated device geometry. " if family["name"] in ("academic_annular_harmonic", "abstract_linear_reaction_diffusion", "academic_poisson_mixed", "abstract_bistable_diffusion", "academic_periodic_taylor_green", "academic_harmonic_rectangle", "abstract_rectangular_eigenvalues", "abstract_weak_integral_elliptic", "low_voltage_layered_dielectric", "classroom_dielectric_differential") else "MATHEMATICAL 2D DOMAIN: x=log(S/K), y=remaining years, z=0; not metres or physical geometry. " if family["name"] == "european_log_price_call_put" else "MATHEMATICAL 2D: x=log(S/K), y=variance, z=0; snapshots at half and final mathematical tau; not metres or physical geometry. " if family["name"] == "academic_heston_pde" else "PURE DIMENSIONLESS MATHEMATICAL TIME: x is abstract t, y=z=0 display only, not metres or physical geometry. " if family["name"] in ("abstract_two_body_hamiltonian", "abstract_two_compartment_transfer", "abstract_three_state_bilinear_exchange") else "MATHEMATICAL 1D interval x in [0,L]; y,z zero display coordinates, not metres or physical geometry. " if family["name"] in ("abstract_three_state_bilinear_exchange", "abstract_bounded_weak_parameter_integral", "abstract_two_compartment_transfer", "fredholm_separable_exp", "fredholm_unit_exp", "log_fredholm_product_integration", "volterra_unit_exp", "academic_disk_radial", "academic_riemann_conservation", "academic_lane_emden", "academic_nfw_radial", "abstract_two_body_hamiltonian") else "TIME HISTORY ONLY: x encodes time as barrel length × t/duration, not an axial spatial field. Receiver geometry is context only. " if family["name"] == "civil_stationary_air_utility" else ("Original 2-D coordinates embedded at z=0; not 3-D physics. " if planar else "Undeformed native 3-D query coordinates in metres. "))+"Native and prediction share one scale; signed error = prediction − native. Point values only; no interpolation, smoothing, or deformation. Native labels are numerical, not plant measurements."}


def _palette(name):
    from matplotlib import colormaps
    return ["#%02x%02x%02x" % tuple(int(round(v*255)) for v in colormaps[name](x)[:3]) for x in np.linspace(0,1,256)]


def _project(points, center, yaw=-.84, pitch=.44):
    p = np.asarray(points)-center
    x = p[...,0]*np.cos(yaw)-p[...,1]*np.sin(yaw)
    y = p[...,0]*np.sin(yaw)+p[...,1]*np.cos(yaw)
    return np.stack((x, y*np.sin(pitch)+p[...,2]*np.cos(pitch), y*np.cos(pitch)-p[...,2]*np.sin(pitch)),axis=-1)


def render_png(scene, path, field_index):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.cm import ScalarMappable
    f = scene["fields"][field_index]
    query,surface = np.asarray(scene["query"]),np.asarray(scene["surface"])
    allp = np.vstack((query,surface))
    center = (allp.max(0)+allp.min(0))/2
    q,s = _project(query,center),_project(surface,center)
    edges = _project(np.asarray(scene["edges"]),center)[...,:2] if scene["edges"] else []
    limit = max(np.abs(np.vstack((q,s))[:,:2]).max()*1.16,1e-12)
    fig = Figure(figsize=(15,5.7),dpi=150,facecolor="#101722")
    FigureCanvasAgg(fig)
    fig.text(.04,.93,"PINNeAPPle  /  INDUSTRIAL LPM",color="#39d9d5",size=12,weight="bold")
    fig.text(.04,.86,scene["case"].replace("_"," ").title()+"   ·   "+f["name"]+" ["+f["unit"]+"]",color="#f1f5f9",size=20,weight="bold")
    fig.text(.96,.93,"VERIPHYSICS  /  "+scene["verdict"],ha="right",color="#ff9a92",size=12,weight="bold")
    fig.text(.04,.81,scene["label"]+"   ·   geometry "+str(scene["geometry_id"])+"   ·   "+str(len(query))+" true native queries   ·   held-out",color="#a5b3c7",size=11)
    for j,(name,key,scale,cmap) in enumerate((("01  NATIVE SOLVER","native",f["scale"],"turbo"),("02  LPM PREDICTION","prediction",f["scale"],"turbo"),("03  SIGNED ERROR","error",f["error_scale"],"coolwarm"))):
        ax=fig.add_axes([.035+j*.325,.22,.30,.50],facecolor="#151f2e")
        for spine in ax.spines.values(): spine.set_color("#29394b")
        ax.set(xticks=[],yticks=[],xlim=(-limit,limit),ylim=(-limit,limit),aspect="equal")
        ax.set_title(name,loc="left",color="#cbd5e1",fontsize=11,pad=9,weight="bold")
        if len(edges): ax.add_collection(LineCollection(edges,colors="#718299",linewidths=.55,alpha=.35))
        ax.scatter(s[:,0],s[:,1],s=7,c="#7589a0",alpha=.24,linewidths=0)
        order=np.argsort(q[:,2])[::-1]
        size=max(10,min(95,1400/len(q)**.5))
        ax.scatter(q[order,0],q[order,1],s=size,c=np.asarray(f[key])[order],cmap=cmap,norm=Normalize(*scale),edgecolors="#1c2534",linewidths=.32,alpha=.96)
        cax=fig.add_axes([.07+j*.325,.14,.23,.023]); cb=fig.colorbar(ScalarMappable(norm=Normalize(*scale),cmap=cmap),cax=cax,orientation="horizontal")
        cb.ax.tick_params(colors="#aebfd0",labelsize=9,length=3); cb.outline.set_edgecolor("#617287")
    fig.text(.04,.068,("AXISYMMETRIC MERIDIAN: water bins are cross-section volume averages." if scene["case"] == "civil_warm_water_storage" else "DIMENSIONLESS 3D MATHEMATICAL BOX; no physical geometry." if scene["case"] == "academic_wave_calibration_box" else "DIMENSIONLESS MATHEMATICAL RECTANGLE: half/final scalar, no physical coordinates." if scene["case"] == "abstract_linear_reaction_diffusion" else "DIMENSIONLESS PERIODIC SQUARE: chart edges are not walls." if scene["case"] == "academic_periodic_taylor_green" else "MATHEMATICAL 2D: x = log(S/K), y = years remaining; z=0. Not physical geometry." if scene["case"] == "european_log_price_call_put" else "MATHEMATICAL 2D: x = log(S/K), y = variance; not physical geometry." if scene["case"] == "academic_heston_pde" else "MATHEMATICAL TIME: x is dimensionless t, not physical geometry." if scene["case"] in ("abstract_two_body_hamiltonian", "abstract_two_compartment_transfer", "abstract_three_state_bilinear_exchange") else "MATHEMATICAL 1D interval: dimensionless x, y=z=0 display only." if scene["case"] in ("abstract_three_state_bilinear_exchange", "abstract_bounded_weak_parameter_integral", "abstract_two_compartment_transfer", "fredholm_separable_exp", "fredholm_unit_exp", "log_fredholm_product_integration", "volterra_unit_exp", "academic_disk_radial", "academic_riemann_conservation", "academic_lane_emden", "academic_nfw_radial", "abstract_two_body_hamiltonian") else "TIME ENCODED: x = barrel length × t / duration (not spatial data). Geometry is context only." if scene["case"] == "civil_stationary_air_utility" else "Exact query point clouds  ·  "+scene["mesh_context"]["representation"]+"  ·  signed error = prediction − native"),color="#aebfd0",size=10)
    fig.text(.04,.025,"Scope: numerical reference only; no interpolation or deformed geometry. Never a production approval.",color="#8295aa",size=9)
    fig.savefig(path,facecolor=fig.get_facecolor())


# Self-contained canvas renderer. All positions and fields embedded verbatim;
# software projection supports modest industrial evidence clouds, no WebGL/CDN.
HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PINNeAPPle · Industrial LPM evidence</title>
<style>body{margin:0;background:#101722;color:#e2e8f0;font:15px system-ui,sans-serif}main{max-width:1560px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;gap:12px;color:#39d9d5;font-size:13px;letter-spacing:.13em;font-weight:700}.verdict{color:#ff9a92}h1{margin:18px 0 4px;font-size:clamp(24px,4vw,38px)}p{color:#a5b3c7;line-height:1.5}label,button,select{font:inherit}button,select{background:#26364a;color:#e2e8f0;border:1px solid #536982;border-radius:6px;padding:9px 12px}.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.panel{min-width:0;background:#151f2e;border:1px solid #29394b;border-radius:10px;padding:14px}h2{font-size:14px;letter-spacing:.06em;margin:0 0 10px}canvas{display:block;width:100%;height:390px;touch-action:none;cursor:grab}.bar{height:12px;border-radius:4px}.ticks{display:flex;justify-content:space-between;color:#a5b3c7;font-size:12px;margin-top:4px}.hint{font-size:12px}pre{white-space:pre-wrap;font-size:12px;color:#9fb3c9}details{background:#151f2e;padding:12px;border-radius:8px}@media(max-width:850px){main{padding:14px}.grid{grid-template-columns:1fr}canvas{height:300px}}</style>
<main><header><span>PINNeAPPle / INDUSTRIAL LPM</span><span class="verdict" id="verdict"></span></header><h1 id="title"></h1><p id="subtitle"></p><div class="controls"><label>Physical field <select id="field"></select></label><button id="reset">Reset view</button><label><input type="checkbox" id="context" checked> Native geometry context</label><span class="hint">Drag any panel to rotate all · scroll to zoom</span></div><div class="grid" id="grid"></div><p id="note"></p><details><summary>Provenance and scope</summary><pre id="metadata"></pre></details></main>
<script id="data" type="application/json">__DATA__</script><script>
'use strict';const S=JSON.parse(document.getElementById('data').textContent);const el=id=>document.getElementById(id);const panels=[];let yaw=-.84,pitch=.44,zoom=1;let points=S.query.concat(S.surface);let center=[0,1,2].map(k=>(Math.max(...points.map(p=>p[k]))+Math.min(...points.map(p=>p[k])))/2);let radius=Math.max(...points.map(p=>Math.hypot(...p.map((x,k)=>x-center[k]))),1e-12);const descriptors=[['01 NATIVE SOLVER','native','scale','turbo'],['02 LPM PREDICTION','prediction','scale','turbo'],['03 SIGNED ERROR','error','error_scale','coolwarm']];
el('title').textContent=S.case.replaceAll('_',' ');el('verdict').textContent='VERIPHYSICS / '+S.verdict;el('subtitle').textContent=S.label+' · geometry '+S.geometry_id+' · '+S.query.length+' measured native query locations · held-out · '+S.mesh_context.representation;el('note').textContent=S.note+' No production approval.';el('metadata').textContent=JSON.stringify({title:S.title,geometry:S.geometry,operating:S.operating,mesh_context:S.mesh_context,source_sha256:S.source_sha256,failed_checks:S.failed_checks,production_approved:false},null,2);S.fields.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=f.name+' ['+f.unit+']';el('field').appendChild(o)});el('field').value=S.default_field;
for(const d of descriptors){const p=document.createElement('section');p.className='panel';p.innerHTML='<h2>'+d[0]+'</h2><canvas aria-label="'+d[0]+' interactive 3D point cloud"></canvas><div class="bar"></div><div class="ticks"><span></span><span></span></div>';el('grid').appendChild(p);panels.push([p,d]);const c=p.querySelector('canvas');let active=null;c.addEventListener('pointerdown',e=>{active=[e.pointerId,e.clientX,e.clientY];c.setPointerCapture(e.pointerId)});c.addEventListener('pointermove',e=>{if(!active||active[0]!==e.pointerId)return;yaw+=(e.clientX-active[1])*.01;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-active[2])*.01));active=[e.pointerId,e.clientX,e.clientY];draw()});for(const event of ['pointerup','pointercancel','lostpointercapture'])c.addEventListener(event,()=>active=null);c.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.55,Math.min(15,zoom*Math.exp(-e.deltaY*.001)));draw()},{passive:false})}
function project(p){let [x,y,z]=p.map((v,k)=>v-center[k]);let a=x*Math.cos(yaw)-y*Math.sin(yaw),b=x*Math.sin(yaw)+y*Math.cos(yaw);return [a,b*Math.sin(pitch)+z*Math.cos(pitch),b*Math.cos(pitch)-z*Math.sin(pitch)]}
function draw(){let f=S.fields[Number(el('field').value)];const Q=S.query.map(project),G=S.surface.map(project),E=S.edges.map(e=>e.map(project));for(const [p,d] of panels){const c=p.querySelector('canvas'),r=c.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);c.width=Math.round(r.width*dpr);c.height=Math.round(r.height*dpr);const ctx=c.getContext('2d');ctx.scale(dpr,dpr);let sx=Math.min(r.width,r.height)*.43*zoom/radius;const xy=a=>[r.width/2+a[0]*sx,r.height/2-a[1]*sx];ctx.clearRect(0,0,r.width,r.height);let palette=S.palettes[d[3]],scale=f[d[2]];p.querySelector('.bar').style.background='linear-gradient(to right,'+palette.filter((_,i)=>i%16===0||i===255).join(',')+')';let ticks=p.querySelectorAll('.ticks span');ticks[0].textContent=scale[0].toPrecision(5)+' '+f.unit;ticks[1].textContent=scale[1].toPrecision(5)+' '+f.unit;
if(el('context').checked){ctx.strokeStyle='rgba(130,155,180,.36)';ctx.lineWidth=.8;for(const e of E){let [a,b]=e.map(xy);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke()}ctx.fillStyle='rgba(140,166,188,.25)';for(const g of G){let [x,y]=xy(g);ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.fill()}}let order=Q.map((_,i)=>i).sort((a,b)=>Q[b][2]-Q[a][2]);let dot=Math.max(2,Math.min(8,50/Math.sqrt(Q.length)))*Math.sqrt(zoom);for(let i of order){let [x,y]=xy(Q[i]);let t=Math.max(0,Math.min(255,Math.round(255*(f[d[1]][i]-scale[0])/(scale[1]-scale[0]))));ctx.beginPath();ctx.arc(x,y,dot,0,Math.PI*2);ctx.fillStyle=palette[t];ctx.fill();ctx.strokeStyle='rgba(20,29,43,.65)';ctx.lineWidth=.5;ctx.stroke()}}}
el('field').addEventListener('change',draw);el('context').addEventListener('change',draw);el('reset').addEventListener('click',()=>{yaw=-.84;pitch=.44;zoom=1;draw()});window.addEventListener('resize',draw);draw();document.documentElement.dataset.rendered='true';
</script></html>'''


def _blender_export(scene, dest):
    """Genuine optional Workbench render and editable Blender scene."""
    binary=shutil.which("blender")
    if binary is None:
        raise RuntimeError("Blender executable not found; default PNG/HTML/PLY are independent")
    q=np.asarray(scene["query"],dtype=float)
    span=max(float(np.ptp(q,axis=0).max()),1e-12)
    sample=q[np.linspace(0,len(q)-1,min(len(q),256),dtype=int)]
    spacings=[]
    for v in sample:
        ds=np.linalg.norm(q-v,axis=1)
        valid=ds[ds>0]
        if len(valid):
            spacings.append(float(valid.min()))
    fraction=float(np.median(spacings))/span*.35 if spacings else .01
    def palette(name):
        return [[int(c[k:k+2],16)/255 for k in (1,3,5)] for c in scene["palettes"][name][::4]]
    scene={**scene,"palette_field":palette("turbo"),"palette_error":palette("coolwarm"),"point_radius_fraction":fraction}
    _write(dest/"blender_scene.json",scene)
    log=dest/"blender.log"
    script=Path(__file__).with_name("blender_scene.py")
    try:
        cp=subprocess.run([binary,"--background","--factory-startup","--python-exit-code","1","--python",str(script),"--",str(dest/"blender_scene.json"),str(dest)],capture_output=True,text=True,timeout=180,check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Blender exceeded 180-second render budget") from exc
    log.write_text(cp.stdout+"\n"+cp.stderr,encoding="utf-8")
    if cp.returncode or not all((dest/name).is_file() and (dest/name).stat().st_size for name in ("blender.png","scene.blend")):
        raise RuntimeError("Blender render/export failed; see visualization/blender.log")
    return ["blender_scene.json","blender.png","scene.blend","blender.log"]


def render_saved_run(out, *, label=None, blender=False):
    """Required post-fit stage; also callable on a completed archive without refit."""
    out=Path(out).resolve()
    dest=out/"visualization"
    dest.mkdir(exist_ok=True)
    status=dest/"render_status.json"
    _write(status,{"state":"running","production_approved":False})
    try:
        scene=load_scene(out,label)
        scene["palettes"]={n:_palette(n) for n in ("turbo","coolwarm")}
        payload=json.dumps(scene,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
        (dest/"interactive.html").write_text(HTML.replace("__DATA__",payload),encoding="utf-8")
        files=["interactive.html"]
        # Portable PLY includes native query locations + exact primary values,
        # preserving all other fields in the interactive artifact.
        primary=scene["fields"][scene["default_field"]]
        with (dest/"native_query_fields.ply").open("w",encoding="ascii") as ply:
            ply.write("ply\nformat ascii 1.0\ncomment Native coordinates in " + ("dimensionless abstract coordinates" if scene["case"] in ("academic_wave_calibration_box", "abstract_three_state_bilinear_exchange", "abstract_bounded_weak_parameter_integral", "academic_annular_harmonic", "abstract_linear_reaction_diffusion", "abstract_two_compartment_transfer", "academic_poisson_mixed", "abstract_bistable_diffusion", "academic_periodic_taylor_green", "academic_harmonic_rectangle", "abstract_rectangular_eigenvalues", "abstract_weak_integral_elliptic", "low_voltage_layered_dielectric", "classroom_dielectric_differential", "academic_heston_pde", "fredholm_separable_exp", "fredholm_unit_exp", "log_fredholm_product_integration", "volterra_unit_exp", "academic_disk_radial", "academic_riemann_conservation", "academic_lane_emden", "academic_nfw_radial", "abstract_two_body_hamiltonian") else "metres") + "; scalar values in " + primary["unit"].encode("ascii","replace").decode("ascii") + "\n")
            ply.write(f"element vertex {len(scene['query'])}\nproperty double x\nproperty double y\nproperty double z\nproperty double native_value\nproperty double surrogate_value\nproperty double signed_error\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for p,a,b,e in zip(scene["query"],primary["native"],primary["prediction"],primary["error"],strict=True):
                lo,hi=primary["scale"]
                c=scene["palettes"]["turbo"][max(0,min(255,round(255*(a-lo)/(hi-lo))))]
                rgb=[str(int(c[k:k+2],16)) for k in (1,3,5)]
                ply.write(" ".join(format(v,".17g") for v in [*p,a,b,e])+" "+" ".join(rgb)+"\n")
        files.append("native_query_fields.ply")
        for j,f in enumerate(scene["fields"]):
            # Safe names even for a user-defined custom registered problem.
            fname=f"field-{j:02d}.png"
            render_png(scene,dest/fname,j)
            files.append(fname)
        result={"state":"complete","case":scene["case"],"label":scene["label"],"geometry_id":scene["geometry_id"],
                "selection":"lexicographically first locked case unless explicitly supplied; never by score",
                "coordinate_dimension":scene["coordinate_dimension"],"query_count":len(scene["query"]),"surface_count":len(scene["surface"]),"mesh_edges":len(scene["edges"]),
                "mesh_context":scene["mesh_context"],"fields":[{k:f[k] for k in ("name","unit","scale","error_scale","rmse")} for f in scene["fields"]],
                "default_png":f"field-{scene['default_field']:02d}.png","veriphysics":scene["verdict"],
                "source_sha256":scene["source_sha256"],"production_approved":False,
                "files":{name:{"sha256":_hash(dest/name),"bytes":(dest/name).stat().st_size} for name in files},
                "blender":{"state":"not requested"}}
        if blender:
            _write(status,result)
            try:
                extra=_blender_export(scene,dest)
            except Exception as exc:
                result["blender"]={"state":"failed","error":f"{type(exc).__name__}: {exc}"}
                _write(status,result)
                raise
            result["files"].update({name:{"sha256":_hash(dest/name),"bytes":(dest/name).stat().st_size} for name in extra})
            result["blender"]={"state":"complete","backend":"Blender Workbench","field":scene["fields"][scene["default_field"]]["name"]}
        _write(status,result)
    except Exception as exc:
        previous=_json(status) if status.exists() else {}
        if previous.get("blender",{}).get("state")=="failed":
            previous.update(state="failed",offline_render="complete",production_approved=False)
            _write(status,previous)
        else:
            _write(status,{"state":"failed","error":f"{type(exc).__name__}: {exc}","production_approved":False})
        raise
    # Rerendering updates only visual evidence pointers, not model weights,
    # the immutable native card, or the VeriPhysics verdict.
    state_path=out/"pipeline_status.json"
    if state_path.is_file():
        state=_json(state_path)
        state["visualization"]=result["state"]
        _write(state_path,state)
    summary_path=out/"industrial_summary.json"
    if summary_path.is_file():
        summary=_json(summary_path)
        summary["visualization"]={"state":result["state"],"manifest":"visualization/render_status.json","sha256":_hash(status)}
        _write(summary_path,summary)
    return result
