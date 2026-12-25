"""Native solver-to-surrogate industrial research campaigns with PINNeAPPle LPM.

Generation, geometry-disjoint split, model training, evidence, and prediction
use pinneapple.lpm. The local runner preserves native artifacts and verifies
that the dataset/splits remain internally consistent. No industrial approval.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Explicit, discoverable registry with no wildcard imports. Keep native optional
# dependencies lazy and choose the architecture before seeing held-out scores.
CASES = {
    "civil_electric_furnace_shell": ("civil_electric_furnace_shell", "attention", "Civil electric solid chamber shell, front door and sample transient conduction."),
    "civil_room_acoustic_pressure": ("civil_room_acoustic_pressure", "attention", "Civil audible low-amplitude room scalar Helmholtz passive pressure."),
    "civil_enclosure_exchange": ("civil_enclosure_exchange", "attention", "Actual native OpenFOAM stationary slot enclosure with prescribed heat panel."),
    "classroom_dielectric_differential": ("classroom_dielectric_differential", "attention", "Normalized static classroom low-voltage differential cell-centred dielectric scalar."),
    "abstract_three_state_bilinear_exchange": ("abstract_three_state_bilinear_exchange", "attention", "Abstract dimensionless three-state bilinear mathematical exchange."),
    "abstract_bounded_weak_parameter_integral": ("abstract_bounded_weak_parameter_integral", "attention", "Pure mathematical bounded weak-parameter scalar quadrature."),
    "civil_static_annular_torsion": ("civil_static_annular_torsion", "attention", "Ordinary civil stationary annular torsion coupon."),
    "abstract_linear_reaction_diffusion": ("abstract_linear_reaction_diffusion", "attention", "Abstract linear scalar diffusion and decay rectangle."),
    "civil_grooved_annular_coupon": ("civil_grooved_annular_coupon", "attention", "Civil unpressurized grooved annular coupon."),
    "civil_biaxial_stress_invariant": ("civil_biaxial_stress_invariant", "attention", "Civil static biaxial plane stress and derived invariant coupon."),
    "civil_thermoelastic_coupon": ("civil_thermoelastic_coupon", "attention", "Civil anchored thin thermoelastic coupon."),
    "civil_plane_stress_tapered_coupon": ("civil_plane_stress_tapered_coupon", "attention", "Civil thin tapered tensile plane stress coupon."),
    "civil_plane_strain_hole": ("civil_plane_strain_hole","attention","Civil plane-strain circular-opening elastic section."),
    "civil_shelf_bracket": ("civil_shelf_bracket","attention","Civil static L-shaped support native 3D FEA."),
    "abstract_two_compartment_transfer": ("abstract_two_compartment_transfer", "attention", "Pure abstract dimensionless two-state transfer and sink."),
    "civil_pcb_transient_sheet": ("civil_pcb_transient_sheet", "attention", "Civil anisotropic PCB thermal workload/cooldown sheet."),
    "academic_periodic_taylor_green": ("academic_periodic_taylor_green", "attention", "Academic dimensionless periodic Taylor Green vortex."),
    "civil_phasefield_tensile_coupon": ("civil_phasefield_tensile_coupon", "attention", "Civil laboratory unnotched diffuse material coupon."),
    "civil_static_elasticity_coupon": ("civil_static_elasticity_coupon", "attention", "Native 3D static civil material coupon."),
    "academic_harmonic_rectangle": ("academic_harmonic_rectangle", "attention", "Academic dimensionless harmonic Dirichlet rectangle."),
    "civil_circular_pipe_openfoam": ("civil_circular_pipe_openfoam","attention","Civil straight circular water pipe actual OpenFOAM O-grid."),
    "civil_cavity_openfoam": ("civil_cavity_openfoam","attention","Native civilian 3D transient lid cavity with actual OpenFOAM."),
    "abstract_bistable_diffusion": ("abstract_bistable_diffusion","attention","Pure abstract mathematical bounded bistable reaction diffusion."),
    "civil_lining_thermal_bridges": ("civil_lining_thermal_bridges","attention","Steady civil multilayer refractory lining with staggered seam heat bridges."),
    "academic_annular_harmonic": ("academic_annular_harmonic","attention","Pure bounded planar annular mathematical scalar harmonic exercise."),
    "academic_disk_radial": ("academic_disk_radial","attention","Dimensionless mathematical steady radial thin-disc flux profile."),
    "academic_riemann_conservation": ("academic_riemann_conservation","attention","Bounded dimensionless textbook mathematical conservation-law final profile."),
    "civil_solid_heat_opening": ("civil_solid_heat_opening","attention","Civil stationary 3D volumetric heating in solid with through service opening."),
    "civil_water_pipe_elastic_ring": ("civil_water_pipe_elastic_ring","attention","Separate ordinary low-service civilian water plumbing elastic plane-strain section."),
    "civil_solid_necked_coupon": ("civil_solid_necked_coupon","attention","Separate ordinary civilian solid tensile material coupon with smooth external neck."),
    "civil_stepped_transient_solid": ("civil_stepped_transient_solid","attention","Civil true 3D stepped solid transient localized volumetric heat pulse and cooldown."),
    "academic_wave_calibration_box": ("academic_wave_calibration_box","attention","Pure low-amplitude dimensionless 3D scalar wave mathematical calibration box."),
    "civil_warm_water_storage": ("civil_warm_water_storage","attention","Ordinary terrestrial nonpressurized warm-water passive sensible heat storage."),
    "civil_profiled_lining_thermal": ("civil_profiled_lining_thermal","attention","Native fixed 3D profiled two-layer civilian refractory conduction."),
    "civil_profiled_plasticity": ("civil_profiled_plasticity","attention","Refined native civil profiled specimen compression and complete release."),
    "civil_drill_joint_static": ("civil_drill_joint_static","attention","Independent unthreaded civilian drilling component static axisymmetric elasticity."),
    "cornerpoint_waterflood_balance": ("cornerpoint_waterflood_balance","attention","Native OPM higher-resolution rigid oil/water carrier corner-point reference."),
    "countercurrent_axisymmetric_cht": ("countercurrent_axisymmetric_cht","attention","Independent annular water countercurrent thermal CHT native reference; not 3D OpenFOAM."),
    "academic_poisson_mixed": ("academic_poisson_mixed","attention","Pure mathematical mixed-boundary Poisson FVM manufactured reference."),
    "academic_nfw_radial": ("academic_nfw_radial","attention","Academic normalized spherical NFW radial Poisson reference."),
    "academic_lane_emden": ("academic_lane_emden","attention","Academic dimensionless regular-centre Lane–Emden polytropic reference."),
    "volterra_unit_exp": ("volterra_unit_exp", "attention", "Academic causal Volterra exponential Nyström integral."),
    "fredholm_unit_exp": ("fredholm_unit_exp", "attention", "Academic constant-kernel Fredholm exponential Nyström integral."),
    "abstract_two_body_hamiltonian": ("abstract_two_body_hamiltonian", "attention", "Isolated pure dimensionless two-mass Hamiltonian reference."),
    "log_fredholm_product_integration": ("log_fredholm_product_integration", "attention", "Academic weakly singular logarithmic Fredholm product integration."),
    "fredholm_separable_exp": ("fredholm_separable_exp", "attention", "Academic rank-one Fredholm exponential Nyström integral."),
    "academic_heston_pde": ("academic_heston_pde", "attention", "Synthetic academic correlated Heston log-coordinate PDE."),
    "civil_furnace_thermal_load": ("civil_furnace_thermal_load", "attention", "Stationary civil prescribed heat thermal load FV."),
    "classroom_static_wire": ("classroom_static_wire", "attention", "Classroom low-current DC static circular scalar reference."),
    "low_voltage_layered_dielectric": ("low_voltage_layered_dielectric", "attention", "Static classroom fitted dielectric weak scalar reference."),
    "abstract_weak_integral_elliptic": ("abstract_weak_integral_elliptic", "attention", "Pure dimensionless mixed-boundary scalar elliptic weak integral."),
    "abstract_rectangular_eigenvalues": ("abstract_rectangular_eigenvalues", "attention", "Pure dimensionless rectangular Dirichlet Laplacian generalized eigenproblem."),
    "civil_round_ac_conductor": ("civil_round_ac_conductor", "attention", "Low-frequency civil round AC conductor RMS current and internal Joule losses."),
    "visible_glass_microrod": ("visible_glass_microrod", "attention", "Visible transparent glass microrod educational near-field scalar optical FEM."),
    "synthetic_passive_tracer_sheet": ("synthetic_passive_tracer_sheet", "attention", "Dimensionless synthetic sheet passive tracer and linear removal inventory."),
    "server_multi_thermal": ("server_multi_thermal", "attention", "Finite server multi-component board/chassis and prescribed air thermal FV with workload changes."),
    "civil_rack_room_openfoam": ("civil_rack_room_openfoam", "attention", "Actual OpenFOAM 3D solid-rack controlled laminar thermal analogue."),
    "civil_rack_ventilation": ("civil_rack_ventilation", "attention", "Reduced civil rack-row nonlinear porous resistance ventilation, transient sensible heat; not full CFD."),
    "heterogeneous_darcy3d": ("heterogeneous_darcy3d", "attention", "Civil 3D aligned-anisotropic heterogeneous pressure and conservative face flows."),
    "gray_angular_phonon_slab": ("gray_angular_phonon", "attention", "Actual gray angle-resolved phonon RTA transport, black wall reservoirs."),
    "abstract_three_body_equilibrium": ("abstract_three_body_equilibrium", "attention", "Short abstract dimensionless local equilibrium invariant exercise."),
    "cpu_package_cooldown": ("cpu_package_cooldown", "attention", "Actual finite silicon/TIM/spreader/base/fins with transient heating and cooldown, prescribed films."),
    "transient_beta_plane_gyre": ("transient_beta_plane_gyre", "attention", "Idealized transient linear barotropic beta-plane gyre and manufactured reference."),
    "local_atmospheric_shallow_water": ("atmospheric_channel", "attention", "Local Cartesian rotating hydrostatic wet-layer channel, conservative FV."),
    "transient_rectangular_duct": ("transient_rectangular_duct", "attention", "Actual 3D pressure-driven transient rectangular Stokes duct startup/step/shutdown."),
    "civil_car_scale_tunnel": ("civil_car_scale_tunnel", "attention", "Actual stationary civil passenger-car scale model voxelized 3D creeping-flow tunnel."),
    "burgers_fixed_wall_conservative": ("burgers_fixed_wall", "attention", "Dimensionless fixed-wall viscous Burgers conservative flux and Cole-Hopf mathematical reference."),
    "civil_agricultural_soil_bin": ("civil_agricultural_soil_bin", "attention", "Civil low-speed smooth agricultural soil-bin contact quadrature and work."),
    "civil_stationary_flow_distributor": ("civil_stationary_flow_distributor", "attention", "True 3D stationary civil laboratory viscous duct with fixed split outlet."),
    "civil_porous_screen_bank": ("civil_porous_screen_bank", "attention", "Stationary passive civil porous ventilation laboratory pressure/flow."),
    "civil_control_arm_cyclic_lab": ("civil_control_arm_lab", "attention", "Civil A-arm solid material laboratory elastic cyclic reference."),
    "civil_solid_rotor_pad_thermal": ("civil_rotor_pad_thermal", "attention", "Civil slow solid rotor, integral hub and finite stationary pads native thermal duty."),
    "european_log_price_call_put": ("european_log_pde", "attention", "Mathematical European call-put constant-coefficient log-price PDE."),
    "civil_axisymmetric_compression_coupon": ("civil_solid_compression", "attention", "Actual solid civilian axisymmetric material compression reference."),
    "civil_stationary_air_utility": ("civil_air_utility", "attention", "Civil stationary utility compressed-air receiver with time-encoded thermal fields."),
    "civil_stationary_building_box": ("civil_building_box", "attention", "Civil stationary hollow building structural coupon, native 3D solid FE."),
    "civil_stationary_duct_coupon": ("stationary_duct_coupon", "attention", "Actual stationary civil laboratory rectangular coupon and 3D staggered Stokes flow."),
    "civil_solid_bolted_joint": ("solid_bolted_joint", "attention", "Actual solid pretension section, circular holed plates and face-to-face Coulomb contact."),
    "civil_curved_particle_bend": ("curved_particle_bend", "attention", "Developed curved low-Re Stokes finite elements and dilute particle first-contact flux/power on a true toroidal wall."),
    "civil_ipm_period_loss": ("civil_ipm_period_loss", "attention", "Native full electrical-period civil road EV V-IPM nonlinear moving-band FEM with active copper and fundamental iron loss."),
    "civil_finite_eddy_coupon": ("finite_eddy_coupon", "attention", "Axisymmetric finite civil round coupon with annular current source and paired intact/air reference; actual complex harmonic field."),
    "civil_resolved_pcb_junction": ("resolved_pcb_package", "attention", "Explicit package dice, attach, solder and four-layer PCB conduction, interface resistance and prescribed ambient films."),
    "civil_stationary_s809_low_re": ("stationary_wind_section_lab", "attention", "Fixed stationary civil wind-energy S809 low-Re numerical laboratory flow."),
    "civil_spm_servo_magnetic": ("servo_magnetic_refined", "attention", "Native refined nonlinear magnetostatic civil industrial servo cross-section."),
    "steel_footbridge_frame": ("footbridge_frame", "attention", "Native 3D elastic twin-girder civil footbridge frame and modes."),
    "plate_fin_heatsink_conjugate": ("plate_fin_conjugate", "attention", "Native 3D conjugate plate-fin thermal field and rectangular duct flow."),
    "civil_water_distribution_eps": ("water_district_eps", "attention", "Native civil pressure-driven looped water district with dual supply and tank storage."),
    "steam_pipe_insulation_multilayer": ("steam_insulation_rz", "attention", "Native transient multilayer radial-axial solid FV finite steam insulation."),
    "civil_pump_meridional_npsh": ("pump_meridional", "attention", "Actual mixed RT0 axisymmetric meridional conservative passage flow and prescribed swirl pressure-inception screen."),
    "civil_water_main_transient": ("civil_water_hammer", "attention", "Native conservative elevated single-liquid elastic civil water-main valve transient with pressure histories."),
    "civil_formed_head_vessel": ("formed_head_vessel", "attention", "Actual full axisymmetric solid vessel Q4 shell and formed heads under prescribed static pressure."),
    "shell_tube_cooler_baffled": ("shell_tube_baffled", "attention", "Native two-pass triangular-tube row and alternating baffled shell finite-volume thermal network; correlation hydraulic loss."),
    "layered_biot_2d": ("biot2d", "attention", "Actual triangular 2D plane-strain coupled Biot with localized drainage, heterogeneous layers and lateral flux."),
    "layered_compositional_2d": ("compositional2d", "attention", "Native 2D heterogeneous pressure-volume coupled binary component and sensible thermal finite volumes."),
    "civil_virtual_pulse_echo_3d": ("acoustic3d", "attention", "Actual 3D scalar heterogeneous pressure wave, finite virtual aperture, sponge and sound mismatch controls."),
    "metal_hatch_additive": ("hatch_additive", "attention", "Native graded 3-D hatch segment layer activation, dynamic exposed faces and enthalpy."),
    "sheet_three_tool_bending_frictionless": ("three_tool_bend", "attention", "Separate frictionless limit, never replacing rejected frictional reference."),
    "sheet_three_tool_bending": ("three_tool_bend", "attention", "Native three-tool finite-width contact bending with friction and independent tool withdrawal."),
    "binary_phase_heat_treatment_refined": ("phase_plate", "attention", "Full 2D latent-coupled binary heat-treatment plate with four film faces."),
    "metal_rolling_bite_refined": ("rolling_refined", "attention", "Full-cross-section paired rounded work-roll local indentation; two-face cooling, optional friction."),
    "axisymmetric_pipe_integrity": ("axisymmetric_integrity", "attention", "Actual moving-wall annular thermal FV and axisymmetric Q4 thermoelastic FEM with pressure and heat loads."),
    "integrated_pipe_integrity": ("pipe_integrity", "attention", "Axial hydraulic/thermal fluid and radial evolving wall, pressure-only Lamé and cycle damage."),
    "layered_biot_consolidation": ("biot_consolidation", "attention", "Native coupled 1D layered oedometric Biot depletion/repressurization."),
    "thermal_gas_liquid_flowline": ("thermal_flowline", "attention", "Actual variable-area thermal equilibrium gas-liquid total-energy FV and dynamic wall."),
    "transient_gas_liquid_flowline": ("transient_flow_assurance", "attention", "Actual 1-D two compressible gas/liquid masses and mixture momentum, transient reservoir ghost events."),
    "binary_compositional_displacement": ("compositional_displacement", "attention", "Native 1D binary flash compositional/thermal displacement, transverse averages."),
    "reservoir_layered_history_match": ("layered_history_match", "attention", "Actual heterogeneous 3-D layered anisotropic Darcy and distributed support wells; separate inverse workflow."),
    "reservoir_history_match_fv": ("history_match", "attention", "Native heterogeneous horizontal two-phase FV for forward surrogate and separate history-match workflow."),
    "civil_virtual_pulse_echo": ("pulse_echo", "attention", "Actual 2D heterogeneous scalar wave pulse-echo sensor features; rigid walls."),
    "machining_tool_holder_3d": ("tool_holder_3d", "attention", "Actual 3-D insert and solid holder, localized patch wear and contact thermal resistance."),
    "machining_tool_wear": ("machining_wear", "attention", "Cyclic FV insert and lumped holder, illustrative contact wear and separate causal observations."),
    "metal_layerwise_additive": ("layerwise_additive", "attention", "Native 3D layer-activated coupon enthalpy FV; moving Gaussian source."),
    "multipass_welding_deposited": ("deposited_welding", "attention", "Actual progressively activated filler ribbons, latent enthalpy and weighted sectional fibres."),
    "multipass_welding_section": ("multipass_welding", "attention", "Native 3-D moving thermal source and reduced axial section plasticity."),
    "sheet_punch_springback": ("sheet_springback", "attention", "Native civilian clamped sheet curved punch forming and free springback."),
    "refractory_recession_rz": ("refractory_rz", "attention", "Actual moving annular r-z slices; localized slag-line exposure and nonmatching axial flux."),
    "refractory_recession_life": ("refractory_life", "attention", "Actual receding radial FV; fixed initial query coordinate and global uniform recession."),
    "binary_phase_heat_treatment": ("phase_heat_treatment", "attention", "Binary Gibbs convex hull and solid-state kinetic half-slab thermal reference."),
    "steel_casting_graded": ("graded_casting", "attention", "Actual graded 3-D billet enthalpy FV; spatially varying films and raw face heat replay."),
    "steel_continuous_casting": ("continuous_casting", "attention", "Actual 3-D billet enthalpy FV, phase-change and zoned cooling."),
    "metal_rolling_bite": ("rolling_bite", "attention", "Civil localized curved roll indentation; sequential native thermal/mechanical FEA, not continuous rolling."),
    "exchanger_cht": ("thermal", "attention", "Multi-region temperature on irregular finite-volume queries."),
    "iron_reduction_axisymmetric": ("axisymmetric_shaft", "attention", "Actual axisymmetric annular r-z FV cell averages; signed wall heat ledger."),
    "iron_reduction_shaft": ("reduction_shaft", "attention", "Actual 1-D axial FV cell averages; cylinder envelope for geometry context."),
    "furnace_wall": ("thermal", "attention", "Temperature at native thermal FEM nodes for variable dimensions."),
    "drill_pipe": ("structural", "attention", "Displacement/stress on annular, geometry-conditioned FEM queries."),
    "automotive_impact": ("structural", "attention", "Explicit civil elastic impact field at a declared snapshot."),
    "oil_reservoir": ("reservoir", "attention", "Pressure/saturation on irregular physical cell locations."),
    "civil_hull_panel": ("ship", "attention", "Static civilian hull plating displacement/stress on native nodes."),
    "elastoplastic_coupon": ("elastoplastic", "attention", "Final unloaded native displacement and equivalent plastic strain."),
    "exchanger_double_pipe_refined": ("advanced_cht", "attention", "Actual refined countercurrent double-pipe native CHT region meshes."),
    "automotive_crash_box": ("advanced_mechanics", "attention", "Tapered hollow guided elastic civil automotive component native impact/contact."),
    "elastoplastic_profiled_coupon": ("advanced_mechanics", "attention", "Reduced gauge and shoulders, quasi-static compression/free unload."),
    "oil_reservoir_corner_point": ("advanced_reservoir", "attention", "Native dipping five-layer corner-point waterflood, four wells."),
    "furnace_lining": ("advanced_furnace", "attention", "Profiled full annular refractory solid; native tagged DOLFINx mesh."),
    "drill_tool_joint": ("advanced_structural", "attention", "Tapered upset tool-joint pipe segment, native axial loading."),
    "civil_stiffened_hull_panel": ("advanced_structural", "attention", "Curved integrated stiffener plating; native hydrostatic loading."),
    "civil_aerospace_ground_storage": ("civil_ground_thermal", "attention", "Stationary civilian aerospace ground storage thermal jacket; no flight physics."),
    "civil_full_ship_axial_refined": ("full_ship_refinement", "attention", "Civil supported cargo hull axial refinement."),
    "civil_full_ship": ("full_ship", "attention", "Full civilian ship hull and structural geometry; native static structural research."),
    "automotive_full_car_impact": ("full_car", "attention", "Complete passenger-car body/chassis geometry; controlled native frontal impact research."),
}


@dataclass(frozen=True)
class PipelineConfig:
    geometries: int = 6
    conditions: int = 2
    epochs: int = 20
    seed: int = 0
    width: int = 32
    architecture: str = "attention"
    device: str = "cpu"
    lr: float = .002
    holdout_fraction: float = .5
    locked_fraction: float = .5
    batch_designs: int = 4
    ensemble_heads: int = 4
    code: int = 16
    attention_layers: int = 1

    def __post_init__(self):
        for name in ("geometries", "conditions", "epochs", "width", "batch_designs", "ensemble_heads", "code", "attention_layers"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name}: positive integer required")
        # Native LPM uses round() for both partitions; calculate before any
        # solver runs so the requested split cannot collapse to an empty set.
        if self.geometries < 6:
            raise ValueError("At least six geometries required for separate train/validation/locked groups")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32-1:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")
        if not 0 < self.holdout_fraction < 1 or not 0 < self.locked_fraction < 1:
            raise ValueError("split fractions must be in (0,1)")
        held = min(max(1, round(self.geometries*self.holdout_fraction)), self.geometries-1)
        locked = round(held*self.locked_fraction)
        if not 0 < locked < held:
            raise ValueError("Requested fractions would yield an empty validation or locked geometry set")
        if self.width < 16 or self.width % 4:
            raise ValueError("width must be at least 16 and divisible by 4 (attention heads)")
        if self.code < 8 or self.code % 4:
            raise ValueError("latent code must be at least 8 and divisible by 4")
        if self.ensemble_heads < 2:
            raise ValueError("At least two ensemble heads required; their spread is not calibrated uncertainty")
        if self.architecture not in {"attention", "mlp", "geotokens"}:
            raise ValueError("Choose an independent-query backbone: attention, mlp, or geotokens")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("explicit device required")


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        while block := src.read(1024*1024):
            h.update(block)
    return h.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _contained(root, path):
    root, path = Path(root).resolve(), Path(path)
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe artifact path: {path.name}")
    return path.resolve()


def archive_native(root, label, spec):
    """Hash actual native files, refusing empty or unprovenanced case folders."""
    if not isinstance(label, str) or Path(label).name != label or not label.startswith("custom-"):
        raise ValueError("Unexpected custom case label")
    folder = _contained(root, Path(root)/label)
    if not folder.is_dir():
        raise ValueError(f"Simulator did not preserve native case folder {label}")
    metadata_path = _contained(folder, folder/"provenance.json")
    if not metadata_path.is_file() or not metadata_path.stat().st_size:
        raise ValueError(f"Native case {label} lacks provenance.json")
    metadata = _read_json(metadata_path)
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError(f"Native case {label} has empty provenance")
    checksums = {}
    for path in sorted(folder.rglob("*")):
        _contained(folder, path)
        if path.is_file():
            checksums[str(path.relative_to(folder))] = {"sha256": _hash(path), "bytes": path.stat().st_size}
    if not any(n != "provenance.json" and f["bytes"] > 0 for n, f in checksums.items()):
        raise ValueError(f"Native case {label} has no native numerical artifacts")
    return {"label": label, "geometry_id": spec.geometry_id, "geometry": spec.geometry,
            "operating": spec.operating, "native_dir": str(Path("native")/label),
            "files": checksums}


def audit_dataset(root, manifest, native_records, config):
    """Verify one-to-one native-to-LPM case lineage and all declared dataset blobs."""
    designs = manifest["designs"]
    count = config.geometries*config.conditions
    if manifest["n_designs"] != count or len(designs) != count or manifest["n_failed"] != 0:
        raise ValueError("Incomplete native dataset; no fit allowed")
    labels = [r["label"] for r in designs]
    if len(set(labels)) != len(labels) or set(labels) != set(native_records):
        raise ValueError("Native artifact labels do not bijectively match the dataset")
    groups = {}
    for record in designs:
        label = record["label"]
        original = native_records[label]
        if any(record[k] != original[k] for k in ("geometry_id", "geometry", "operating")):
            raise ValueError(f"Native artifact parameters do not match dataset for {label}")
        path = _contained(root, Path(root)/record["file"])
        if not path.is_file() or _hash(path) != record["sha256"]:
            raise ValueError(f"Dataset artifact hash does not verify for {label}")
        native_dir = _contained(Path(root).parent, Path(root).parent/original["native_dir"])
        for name, evidence in original["files"].items():
            native_file = _contained(native_dir, native_dir/name)
            if (not native_file.is_file() or native_file.stat().st_size != evidence["bytes"]
                    or _hash(native_file) != evidence["sha256"]):
                raise ValueError(f"Native artifact hash mismatch for {label}/{name}")
        groups.setdefault(record["geometry_id"], []).append(label)
    if len(groups) != config.geometries or any(len(ids) != config.conditions for ids in groups.values()):
        raise ValueError("Geometry groups do not match requested complete condition sets")
    return {"designs": count, "geometry_groups": len(groups), "conditions_per_group": config.conditions,
            "dataset_manifest_sha256": _hash(Path(root)/"manifest.json")}


def audit_split(manifest, view):
    """Audit the actual geometry-disjoint train, validation and locked split."""
    records = {r["label"]: r["geometry_id"] for r in manifest["designs"]}
    partitions = {key: [] for key in ("train", "validation", "locked")}
    groups = {key: set() for key in partitions}
    seen = set()
    for row in view["designs"]:
        label, gid, split = row["label"], row["geometry_id"], row.get("split")
        if label in seen or label not in records or records[label] != gid or split not in partitions:
            raise ValueError("Malformed or duplicate split membership")
        seen.add(label)
        partitions[split].append(label)
        groups[split].add(gid)
    if seen != set(records) or any(not v for v in groups.values()):
        raise ValueError("Train, validation and locked splits must all contain geometry groups")
    if any(groups[a] & groups[b] for a, b in (("train", "validation"), ("train", "locked"),
                                               ("validation", "locked"))):
        raise ValueError("Geometry leakage across train/validation/locked splits")
    return {"labels": partitions, "geometry_ids": {k: sorted(v) for k, v in groups.items()},
            "design_count": {k: len(v) for k, v in partitions.items()},
            "geometry_count": {k: len(v) for k, v in groups.items()},
            "locked_used_for_selection": False}


def _predict_locked(pp, out, manifest, labels, config):
    """Persist restored LPM inference on predeclared locked cases; no selection."""
    destination = out/"locked_predictions"
    destination.mkdir()
    selected = set(labels)
    length = manifest["family"]["characteristic_length_m"]
    scales = np.asarray(manifest["family"]["field_scale"], dtype=float)
    reports = []
    for record in manifest["designs"]:
        if record["label"] not in selected:
            continue
        path = _contained(out/"dataset", out/"dataset"/record["file"])
        with np.load(path, allow_pickle=False) as data:
            points = data["points"]*length
            normals = data["normals"]
            query = data["query"]*length
            target = data["target"]*scales
        c = pp.lpm.case(points=points, normals=normals, query=query,
                        geometry=record["geometry"], operating=record["operating"], geometry_id=record["geometry_id"])
        prediction = pp.lpm.predict(out, device=config.device, case=c)
        mean, std = np.asarray(prediction["mean"]), np.asarray(prediction["std"])
        if (mean.shape != target.shape or std.shape != target.shape or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or np.any(std < 0)):
            raise ValueError("Restored model did not return finite physical-unit fields/spread")
        label = record["label"]
        np.savez_compressed(destination/(label+".npz"), query_m=query, target=target,
                            prediction=mean, ensemble_std=std)
        reports.append({"label": label, "geometry_id": record["geometry_id"],
                        "ood": bool(prediction["ood"]),
                        "npz": str(Path("locked_predictions")/(label+".npz")),
                        "mean_ensemble_std_in_field_units": std.mean(axis=0).tolist()})
    if len(reports) != len(selected):
        raise ValueError("Missing locked prediction artifacts")
    return reports


def thermal_envelope(case_name, operating, predicted, reference):
    """Fixed solver-admission engineering temperature envelope (Kelvin)."""
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    if case_name in {"exchanger_cht", "exchanger_double_pipe_refined"}:
        cold, hot, slack = operating["cold_inlet_k"], operating["hot_inlet_k"], 1.0
        note = ("Engineering inlet/initial temperature envelope for this low-speed, "
                "no-source demonstration; not a CHT maximum-principle theorem.")
    elif case_name in {"furnace_wall", "furnace_lining"}:
        cold, hot, slack = operating["cold_bulk_k"], operating["hot_bulk_k"], 2.0
        note = ("Source-free homogeneous wall, initial cold bulk temperature and Robin "
                "hot/cold boundaries; numerical slack matches reference admission.")
    elif case_name == "civil_aerospace_ground_storage":
        cold, hot, slack = operating["inside_k"], operating["outside_k"], .1
        note = "Steady homogeneous stationary ground jacket with imposed temperature boundaries."
    else:
        raise ValueError("No declared thermal envelope for this case")
    got, ref = np.asarray(predicted), np.asarray(reference)
    pdev = max(0., cold-float(got.min()), float(got.max())-hot)
    rdev = max(0., cold-float(ref.min()), float(ref.max())-hot)
    envelope = SurrogateGateResult("temperature_k.engineering_envelope", pdev <= slack and rdev <= slack,
         max(pdev, rdev), slack, note)
    return {**envelope.to_dict(), "unit": "K", "cold_k": cold, "hot_k": hot,
            "prediction_min_k": float(got.min()), "prediction_max_k": float(got.max()),
            "reference_min_k": float(ref.min()), "reference_max_k": float(ref.max()),
            "prediction_violation_k": pdev, "reference_violation_k": rdev,
            "prediction_violating_points": int(np.count_nonzero((got < cold-slack) | (got > hot+slack))),
            "reference_violating_points": int(np.count_nonzero((ref < cold-slack) | (ref > hot+slack))),
            "n_points": int(got.size)}


def verification_decision(statuses):
    """Research-only fail-closed aggregate: no production APPROVE outcome."""
    return "REJECT" if "failed" in statuses else "REVIEW"


def verify_saved_run(out, *, prediction_reports=None):
    """Run VeriPhysics per-field checks on saved locked predictions, not a refit.

    This is narrower than PDE verification. Field-domain checks use explicit
    universal bounds only; conservation, boundary and residual remain the
    native card verdicts and are not invented here.
    """
    import pinneapple as pp
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult, relative_l2

    out = Path(out).resolve()
    card = pp.lpm.card(out)
    manifest = _read_json(out/"dataset"/"manifest.json")
    split = audit_split(manifest, _read_json(out/"model"/"view.json"))
    tolerance = float(card["locked_test"]["tolerance"])
    if prediction_reports is None:
        summary = out/"industrial_summary.json"
        prediction_reports = (_read_json(summary).get("locked_predictions", []) if summary.is_file() else [])
    prediction_by_label = {r["label"]: r for r in prediction_reports}
    if len(prediction_by_label) != len(prediction_reports):
        raise ValueError("Duplicate saved locked prediction metadata")
    names = card["family"]["field_names"]
    units = card["family"]["field_units"]
    # Only universal physical domains for these declared fields. These are not
    # engineering operating limits and never represent a complete PDE check.
    lower_bounds = {"temperature_k": (0., True), "pressure_pa": (0., True),
                    "water_saturation": (0., False), "kinetic_energy_density": (0., False),
                    "equivalent_plastic_strain": (0., False), "von_mises": (0., False)}
    upper_bounds = {"water_saturation": 1., "liquid_fraction": 1.}
    lower_bounds["liquid_fraction"] = (0., False)
    lower_bounds.update({"peak_temperature_k": (0., True), "above_threshold_s": (0., False), "accumulated_plastic_strain": (0., False)})
    reduction_species = ("h2_mole_fraction", "h2o_mole_fraction", "co_mole_fraction",
                         "co2_mole_fraction", "n2_mole_fraction")
    phase_fraction_names=("alpha_fraction","beta_fraction","alpha_b_mole_fraction","beta_b_mole_fraction")
    for field in (*reduction_species, "oxygen_removal_fraction", *phase_fraction_names):
        lower_bounds[field] = (0., False)
        upper_bounds[field] = 1.
    for field in ("gas_temperature_k", "solid_temperature_k"):
        lower_bounds[field] = (0., True)
    cases = []
    scales = np.asarray(card["family"]["field_scale"], dtype=float)
    train_sum = np.zeros(len(names), dtype=float)
    n_train_points = 0
    by_label = {r["label"]: r for r in manifest["designs"]}
    for label in split["labels"]["train"]:
        record = by_label[label]
        path = _contained(out/"dataset", out/"dataset"/record["file"])
        if _hash(path) != record["sha256"]:
            raise ValueError(f"Training dataset hash mismatch for {label}")
        with np.load(path, allow_pickle=False) as data:
            training = data["target"]
        train_sum += training.sum(axis=0, dtype=float)*scales
        n_train_points += len(training)
    if n_train_points == 0:
        raise ValueError("Empty training data for train-only mean baseline")
    mean_training = train_sum/n_train_points
    squared_error = np.zeros(len(names), dtype=float)
    squared_reference = np.zeros(len(names), dtype=float)
    squared_baseline = np.zeros(len(names), dtype=float)
    n_locked_points = 0
    case_name = card["family"]["name"]
    regional_sums = {}
    native_manifest_path = out/"native_manifest.json"
    native_cases = _read_json(native_manifest_path)["cases"] if native_manifest_path.is_file() else {}
    for label in split["labels"]["locked"]:
        path = _contained(out, out/"locked_predictions"/(label+".npz"))
        with np.load(path, allow_pickle=False) as data:
            predicted, target = data["prediction"], data["target"]
        if (predicted.shape != target.shape or target.ndim != 2 or target.shape[1] != len(names)
                or not np.isfinite(predicted).all() or not np.isfinite(target).all()):
            raise ValueError(f"Invalid saved prediction or target for {label}")
        record = by_label[label]
        target_path = _contained(out/"dataset", out/"dataset"/record["file"])
        if _hash(target_path) != record["sha256"]:
            raise ValueError(f"Locked dataset hash mismatch for {label}")
        with np.load(target_path, allow_pickle=False) as native_data:
            if not np.array_equal(target, native_data["target"]*scales):
                raise ValueError(f"Saved locked target changed since generation for {label}")
        squared_error += np.square(predicted-target).sum(axis=0, dtype=float)
        squared_reference += np.square(target).sum(axis=0, dtype=float)
        squared_baseline += np.square(target-mean_training).sum(axis=0, dtype=float)
        n_locked_points += len(target)
        reported_ood = prediction_by_label.get(label, {}).get("ood")
        if type(reported_ood) is bool:
            ood = SurrogateGateResult("geometry.model_ood", not reported_ood, int(reported_ood), 0,
                "Native model OOD signature, calibrated on validation only; not an independent applicability proof")
        else:
            ood = SurrogateGateResult("geometry.model_ood", None, None, None,
                "No saved native inference OOD flag; do not infer domain status")
        results = [ood.to_dict()]
        for j, (name, unit) in enumerate(zip(names, units, strict=True)):
            got, ref = predicted[:, j], target[:, j]
            if np.linalg.norm(ref) > 0:
                err = relative_l2(got, ref)
                relative = SurrogateGateResult(f"{name}.accuracy", bool(err <= tolerance), err, tolerance,
                    f"Locked geometry, individual field ({unit}); not combined dimensional L2")
            else:
                relative = SurrogateGateResult(f"{name}.accuracy", None, None, tolerance,
                    "Reference identically zero; relative L2 undefined, absolute error recorded separately")
            results.append({**relative.to_dict(), "unit": unit,
                            "max_absolute_error": float(np.max(np.abs(got-ref)))})
            if name in lower_bounds:
                lower, strict = lower_bounds[name]
                upper = upper_bounds.get(name)
                pred_ok = bool(np.all(got > lower) if strict else np.all(got >= lower))
                ref_ok = bool(np.all(ref > lower) if strict else np.all(ref >= lower))
                if upper is not None:
                    pred_ok = pred_ok and bool(np.all(got <= upper))
                    ref_ok = ref_ok and bool(np.all(ref <= upper))
                bounds = SurrogateGateResult(f"{name}.physical_domain", pred_ok and ref_ok,
                    None, None, f"Universal field bound; prediction and reference must obey "
                    f"{'>' if strict else '>='}{lower}" + (f", <= {upper}" if upper is not None else ""))
                results.append({**bounds.to_dict(), "unit": unit,
                                "prediction_min": float(got.min()), "prediction_max": float(got.max()),
                                "reference_min": float(ref.min()), "reference_max": float(ref.max())})
        if case_name in {"exchanger_cht", "exchanger_double_pipe_refined", "furnace_wall", "furnace_lining",
                         "civil_aerospace_ground_storage"} and "temperature_k" in names:
            # Fixed beforehand by the native callback admission, not
            # post-hoc bounds tuned to a locked test.
            j = names.index("temperature_k")
            got, ref = predicted[:, j], target[:, j]
            results.append(thermal_envelope(case_name, record["operating"], got, ref))
            if case_name == "civil_aerospace_ground_storage":
                prefix = (__package__+".") if __package__ else ""
                analytic = importlib.import_module(prefix+"civil_ground_thermal").analytic
                with np.load(path, allow_pickle=False) as pred_data:
                    physical_query = pred_data["query_m"]
                exact = analytic(record["geometry"], record["operating"], physical_query)
                delta = record["operating"]["outside_k"]-record["operating"]["inside_k"]
                err = float(np.max(np.abs(got-exact))/delta)
                ref_err = float(np.max(np.abs(ref-exact))/delta)
                results.append(SurrogateGateResult("temperature_k.annular_analytic_agreement",
                    err <= .05 and ref_err <= .02, err, .05,
                    "Maximum absolute discrepancy divided by imposed temperature difference; native reference must meet .02."
                ).to_dict())
            if case_name in {"exchanger_cht", "exchanger_double_pipe_refined"}:
                native_field_path = out/"native"/label/"native_fields.npz"
                expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
                if not native_field_path.is_file() or not expected:
                    results.append(SurrogateGateResult("temperature_k.region_accuracy", None,
                        detail="No hashed native CHT query-region metadata available").to_dict())
                else:
                    if _hash(_contained(out, native_field_path)) != expected:
                        raise ValueError(f"Native CHT region artifact hash mismatch: {label}")
                    with np.load(native_field_path, allow_pickle=False) as region_data:
                        region = region_data["lpm_query_region"]
                        native_query = region_data["lpm_query_m"]
                        native_temperature = region_data["lpm_temperature_k"][:, 0]
                    with np.load(path, allow_pickle=False) as saved:
                        query = saved["query_m"]
                    if (region.shape != (len(got),) or set(region.tolist()) != {"hot", "wall", "cold"}
                            or not np.allclose(native_query, query, rtol=1e-6, atol=1e-8)
                            or not np.allclose(native_temperature, ref, rtol=1e-6, atol=1e-5)):
                        raise ValueError(f"Native CHT region labels are not aligned to saved queries: {label}")
                    for name in ("hot", "wall", "cold"):
                        mask = region == name
                        pr, rr = got[mask], ref[mask]
                        rel = relative_l2(pr, rr)
                        r = SurrogateGateResult(f"temperature_k.{name}.accuracy", rel <= tolerance, rel, tolerance,
                            "Region-wise locked temperature agreement on aligned native CHT queries")
                        results.append({**r.to_dict(), "unit": "K", "n_points": int(mask.sum())})
                        agg = regional_sums.setdefault(name, [0., 0., 0., 0])
                        agg[0] += float(np.square(pr-rr).sum())
                        agg[1] += float(np.square(rr).sum())
                        agg[2] += float(np.square(rr-mean_training[j]).sum())
                        agg[3] += int(mask.sum())
        if case_name == "civil_formed_head_vessel":
            prefix = (__package__+".") if __package__ else ""
            vessel=importlib.import_module(prefix+"formed_head_vessel")
            rr,zz,hh,rz,v=[names.index(name) for name in ("radial_stress_pa","axial_stress_pa","hoop_stress_pa","meridional_shear_pa","von_mises_pa")]
            combo=np.vstack((predicted,target))
            vm=np.sqrt(.5*((combo[:,rr]-combo[:,zz])**2+(combo[:,zz]-combo[:,hh])**2+(combo[:,hh]-combo[:,rr])**2)+3*combo[:,rz]**2)
            dev=float(np.max(np.abs(vm-combo[:,v]))/max(1.,np.max(vm)))
            results.append(SurrogateGateResult("formed_head_vessel.vm_consistency",dev<=.02,dev,.02,"Raw equivalent stress consistency, not qualification.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.formed_head_equilibrium",None,detail="Missing hash-verified native formed-head fields").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native formed-head evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=vessel.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.formed_head_equilibrium",residual<=1e-7,residual,1e-7,"Native independent pressure traction/virtual work/constitutive replay, not surrogate PDE or rating validation.").to_dict())
        if case_name == "axisymmetric_pipe_integrity":
            prefix = (__package__+".") if __package__ else ""
            integrity = importlib.import_module(prefix+"axisymmetric_integrity")
            cfg=integrity.config_for(record["geometry"],record["operating"])
            j,rr,zz,hh,v,t,d=[names.index(name) for name in ("wall_temperature_k","radial_stress_pa","axial_stress_pa","hoop_stress_pa","von_mises_pa","remaining_thickness_m","damage_index")]
            combo=np.vstack((predicted,target))
            tdev=float(max(0.,250-combo[:,j].min(),combo[:,j].max()-700))
            thickness=float(max(0.,.8*cfg.wall_thickness_m*(1-cfg.taper_fraction)-combo[:,t].min(),combo[:,t].max()-cfg.wall_thickness_m*(1+cfg.taper_fraction)))
            damage=float(max(0.,-combo[:,d].min()))
            # Von Mises must be at least normal-stress-only equivalent;
            # unpredicted shear prevents a full constitutive gate.
            vmin=np.sqrt(.5*((combo[:,rr]-combo[:,zz])**2+(combo[:,zz]-combo[:,hh])**2+(combo[:,hh]-combo[:,rr])**2))
            vmdev=float(max(0.,np.max(vmin-combo[:,v]))/max(1.,np.max(vmin)))
            results.extend([SurrogateGateResult("axisymmetric_integrity.temperature_domain",tdev<=.01,tdev,.01,"Raw reference temperature domain.").to_dict(),
                SurrogateGateResult("axisymmetric_integrity.thickness_domain",thickness<=1e-8,thickness,1e-8,"Raw remaining-wall bounds, not code compliance.").to_dict(),
                SurrogateGateResult("axisymmetric_integrity.damage_domain",damage<=1e-10,damage,1e-10,"Illustrative cycle index nonnegative, not fatigue qualification.").to_dict(),
                SurrogateGateResult("axisymmetric_integrity.vm_lower_bound",vmdev<=.01,vmdev,.01,"Von Mises must exceed normal-only equivalent; shear not predicted, not full constitutive proof.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.axisymmetric_integrity_balance",None,detail="Missing hash-verified native integrity history").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native axisymmetric integrity evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=integrity.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.axisymmetric_integrity_balance",residual<=1e-7,residual,1e-7,"Independent hydraulic, heat, corrosion, constitutive and sampled FE replay; not surrogate PDE or safety validation.").to_dict())
        if case_name == "integrated_pipe_integrity":
            prefix = (__package__+".") if __package__ else ""
            integrity = importlib.import_module(prefix+"pipe_integrity")
            cfg = integrity.config_for(record["geometry"],record["operating"])
            pj,tj,wj,rj,sj,dj=[names.index(name) for name in ("pressure_pa","fluid_temperature_k","inner_wall_cell_temperature_k","remaining_thickness_m","inner_hoop_pa","damage_index")]
            tdev=float(max(0.,250.-predicted[:,tj].min(),250.-predicted[:,wj].min(),predicted[:,tj].max()-700.,predicted[:,wj].max()-700.))
            results.append(SurrogateGateResult("pipe_integrity.thermal_scope",tdev<=.1,tdev,.1,
                "Temperature numerical domain, not allowable operation.").to_dict())
            low=.8*cfg.wall_thickness_m
            high=cfg.wall_thickness_m
            thick=float(max(0.,low-predicted[:,rj].min(),predicted[:,rj].max()-high,low-target[:,rj].min(),target[:,rj].max()-high))
            results.append(SurrogateGateResult("remaining_thickness_m.recession_scope",thick<=1e-8,thick,1e-8,
                "Raw remaining thickness in moving wall numerical scope, not safety limit.").to_dict())
            threshold=cfg.remaining_threshold_fraction*cfg.wall_thickness_m
            agree=bool(np.all((predicted[:,rj]<=threshold)==(target[:,rj]<=threshold)))
            results.append(SurrogateGateResult("remaining_thickness_m.threshold_status",agree,
                detail="Illustrative threshold status at horizon only, not life or failure prediction.").to_dict())
            negative=float(max(0.,-predicted[:,dj].min(),-target[:,dj].min()))
            results.append(SurrogateGateResult("damage_index.nonnegative",negative<=1e-12,negative,1e-12,
                "Nonnegative complete-cycle index, not failure or fatigue life criterion.").to_dict())
            ro=cfg.outer_radius_m
            ri=ro-predicted[:,rj]
            if np.any(ri<=0) or np.any(ri>=ro):
                results.append(SurrogateGateResult("inner_hoop_pa.lame_relation",False,
                    detail="Predicted geometry does not admit Lamé elasticity.").to_dict())
            else:
                h=(predicted[:,pj]*(ri**2+ro**2)-2*cfg.external_pressure_pa*ro**2)/(ro**2-ri**2)
                inconsistency=float(np.max(np.abs(h-predicted[:,sj]))/50e6)
                results.append(SurrogateGateResult("inner_hoop_pa.lame_relation",inconsistency<=.02,inconsistency,.02,
                    "Pressure-only Lamé consistency, normalized by declared field scale, not allowable stress.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.pipe_integrity_balance",None,
                    detail="Missing hash-verified pipe integrity native histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native integrity evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=integrity.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.pipe_integrity_balance",residual<=1e-9,
                    residual,1e-9,"Independent native mass/heat, corrosion, Lamé and cycle-damage replay, not surrogate PDE or safety validation.").to_dict())
        if case_name == "thermal_gas_liquid_flowline":
            prefix = (__package__+".") if __package__ else ""
            flow = importlib.import_module(prefix+"thermal_flowline")
            j,k,u,T,W,H=[names.index(name) for name in ("pressure_pa","gas_volume_fraction","axial_velocity_m_s","temperature_k","wall_temperature_k","sampled_peak_temperature_k")]
            combo=np.vstack((predicted,target))
            pdev=float(max(0.,2e5-combo[:,j].min(),combo[:,j].max()-2e7))
            fracdev=float(max(0.,-combo[:,k].min(),combo[:,k].max()-1.))
            vdev=float(np.abs(combo[:,u]).max())
            tdev=float(max(0.,220-combo[:,[T,W,H]].min(),combo[:,[T,W,H]].max()-500,(combo[:,T]-combo[:,H]).max()))
            results.extend([SurrogateGateResult("thermal_flowline.pressure_domain",pdev<=1.,pdev,1.,"Raw absolute pressure within reference scope.").to_dict(),
                SurrogateGateResult("thermal_flowline.fraction_domain",fracdev<=1e-8,fracdev,1e-8,"Raw volume fraction.").to_dict(),
                SurrogateGateResult("thermal_flowline.velocity_domain",vdev<=100.,vdev,100.,"Reference domain, not safety.").to_dict(),
                SurrogateGateResult("thermal_flowline.temperature_history",tdev<=.01,tdev,.01,"Raw fluid/wall temperature and sampled peak at least final.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.thermal_flowline_balance",None,detail="Missing hash-verified native thermal history").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native thermal flowline evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=flow.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.thermal_flowline_balance",residual<=1e-8,residual,1e-8,"Independent native EOS and mass/momentum/fluid+wall total energy recurrence, not surrogate PDE validation.").to_dict())
        if case_name == "transient_gas_liquid_flowline":
            prefix = (__package__+".") if __package__ else ""
            flow = importlib.import_module(prefix+"transient_flow_assurance")
            cfg = flow.config_for(record["geometry"],record["operating"])
            j,k,u,h=[names.index(name) for name in ("pressure_pa","gas_volume_fraction","axial_velocity_m_s","sampled_peak_pressure_pa")]
            pdev=float(max(0.,cfg.min_pressure_pa-predicted[:,j].min(),cfg.min_pressure_pa-target[:,j].min(),
                predicted[:,j].max()-cfg.max_pressure_pa,target[:,j].max()-cfg.max_pressure_pa,
                predicted[:,h].max()-cfg.max_pressure_pa,target[:,h].max()-cfg.max_pressure_pa,
                (predicted[:,j]-predicted[:,h]).max(),(target[:,j]-target[:,h]).max()))
            results.append(SurrogateGateResult("flowline.pressure_history_domain",pdev<=1.,pdev,1.,
                "Raw absolute pressure domain and sampled peak at least final; not operating or safety certification.").to_dict())
            fracdev=float(max(0.,-predicted[:,k].min(),-target[:,k].min(),predicted[:,k].max()-1.,target[:,k].max()-1.))
            results.append(SurrogateGateResult("gas_volume_fraction.domain",fracdev<=1e-8,fracdev,1e-8,
                "Raw gas volume fraction must be in [0,1].").to_dict())
            vdev=float(max(np.abs(predicted[:,u]).max(),np.abs(target[:,u]).max()))
            results.append(SurrogateGateResult("axial_velocity_m_s.research_domain",vdev<=100.,vdev,100.,
                "Velocity absolute bound is the simplified reference's numerical scope, not safe operation.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.flowline_conservation",None,
                    detail="Missing hash-verified native mass/momentum and FV replay data").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native flowline evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=flow.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.flowline_conservation",residual<=1e-9,
                    residual,1e-9,"Independent native EOS and FV mass/momentum/source replay, not surrogate PDE or thermal energy validation.").to_dict())
        if case_name in {"reservoir_history_match_fv", "reservoir_layered_history_match"}:
            prefix = (__package__+".") if __package__ else ""
            hm = importlib.import_module(prefix+("layered_history_match" if case_name=="reservoir_layered_history_match" else "history_match"))
            cfg,_ = hm.config_for(record["geometry"],record["operating"])
            j=names.index("overpressure_pa")
            got,ref=predicted[:,j],target[:,j]
            if case_name=="reservoir_layered_history_match":
                from pinneapple_simulation.oilfield.layered_history_match import support_weights
                deviation=float(max(0.,1.-cfg.reference_pressure_pa-got.min(),1.-cfg.reference_pressure_pa-ref.min()))
                results.append(SurrogateGateResult("pressure_pa.positive_absolute",deviation==0.,deviation,0.,
                    "Signed excess may be negative; absolute pressure must remain positive.").to_dict())
                support=support_weights(cfg,"producer")
                gauge=float(max(abs(got@support),abs(ref@support)))
            else:
                deviation=float(max(0.,-got.min(),-ref.min()))
                results.append(SurrogateGateResult("overpressure_pa.nonnegative",deviation<=1e-6,deviation,1e-6,
                    "Incompressible rate-source/producer pressure excess; no field pressure rating.").to_dict())
                gauge=float(max(abs(got[cfg.producer]),abs(ref[cfg.producer])))
            results.append(SurrogateGateResult("overpressure_pa.producer_gauge",gauge<=1e4,gauge,1e4,
                "Producer reference pressure (volume-weighted support for 3-D case) must be near zero excess; not wellbore BHP model.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.reservoir_balance",None,
                    detail="No hash-verified native pressure and phase ledgers").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native reservoir evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=hm.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.reservoir_balance",residual<=1e-8,
                    residual,1e-8,"Independent native phase conservation/pressure flux reconstruction, not surrogate PDE verification.").to_dict())
        if case_name in {"machining_tool_wear", "machining_tool_holder_3d"}:
            prefix = (__package__+".") if __package__ else ""
            machining = importlib.import_module(prefix+("tool_holder_3d" if case_name=="machining_tool_holder_3d" else "machining_wear"))
            cfg = machining.config_for(record["geometry"],record["operating"])
            ti,pk,wd,ht=[names.index(name) for name in ("temperature_k","peak_temperature_k","wear_depth_m","holder_temperature_k")]
            got,ref=predicted[:,wd],target[:,wd]
            violation=float(max(0.,-got.min(),-ref.min(),got.max()-.08*cfg.thickness_m,ref.max()-.08*cfg.thickness_m))
            results.append(SurrogateGateResult("wear_depth_m.material_domain",violation==0.,violation,0.,
                "Research fixed-geometry wear domain; not a machine safety limit.").to_dict())
            spread=float(max(np.ptp(got),np.ptp(ref)))
            results.append(SurrogateGateResult("wear_depth_m.uniformity",spread<=1e-6,spread,1e-6,
                "Equivalent global maximum wear scalar repeated across reference cells; local wear map is native-only for the 3-D case.").to_dict())
            agree=bool((got.mean()>=cfg.wear_threshold_m)==(ref.mean()>=cfg.wear_threshold_m))
            results.append(SurrogateGateResult("wear_depth_m.threshold_status",agree,
                detail="Illustrative horizon event status only, not actual service life or event-time prediction.").to_dict())
            therm=float(max(0.,cfg.ambient_k-predicted[:,ti].min(),cfg.ambient_k-predicted[:,ht].min(),
                         cfg.ambient_k-predicted[:,pk].min(),predicted[:,pk].max()-1500.,
                         (predicted[:,ti]-predicted[:,pk]).max(),(target[:,ti]-target[:,pk]).max()))
            results.append(SurrogateGateResult("machining_thermal.history_domain",therm<=.1,therm,.1,
                "Peak at least final temperature, thermal envelope; raw predictions, not plant certification.").to_dict())
            holder_spread=float(max(np.ptp(predicted[:,ht]),np.ptp(target[:,ht])))
            results.append(SurrogateGateResult("holder_temperature_k.uniformity",holder_spread<=.1,holder_spread,.1,
                "Global mean holder temperature is repeated; actual cell temperatures are separate fields.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            sensor_path=out/"native"/label/"synthetic_observations.npz"
            rawfiles=native_cases.get(label,{}).get("files",{})
            expected=rawfiles.get("native_fields.npz",{}).get("sha256")
            sensor_hash=rawfiles.get("synthetic_observations.npz",{}).get("sha256")
            if not expected or not sensor_hash or not native_field_path.is_file() or not sensor_path.is_file():
                results.append(SurrogateGateResult("native_reference.tool_energy_wear",None,
                    detail="Missing hash-verified native thermal, wear or sensor archive").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected or _hash(_contained(out,sensor_path))!=sensor_hash:
                    raise ValueError(f"Native tool evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=machining.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                if case_name=="machining_tool_holder_3d":
                    machining.audit_observations(native_field_path,sensor_path,record["geometry"],record["operating"])
                results.append(SurrogateGateResult("native_reference.tool_energy_wear",residual<=1e-9,
                    residual,1e-9,"Independently reconstructed native tool cell/holder energy, wear and masked sensor ledger, not surrogate PDE verification.").to_dict())
        if case_name in {"multipass_welding_section", "multipass_welding_deposited"}:
            prefix = (__package__+".") if __package__ else ""
            welding = importlib.import_module(prefix+("deposited_welding" if case_name=="multipass_welding_deposited" else "multipass_welding"))
            cfg = welding.config_for(record["geometry"], record["operating"])
            tj, hj, sj = [names.index(name) for name in ("peak_temperature_k", "above_threshold_s", "section_sigma_xx_pa")]
            upper=2400. if case_name=="multipass_welding_deposited" else cfg.solidus_limit_k
            pdev=float(max(0.,cfg.ambient_k-predicted[:,tj].min(),predicted[:,tj].max()-upper,
                           cfg.ambient_k-target[:,tj].min(),target[:,tj].max()-upper,
                           -predicted[:,hj].min(),predicted[:,hj].max()-cfg.duration_s,
                           -target[:,hj].min(),target[:,hj].max()-cfg.duration_s))
            results.append(SurrogateGateResult("weld_thermal.research_envelope",pdev<=1e-5,pdev,1e-5,
                "Raw sampled peak and exposure-duration domain; not weld qualification.").to_dict())
            if case_name=="multipass_welding_deposited":
                from pinneapple_simulation.metallurgy.deposited_welding import deposited_axes,activation_times,fibre_basis
                axes=deposited_axes(cfg)
                mask=np.isfinite(activation_times(cfg,axes))
                basis,area=fibre_basis(cfg,axes)
                ppfull=np.zeros(mask.shape);rrfull=ppfull.copy()
                ppfull[mask]=predicted[:,sj];rrfull[mask]=target[:,sj]
                residual=float(max(np.abs((ppfull.reshape(cfg.nx,-1)*area)@basis).max(),
                                   np.abs((rrfull.reshape(cfg.nx,-1)*area)@basis).max())/(area.sum()*cfg.yield_ambient_pa))
                lj=names.index("peak_liquid_fraction")
                f=np.clip((predicted[:,tj]-cfg.solidus_limit_k)/(cfg.liquidus_k-cfg.solidus_limit_k),0.,1.)
                mismatch=float(np.max(np.abs(f-predicted[:,lj])))
                results.append(SurrogateGateResult("weld_thermal.peak_phase_constitutive",mismatch<=.02,mismatch,.02,
                    "Predicted raw peak liquid fraction must match declared enthalpy-law peak temperature.").to_dict())
            else:
                y=2*(np.arange(cfg.ny)+.5)/cfg.ny-1
                z=2*(np.arange(cfg.nz)+.5)/cfg.nz-1
                Y,Z=np.meshgrid(y,z,indexing="ij")
                basis=np.column_stack((np.ones(cfg.ny*cfg.nz),Y.ravel(),Z.ravel()))
                residual=float(max(np.abs(predicted[:,sj].reshape(cfg.nx,-1)@basis).max(),
                                   np.abs(target[:,sj].reshape(cfg.nx,-1)@basis).max())/(basis.shape[0]*cfg.yield_ambient_pa))
            results.append(SurrogateGateResult("section_sigma_xx_pa.section_resultants",residual<=.01,residual,.01,
                "Zero normalized axial force and two moment resultants, reduced model only, not full tensor equilibrium.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.welding_thermal_section",None,
                    detail="Missing hash-verified native welding histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native welding evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                er,sr=welding.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.welding_thermal_section",max(er,sr)<=1e-9,
                    max(er,sr),1e-9,"Independent native thermal replay and section return-map/resultant audit, not surrogate PDE verification.").to_dict())
        if case_name in {"refractory_recession_life", "refractory_recession_rz"}:
            prefix = (__package__+".") if __package__ else ""
            refractory = importlib.import_module(prefix+("refractory_rz" if case_name=="refractory_recession_rz" else "refractory_life"))
            cfg = refractory.config_for(record["geometry"],record["operating"])
            j = names.index("recession_m")
            got, ref = predicted[:,j],target[:,j]
            upper = .92*cfg.working_thickness_m
            violations = max(0.,-float(got.min()),-float(ref.min()),float(got.max())-upper,float(ref.max())-upper)
            results.append(SurrogateGateResult("recession_m.material_domain",violations==0.,violations,0.,
                "Raw recession must be nonnegative and leave at least 8% working thickness (reference scope limit, not a safety limit).").to_dict())
            if case_name == "refractory_recession_rz":
                nr=cfg.working_cells+cfg.backing_cells
                got,ref=got.reshape(cfg.axial_cells,nr),ref.reshape(cfg.axial_cells,nr)
                spread=float(max(np.ptp(got,axis=1).max(),np.ptp(ref,axis=1).max()))
            else:
                spread = float(max(np.ptp(got),np.ptp(ref)))
            results.append(SurrogateGateResult("recession_m.axisymmetric_uniformity",spread<=1e-4,spread,1e-4,
                "Recession is repeated only within each axial column for r-z cases, globally for legacy uniform case; no azimuthal estimate.").to_dict())
            critical = (1.-cfg.threshold_remaining_fraction)*cfg.working_thickness_m
            threshold_agreement = bool(np.all((np.mean(got,axis=-1)>=critical)==(np.mean(ref,axis=-1)>=critical)))
            results.append(SurrogateGateResult("recession_m.threshold_status_at_horizon",threshold_agreement,
                detail="Illustrative threshold crossed/not crossed by report horizon only; no surrogate event-time or service-life claim.").to_dict())
            tj=names.index("temperature_k")
            cold=min(cfg.cold_bulk_k,cfg.initial_temperature_k,cfg.hot_mean_k-cfg.hot_amplitude_k)
            hot=max(cfg.initial_temperature_k,cfg.hot_mean_k+cfg.hot_amplitude_k+getattr(cfg,"slag_extra_k",0.))
            thermal_deviation=float(max(0.,cold-predicted[:,tj].min(),predicted[:,tj].max()-hot,
                                         cold-target[:,tj].min(),target[:,tj].max()-hot))
            results.append(SurrogateGateResult("temperature_k.refractory_envelope",thermal_deviation<=.1,
                thermal_deviation,.1,"Declared passive thermal reference envelope; not plant safety certification.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.refractory_energy_recession",None,
                    detail="Missing hash-verified native material/energy and threshold histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native refractory evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=refractory.audit_native_ledger(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.refractory_energy_recession",residual<=1e-9,
                    residual,1e-9,"Independently reconstructed reference thermal, material-removal and censoring history, not surrogate PDE verification.").to_dict())
        if case_name == "civil_solid_bolted_joint":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"solid_bolted_joint")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ci,cj=[names.index(k) for k in ("preload_contact_pressure_pa","final_contact_pressure_pa")]
            negative=float(max(0.,-predicted[:,ci].min(),-predicted[:,cj].min()))
            slip_index=names.index("relative_slip_x_m")
            gap=cfg.hole_radius_m-cfg.shank_radius_m
            slip_violation=float(max(0.,np.max(abs(predicted[:,slip_index]))-gap/2.))
            results.extend([
                SurrogateGateResult("joint.contact_pressure_nonnegative",negative<=1.,negative,1.,
                    "Raw locked contact-pressure sign, no postprocessing.").to_dict(),
                SurrogateGateResult("joint.clearance_scope",slip_violation<=1e-9,slip_violation,1e-9,
                    "Predicted relative slip stays within declared non-bearing domain; not a joint capacity test.").to_dict()])
            native_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.solid_joint_force",None,detail="Missing native contact resultant evidence.").to_dict())
            else:
                if _hash(_contained(out,native_path))!=expected:
                    raise ValueError(f"Native solid joint evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("clamp_relative","coulomb_bound_relative","global_horizontal_relative","upper_horizontal_relative")))
                results.append(SurrogateGateResult("native_reference.solid_joint_force",residual<=.02,residual,.02,
                    "Independent native contact resultant and horizontal reaction ledger; not learned traction verification.").to_dict())
                results.append(SurrogateGateResult("native_reference.solid_joint_shaft_section",diag["shaft_section_relative"]<=.03,
                    diag["shaft_section_relative"],.03,"Native extrapolated shank section force vs prescribed preload; retain discretization failure.").to_dict())
        if case_name == "civil_curved_particle_bend":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"curved_particle_bend")
            from pinneapple_simulation.numerical_solvers.curved_particle_bend import surface
            cfg=mod.config_for(record["geometry"],record["operating"])
            area=surface(cfg)[2]
            d,e,n=[names.index(k) for k in ("contact_mass_flux_kg_m2_s","impact_power_w_m2","normal_impact_power_w_m2")]
            bend_scales=(1e-4,1e-10,1e-10)
            undershoot=float(max(0.,*(-predicted[:,j].min()/scale for j,scale in zip((d,e,n),bend_scales,strict=False))))
            power_violation=float(max(0.,np.max(predicted[:,n]-predicted[:,e]))/1e-10)
            mass_violation=float(max(0.,float(area@predicted[:,d])/cfg.solids_rate_kg_s-1.))
            results.extend([
                SurrogateGateResult("bend.nonnegative_contact_power",undershoot<=1e-6,undershoot,1e-6,
                    "Raw locked particle flux and impact power are nonnegative (scaled violation).").to_dict(),
                SurrogateGateResult("bend.normal_impact_power_bound",power_violation<=1e-6,power_violation,1e-6,
                    "Normal incident power cannot exceed total incident kinetic power.").to_dict(),
                SurrogateGateResult("bend.deposition_supply",mass_violation<=1e-6,mass_violation,1e-6,
                    "Integrated first-contact mass cannot exceed incoming solids rate.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.bend_ledger",None,
                    detail="Missing hash-verified native particle/pressure-work ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native bend evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("flow_relative","pressure_work_relative","weak_relative","parcel_mass_relative","wall_mass_relative","impact_power_relative","wall_event_relative","outlet_event_rad")))
                results.append(SurrogateGateResult("native_reference.bend_ledger",residual<=1e-6,residual,1e-6,
                    "Native Stokes and first-contact ledger, not learned momentum validation.").to_dict())
        if case_name == "civil_ipm_period_loss":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_ipm_period_loss")
            cfg=mod.config_for(record["geometry"],record["operating"])
            bi=[names.index(k) for k in ("flux_x_t","flux_y_t","flux_magnitude_t")]
            t,di,qi,cu,fe=[names.index(k) for k in ("mean_torque_nm","psi_d_wb","psi_q_wb","active_copper_loss_w","stator_fundamental_iron_loss_w")]
            mag=float(np.max(abs(np.linalg.norm(predicted[:,bi[:2]],axis=1)-predicted[:,bi[2]])))
            id_=-cfg.phase_current_peak_a*np.sin(np.deg2rad(cfg.current_angle_deg))
            iq_=cfg.phase_current_peak_a*np.cos(np.deg2rad(cfg.current_angle_deg))
            torque=float(np.mean(predicted[:,t]))
            dqtorque=float(6*(np.mean(predicted[:,di])*iq_-np.mean(predicted[:,qi])*id_))
            tdq=float(abs(torque-dqtorque)/max(abs(torque),1e-30))
            neg=float(max(0.,-predicted[:,cu].min(),-predicted[:,fe].min()))
            # Scalar fields must be spatially constant; report raw normalized spread.
            spread=float(max(np.ptp(predicted[:,j])/max(abs(np.mean(predicted[:,j])),1e-12) for j in (t,di,qi,cu,fe)))
            results.extend([
                SurrogateGateResult("ipm.flux_magnitude_identity",mag<=.05,mag,.05,"Predicted B-vector magnitude identity.").to_dict(),
                SurrogateGateResult("ipm.global_scalar_constancy",spread<=.05,spread,.05,"Torque, dq flux and losses are global scalar targets.").to_dict(),
                SurrogateGateResult("ipm.predicted_dq_torque_identity",tdq<=.05,tdq,.05,"Independent dq torque relation from raw predicted period-mean fluxes.").to_dict(),
                SurrogateGateResult("ipm.loss_nonnegative",neg<=1.,neg,1.,"Predicted active copper and first-harmonic iron loss nonnegative.").to_dict()])
            native_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.ipm_full_period",None,detail="Missing hash-verified nonlinear native evidence.").to_dict())
            else:
                if _hash(_contained(out,native_path))!=expected:
                    raise ValueError(f"Native IPM evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                ref=mod.audit_native(native_path,record["geometry"],record["operating"],query,target)
                residual=float(max(ref[k] for k in ("weak_relative","source_work_relative","flux_normal_jump_relative","copper_circuit_relative")))
                results.append(SurrogateGateResult("native_reference.ipm_full_period",residual<=1e-6,residual,1e-6,
                    "Native nonlinear stationarity, discrete curl and copper work replay, not learned PDE proof.").to_dict())
                for key,limit in (("torque_dq_relative",.05),("virtual_work_relative",.03),("airgap_annuli_relative_spread",.05),("iron_major_above_catalogue_volume_fraction",.05),("bh_above_catalogue_max_volume_fraction",.05)):
                    value=float(ref[key])
                    results.append(SurrogateGateResult("native_reference.ipm_"+key,value<=limit,value,limit,
                        "Independent native torque consistency or declared catalogue-extrapolation bound; preserve unresolved failure.").to_dict())
        if case_name == "civil_finite_eddy_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"finite_eddy_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            d=mod.predicted_ledger(cfg,query,predicted)
            results.extend([
                SurrogateGateResult("eddy.current_constitutive",d["current_constitutive_relative"]<=.1,d["current_constitutive_relative"],.1,
                    "Independent complex Jphi = -i omega sigma Aphi replay from raw predicted fields.").to_dict(),
                SurrogateGateResult("eddy.joule_constitutive",d["joule_constitutive_relative"]<=.15,d["joule_constitutive_relative"],.15,
                    "Independent time-average local Joule density from squared predicted phasor current.").to_dict(),
                SurrogateGateResult("eddy.joule_nonnegative",d["joule_nonnegative_violation"]<=1.,d["joule_nonnegative_violation"],1.,
                    "Raw time-averaged dissipated power density must be nonnegative.").to_dict()])
            native_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.eddy_harmonic_power",None,detail="Missing hash-verified native complex power evidence.").to_dict())
            else:
                if _hash(_contained(out,native_path))!=expected:
                    raise ValueError(f"Native eddy coupon evidence hash mismatch: {label}")
                ref=mod.audit_native(native_path,record["geometry"],record["operating"],query,target)
                residual=float(max(ref[k] for k in ("local_operator_relative","air_local_operator_relative","intact_operator_relative","intact_real_power_relative","real_power_relative","reactive_power_relative","divergence_relative","amp_turn_relative")))
                results.append(SurrogateGateResult("native_reference.eddy_harmonic_power",residual<=1e-7,residual,1e-7,
                    "Native complex field/power/flux ledger; not learned full-domain Maxwell verification.").to_dict())
                rel=float(abs(d["joule_power_w"]-ref["joule_power_w"])/max(ref["joule_power_w"],1e-30))
                results.append(SurrogateGateResult("eddy.integrated_joule_accuracy",rel<=.15,rel,.15,
                    "Predicted coupon integrated Joule power vs locked native value.").to_dict())
        if case_name == "civil_resolved_pcb_junction":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"resolved_pcb_package")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ti,ri=[names.index(k) for k in ("temperature_k","temperature_rise_k")]
            fidx=[names.index("heat_flux_"+axis+"_w_m2") for axis in "xyz"]
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted[:,ti],predicted[:,fidx])
            mismatch=float(np.max(abs(predicted[:,ti]-cfg.ambient_k-predicted[:,ri])))
            violation=float(max(0.,cfg.ambient_k-predicted[:,ti].min()))
            results.extend([
                SurrogateGateResult("pcb.temperature_rise_identity",mismatch<=.5,mismatch,.5,
                    "Raw locked temperature-rise identity.").to_dict(),
                SurrogateGateResult("pcb.passive_temperature_bound",violation<=.1,violation,.1,
                    "Positive heat source and prescribed cooler ambient; no certification.").to_dict(),
                SurrogateGateResult("pcb.predicted_boundary_energy",diag["energy_relative"]<=.05,diag["energy_relative"],.05,
                    "Independent film/conduction boundary power replay from predicted cell temperatures.").to_dict(),
                SurrogateGateResult("pcb.predicted_local_balance",diag["local_residual_normalized"]<=.05,diag["local_residual_normalized"],.05,
                    "Independent conservative cell power residual, normalized by total source.").to_dict(),
                SurrogateGateResult("pcb.predicted_flux_consistency",diag["flux_consistency_relative"]<=.15,diag["flux_consistency_relative"],.15,
                    "Native face operator replay vs predicted flux vector; no clipping.").to_dict()])
            native_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.pcb_energy",None,detail="Missing hash-verified native PCB ledger.").to_dict())
            else:
                if _hash(_contained(out,native_path))!=expected:
                    raise ValueError(f"Native PCB evidence hash mismatch: {label}")
                dpcb=mod.audit_native(native_path,record["geometry"],record["operating"],query,target)
                residual=float(max(dpcb["global_energy_relative"],dpcb["max_cell_energy_relative"]))
                results.append(SurrogateGateResult("native_reference.pcb_energy",residual<=1e-7,residual,1e-7,
                    "Native dimensional power balance and local face replay, not learned physics approval.").to_dict())
        if case_name == "civil_control_arm_cyclic_lab":
            prefix = (__package__ + ".") if __package__ else ""
            mod = importlib.import_module(prefix + "civil_control_arm_lab")
            cfg = mod.config_for(record["geometry"], record["operating"])
            darm = mod.prediction_gates(cfg, predicted)
            for key, tolerance in (("negative_displacement_m", 0.), ("negative_amplitude_pa", 0.),
                                   ("negative_log_index", 0.), ("illustrative_index_identity", .05),
                                   ("amplitude_invalid_fraction", 0.)):
                value = float(darm[key])
                results.append(SurrogateGateResult("civil_control_arm_lab." + key,
                    value <= tolerance, value, tolerance,
                    "Raw predicted stress amplitude and illustrative cycle-index algebra; not fatigue life or safety.").to_dict())
            native_path = out / "native" / label / "native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_control_arm_ledger", None,
                    detail="Missing hash-verified native control-arm solid evidence.").to_dict())
            else:
                if _hash(_contained(out, native_path)) != expected:
                    raise ValueError(f"Native control-arm evidence hash mismatch: {label}")
                with np.load(path, allow_pickle=False) as saved:
                    query = saved["query_m"]
                diag = mod.audit_native(native_path, record["geometry"], record["operating"], query, target)
                residual = float(max(diag[k] for k in ("force_relative", "moment_relative",
                    "weak_relative", "energy_relative", "constraint_error_m")))
                results.append(SurrogateGateResult("native_reference.civil_control_arm_ledger",
                    residual <= 1e-7, residual, 1e-7,
                    "Native two-block force, moment, energy, constitutive and cycle-index replay. Not learned field qualification.").to_dict())
        if case_name == "civil_solid_rotor_pad_thermal":
            prefix = (__package__ + ".") if __package__ else ""
            mod = importlib.import_module(prefix + "civil_rotor_pad_thermal")
            cfg = mod.config_for(record["geometry"], record["operating"])
            with np.load(path, allow_pickle=False) as saved:
                query = saved["query_m"]
            dbrake = mod.prediction_gates(cfg, query, predicted)
            for key, tolerance in (("peak_final_violation_k", 1.), ("below_ambient_k", 1.),
                                   ("peak_time_violation_s", .01), ("scalar_heat_spread_j", 1.),
                                   ("negative_heat_j", 0.), ("energy_relative", .05)):
                value = float(dbrake[key])
                results.append(SurrogateGateResult("civil_rotor_pad_thermal." + key,
                    value <= tolerance, value, tolerance,
                    "Raw learned thermal field, capacity-weighted energy and temporal envelope; no braking qualification.").to_dict())
            native_path = out / "native" / label / "native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_rotor_pad_ledger", None,
                    detail="Missing hash-verified native rotor/pad thermal evidence.").to_dict())
            else:
                if _hash(_contained(out, native_path)) != expected:
                    raise ValueError(f"Native rotor thermal evidence hash mismatch: {label}")
                diag = mod.audit_native(native_path, record["geometry"], record["operating"], query, target)
                residual = float(max(diag[k] for k in ("rotor_volume_relative", "pad_volume_relative",
                    "contact_area_relative", "source_energy_relative", "local_power_relative", "global_energy_relative")))
                results.append(SurrogateGateResult("native_reference.civil_rotor_pad_ledger",
                    residual <= 1e-8, residual, 1e-8,
                    "Native cylindrical local/global energy and exact geometric ledger, not thermal qualification.").to_dict())
        if case_name == "european_log_price_call_put":
            prefix = (__package__ + ".") if __package__ else ""
            mod = importlib.import_module(prefix + "european_log_pde")
            cfg = mod.config_for(record["geometry"], record["operating"])
            with np.load(path, allow_pickle=False) as saved:
                query = saved["query_m"]
            deuro = mod.prediction_gates(cfg, query, predicted)
            for key, tolerance in (("parity_max_normalized", .02), ("price_bound_violation", .01),
                                   ("delta_parity_max", .02), ("delta_bound_violation", .01),
                                   ("gamma_parity_max", .05), ("negative_gamma_scaled", .01)):
                value = float(deuro[key])
                results.append(SurrogateGateResult("european_log_pde." + key,
                    value <= tolerance, value, tolerance,
                    "Raw numerical PDE surrogate payoff/derivative parity and mathematical bounds, not financial guidance.").to_dict())
            native_path = out / "native" / label / "native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.european_log_pde_ledger", None,
                    detail="Missing hash-verified native CN/Rannacher evidence.").to_dict())
            else:
                if _hash(_contained(out, native_path)) != expected:
                    raise ValueError(f"Native European PDE evidence hash mismatch: {label}")
                diag = mod.audit_native(native_path, record["geometry"], record["operating"], query, target)
                residual = float(max(diag[k] for k in ("startup_and_cn_residual", "payoff_error", "boundary_error")))
                results.append(SurrogateGateResult("native_reference.european_log_pde_ledger",
                    residual <= 1e-8, residual, 1e-8,
                    "Native discrete payoff/BC and CN/Rannacher recurrence, not learned PDE verification.").to_dict())
        if case_name == "civil_axisymmetric_compression_coupon":
            prefix = (__package__ + ".") if __package__ else ""
            mod = importlib.import_module(prefix + "civil_solid_compression")
            cfg = mod.config_for(record["geometry"], record["operating"])
            with np.load(path, allow_pickle=False) as saved:
                query = saved["query_m"]
            dsolid = mod.prediction_gates(cfg, query, predicted)
            for key, tolerance in (("constraint_relative", .01), ("weak_equilibrium_relative", .05),
                                   ("constitutive_relative", .10)):
                value = float(dsolid[key])
                results.append(SurrogateGateResult("civil_solid_compression." + key,
                    value <= tolerance, value, tolerance,
                    "Raw predicted meridian fields; axis regularity, support, stiffness and recovered stress replay.").to_dict())
            native_path = out / "native" / label / "native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_solid_compression_ledger", None,
                    detail="Missing hash-verified native axisymmetric solid evidence.").to_dict())
            else:
                if _hash(_contained(out, native_path)) != expected:
                    raise ValueError(f"Native compression evidence hash mismatch: {label}")
                diag = mod.audit_native(native_path, record["geometry"], record["operating"], query, target)
                residual = float(max(diag[k] for k in ("volume_relative", "applied_force_relative",
                    "axial_force_relative", "free_weak_relative", "energy_relative", "constraint_error_m")))
                results.append(SurrogateGateResult("native_reference.civil_solid_compression_ledger",
                    residual <= 1e-8, residual, 1e-8,
                    "Native r-weighted displacement/stress/force and energy ledger, not structural qualification.").to_dict())
        if case_name == "civil_stationary_air_utility":
            prefix = (__package__ + ".") if __package__ else ""
            mod = importlib.import_module(prefix + "civil_air_utility")
            cfg = mod.config_for(record["geometry"], record["operating"])
            with np.load(path, allow_pickle=False) as saved:
                query = saved["query_m"]
            da = mod.prediction_gates(cfg, query, predicted)
            for key, tolerance in (("eos_relative", .02), ("mass_relative", .02),
                                   ("system_energy_relative", .05), ("initial_temperature_error_k", 1.),
                                   ("initial_energy_error_j", 100.), ("negative_work_increment_j", 0.)):
                value = float(da[key])
                results.append(SurrogateGateResult("civil_air_utility." + key,
                    value <= tolerance, value, tolerance,
                    "Raw time-encoded learned receiver mass, energy, initial state and work checks.").to_dict())
            native_path = out / "native" / label / "native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_air_utility_ledger", None,
                    detail="Missing hash-verified native receiver evidence.").to_dict())
            else:
                if _hash(_contained(out, native_path)) != expected:
                    raise ValueError(f"Native receiver evidence hash mismatch: {label}")
                diag = mod.audit_native(native_path, record["geometry"], record["operating"], query, target)
                residual = float(max(diag[k] for k in ("mass_relative", "gas_energy_relative",
                    "wall_energy_relative", "system_energy_relative", "eos_relative", "wall_volume_relative")))
                results.append(SurrogateGateResult("native_reference.civil_air_utility_ledger",
                    residual <= 1e-7, residual, 1e-7,
                    "Native midpoint mass/energy and wall-volume closure, not plant qualification.").to_dict())
        if case_name == "civil_stationary_building_box":
            prefix = (__package__ + ".") if __package__ else ""
            mod = importlib.import_module(prefix + "civil_building_box")
            cfg = mod.config_for(record["geometry"], record["operating"])
            with np.load(path, allow_pickle=False) as saved:
                query = saved["query_m"]
            dbox = mod.predicted_gates(cfg, query, predicted)
            for key, tolerance in (("clamp_relative", .01), ("weak_force_relative", .05),
                                   ("magnitude_relative", .05), ("negative_vm_pa", 0.)):
                value = float(dbox[key])
                results.append(SurrogateGateResult("civil_building_box." + key,
                    value <= tolerance, value, tolerance,
                    "Raw learned field, clamp and independent stiffness/force replay; no corrective projection.").to_dict())
            native_path = out / "native" / label / "native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_building_box_ledger", None,
                    detail="Missing hash-verified native solid field evidence.").to_dict())
            else:
                if _hash(_contained(out, native_path)) != expected:
                    raise ValueError(f"Native building coupon evidence hash mismatch: {label}")
                diag = mod.audit_native(native_path, record["geometry"], record["operating"], query, target)
                residual = float(max(diag[k] for k in ("volume_relative", "load_relative",
                    "force_relative", "moment_relative", "weak_free_relative", "reaction_replay_relative",
                    "energy_relative", "stress_replay_relative")))
                results.append(SurrogateGateResult("native_reference.civil_building_box_ledger",
                    residual <= 1e-6, residual, 1e-6,
                    "Native solid force/moment/energy and material replay, not learned certification.").to_dict())
        if case_name == "civil_round_ac_conductor":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_round_ac_conductor")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("current_relative",.02),("joule_constitutive_relative",.05),("negative_joule_relative",.001)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_ac_conductor."+key,val<=limit,val,limit,"Unmodified learned RMS total current and constitutive Joule loss on the annular grid.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_ac_conductor",None,detail="Missing hash-verified native complex electromagnetic fields.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native AC conductor evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("total_current_relative","local_maxwell_relative","ampere_surface_relative","constitutive_relative","joule_archive_relative","derivative_archive_relative","magnetic_archive_relative","complex_power_relative","analytic_current_relative_l2","analytic_impedance_relative"):
                    val=float(diag[key])
                    limit=.01 if key.startswith("analytic_") else 1e-8
                    results.append(SurrogateGateResult("native_reference.civil_ac_conductor."+key,val<=limit,val,limit,"Native radial Maxwell/Ampere, real/complex power and independent Bessel analytical comparison.").to_dict())
        if case_name == "synthetic_passive_tracer_sheet":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"synthetic_passive_tracer_sheet")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("range_excess_scaled",.01),("startup_monotone_excess_scaled",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("passive_tracer."+key,val<=limit,val,limit,"Unmodified learned synthetic passive tracer range and constant-inlet startup order.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.passive_tracer",None,detail="Missing hash-verified native tracer inventory/flux time history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native synthetic tracer evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_inventory_relative","global_inventory_relative","flux_archive_relative","initial_max_scaled","range_excess_scaled","impermeable_flux_relative"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.passive_tracer."+key,val<=1e-8,val,1e-8,"Native synthetic tracer inventory, face flux and mathematical bounds.").to_dict())
        if case_name == "civil_electric_furnace_shell":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_electric_furnace_shell")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("below_ambient_k",.01),("inventory_excess_relative",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_furnace_shell."+key,val<=limit,val,limit,"Unmodified learned solid temperatures and independent supplied-energy upper bound.").to_dict())
            results.append(SurrogateGateResult("civil_furnace_shell.learned_full_history",None,detail="Only three scalar snapshots predicted; full transient/surface flux balance not verified.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_furnace_shell",None,detail="Missing hash-verified native solid shell thermal history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native electric furnace evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_energy_relative","global_energy_relative","radiant_node_balance_relative","surface_physics_relative","volume_relative","initial_max_error_k"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_furnace_shell."+key,val<=1e-6,val,1e-6,"Actual solid mesh, transient conduction, nonlinear surfaces and electric power exchange balance.").to_dict())
        if case_name == "civil_room_acoustic_pressure":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_room_acoustic_pressure")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("local_helmholtz_relative",.05),("global_flux_relative",.02),("complex_identity_relative",.05),("passive_power_relative",.05),("pressure_scope_excess_pa",0.)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_room_acoustics."+key,val<=limit,val,limit,"Unmodified learned complex RMS pressure, harmonic flux and passive loss identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_room_acoustics",None,detail="Missing hash-verified native harmonic room data.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native room acoustic evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_helmholtz_relative","global_flux_relative","complex_identity_relative","passive_power_relative","face_archive_relative","negative_dissipation_w","pressure_scope_excess_pa"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_room_acoustics."+key,val<=1e-8,val,1e-8,"Native scalar Helmholtz complex balance and passive bulk/wall dissipation.").to_dict())
        if case_name == "civil_enclosure_exchange":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_enclosure_exchange")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            val=float(d["temperature_below_supply_k"])
            results.append(SurrogateGateResult("civil_enclosure.temperature_below_supply_k",val<=.01,val,.01,"Unmodified predicted positive thermal rise in prescribed heating analogue.").to_dict())
            results.append(SurrogateGateResult("civil_enclosure.learned_face_balance",None,detail="Cell-centred model lacks actual pressure-corrected face phi; native learned mass, momentum and energy balance not verified.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_enclosure",None,detail="Missing hash-verified native enclosure CFD.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native enclosure CFD evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_mass_relative","global_mass_relative","inlet_flow_relative","blocked_wall_flux_relative","local_energy_relative","global_energy_relative","volume_relative","prescribed_heat_relative","temperature_below_supply_k"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_enclosure."+key,val<=1e-6,val,1e-6,"Actual native mesh, flux, independently reconstructed thermal/volume balance and prescribed heat.").to_dict())
        if case_name == "civil_rack_room_openfoam":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_rack_room_openfoam")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            val=float(d["temperature_range_excess_scaled"])
            results.append(SurrogateGateResult("rack_room.temperature_range_excess_scaled",val<=.01,val,.01,"Unmodified learned temperature maximum principle in fixed-temperature laminar analogue.").to_dict())
            results.append(SurrogateGateResult("rack_room.learned_face_balance",None,detail="Cell-centred surrogate lacks pressure-corrected native face flux; learned momentum/mass/energy closure not verified.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.rack_room",None,detail="Missing hash-verified native OpenFOAM field and mesh evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native OpenFOAM evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_mass_relative","global_mass_relative","inlet_flow_relative","blocked_wall_flux_relative","local_energy_relative","global_energy_relative","volume_relative","temperature_excess_k"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.rack_room."+key,val<=1e-6,val,1e-6,"Native OpenFOAM mesh, phi and independent orthogonal thermal face balance, physical range and inlet flow.").to_dict())
        if case_name == "heterogeneous_darcy3d":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"heterogeneous_darcy3d")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("local_mass_relative",.05),("global_mass_relative",.02),("pressure_work_relative",.05),("pressure_range_excess_scaled",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("darcy3d."+key,val<=limit,val,limit,"Unmodified learned pressure reconstructed face flux, mass and pressure-work equilibrium.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.darcy3d",None,detail="Missing hash-verified native pressure, permeability and flux.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Darcy evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_mass_relative","global_mass_relative","pressure_work_relative","lateral_flux_relative","flux_archive_relative","pressure_range_excess_scaled"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.darcy3d."+key,val<=1e-8,val,1e-8,"Reconstructed native mesh/material/flux and mass/pressure work.").to_dict())
        if case_name == "abstract_three_body_equilibrium":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_three_body_equilibrium")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("initial_relative",.05),("jacobi_drift_scaled",.05),("local_displacement_excess",0.)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_equilibrium."+key,val<=limit,val,limit,"Dimensionless initial state and Jacobi invariant, local academic exercise only.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_equilibrium",None,detail="Missing hash-verified academic native time series.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native academic evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("initial_relative",1e-8),("midpoint_residual_scaled",1e-8),("jacobi_archive_error",1e-8),("jacobi_drift_scaled",.001),("reference_relative_l2",.02)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_equilibrium."+key,val<=limit,val,limit,"Native time-integration and independent DOP853 and Jacobi verification.").to_dict())
        if case_name == "transient_beta_plane_gyre":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"transient_beta_plane_gyre")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("wall_psi_scaled",.005),("wall_normal_transport_scaled",.02),
                              ("shutdown_energy_decay_relative",.05),("shutdown_energy_growth_relative",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("transient_gyre."+key,val<=limit,val,limit,"Unmodified learned streamfunction wall/edge-normal transport and idealized unforced energy-decay check.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.transient_gyre_ledger",None,detail="Missing hash-verified native vorticity/transport time history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native gyre evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("boundary_psi_relative","native_field_replay_relative",
                    "transport_divergence_scaled","wall_normal_velocity_scaled","vorticity_equation_relative",
                    "circulation_step_relative","circulation_global_relative","energy_step_relative",
                    "energy_global_relative","beta_work_relative")))
                results.append(SurrogateGateResult("native_reference.transient_gyre_ledger",res<=1e-8,res,1e-8,"Native vorticity equation and dimensional energy/circulation transport replay.").to_dict())
        if case_name == "transient_rectangular_duct":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"transient_rectangular_duct")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("section_flux_relative",.05),("mirror_relative",.01),("axial_invariance_relative",.01),
                              ("shutdown_energy_growth_relative",.01),("negative_axial_relative",.001),("active_pressure_exact_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("transient_duct."+key,val<=limit,val,limit,"Raw learned axial snapshots, section/energy symmetry and independent developed active pressure; not full local PDE.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.transient_duct_ledger",None,detail="Missing hash-verified native transient face history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native transient duct evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("momentum_relative","continuity_max","wall_face_error","cell_replay_error",
                    "global_flux_relative","energy_step_relative","energy_global_relative")))
                results.append(SurrogateGateResult("native_reference.transient_duct_ledger",res<=1e-7,res,1e-7,"Independent native transient momentum, direct face continuity and dimensional kinetic/viscous work.").to_dict())
                exact=float(max(diag["exact_velocity_l2"],diag["exact_flow_l2"]))
                results.append(SurrogateGateResult("native_reference.transient_duct_fourier",exact<=.05,exact,.05,"Independent developed rectangular Fourier field and volume transient agreement.").to_dict())
                series=float(diag["exact_series_check"])
                results.append(SurrogateGateResult("native_reference.transient_duct_series",series<=.001,series,.001,"Independent higher Fourier truncation check.").to_dict())
        if case_name == "civil_car_scale_tunnel":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_car_scale_tunnel")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("section_flux_relative",.05),("lateral_symmetry_rms",.01),
                              ("speed_identity_m_s",.001*cfg.inlet_pressure_pa*cfg.tunnel_length_m/cfg.viscosity_pa_s)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_car_tunnel."+key,val<=limit,val,limit,"Learned cell-query section flux, lateral mirror, speed magnitude; not full local face or aerodynamic verification.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_car_tunnel_ledger",None,detail="Missing hash-verified stationary model native face evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native car scale tunnel evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("continuity_max","momentum_relative","wall_face_error","cell_velocity_replay","work_relative","global_flux_relative")))
                results.append(SurrogateGateResult("native_reference.civil_car_tunnel_ledger",res<=1e-7,res,1e-7,"Native staggered continuity, pressure-work and wall replay; no high-Re equivalence.").to_dict())
                part=min(diag["body_voxels"],diag["cabin_voxels"],*diag["wheel_voxels"])
                results.append(SurrogateGateResult("native_reference.civil_car_model_parts",part>=1,float(part),1.,"Each declared body/cabin/wheel part occupies at least one native cell; not local geometric convergence.").to_dict())
        if case_name == "classroom_dielectric_differential":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"classroom_dielectric_differential")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("local_flux_relative",.05),("global_flux_relative",.02),("quadratic_identity_relative",.05),("voltage_range_excess_scaled",.01),("analytic_interface_link_flux_relative_l2",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("classroom_differential."+key,val<=limit,val,limit,"Unmodified learned cell potential, normalized scalar differential/interface flux and quadratic identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.classroom_differential",None,detail="Missing hash-verified native unfitted differential layer data.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native differential dielectric evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_flux_relative","global_flux_relative","side_flux_relative","quadratic_identity_relative","voltage_range_excess_scaled","flux_archive_relative","analytic_potential_relative_l2","analytic_interface_link_flux_relative_l2"):
                    val=float(diag[key])
                    limit=.05 if key.startswith("analytic_") else 1e-8
                    results.append(SurrogateGateResult("native_reference.classroom_differential."+key,val<=limit,val,limit,"Native normalized static scalar differential balance, exact material series resistance and independent analytic potential/interface comparison.").to_dict())
        if case_name == "civil_circular_pipe_openfoam":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_circular_pipe_openfoam")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_circular_pipe",None,detail="Missing hash-verified native O-grid fields and PISO flux.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native circular pipe evidence hash mismatch: {label}")
                d=mod.predicted_ledger(cfg,native_field_path,query,predicted)
                for key,limit in (("section_flow_relative",.05),("bulk_section_flow_relative",.05),("section_flow_variation_relative",.05),("pressure_gradient_relative",.10),("transverse_velocity_relative",.05)):
                    val=float(d[key])
                    results.append(SurrogateGateResult("civil_circular_pipe."+key,val<=limit,val,limit,"Unmodified learned cell centres, section-integrated flow estimate and independent Hagen-Poiseuille pressure slope/transverse velocity; not predicted PISO face flux or wall BC.").to_dict())
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("local_mass_relative",1e-6),("global_mass_relative",1e-8),("wall_flux_relative",1e-8),("inlet_bc_relative",1e-10),("wall_bc_relative",1e-12),("outlet_pressure_relative",1e-12),("inlet_outlet_relative",1e-8),("outlet_analytic_Q_relative",.05),("velocity_exact_relative_l2",.10),("pressure_gradient_relative",.15),("pressure_exact_relative_l2",.15)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_circular_pipe."+key,val<=limit,val,limit,"Native actual PISO face mass conservation, prescribed inlet/outlet/wall and independent analytic laminar circular-pipe comparisons.").to_dict())
        if case_name == "civil_cavity_openfoam":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_cavity_openfoam")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("spanwise_symmetry_relative",.05),("volume_mean_velocity_relative",.02),("pressure_gauge_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_cavity_openfoam."+key,val<=limit,val,limit,"Unmodified learned cell centres, independent spanwise symmetry, volume mean velocity and pressure gauge. No predicted face flux/wall data.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_cavity_openfoam",None,detail="Missing hash-verified native cavity mesh and pressure-corrected face flux.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native cavity evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("local_mass_relative",1e-7),("global_mass_relative",1e-10),("wall_flux_relative",1e-10),("spanwise_symmetry_relative",1e-6),("volume_mean_velocity_relative",.02),("lid_bc_relative",1e-12),("wall_bc_relative",1e-12),("volume_relative",1e-10)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_cavity_openfoam."+key,val<=limit,val,limit,"Actual native PISO face flux balance, no leakage, spanwise symmetry and wall velocity.").to_dict())
        if case_name == "abstract_bistable_diffusion":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_bistable_diffusion")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("bound_violation",.01),("reflection_relative",.05),("energy_increase_relative",.01),("source_change_excess",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("abstract_bistable_diffusion."+key,val<=limit,val,limit,"Unmodified abstract scalar snapshots; boundedness, symmetry, energy dissipation and maximum possible source change. Full time residual not implied.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_bistable_diffusion",None,detail="Missing hash-verified abstract scalar full history and source ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native abstract scalar evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("local_update_max",1e-12),("reaction_archive_relative",1e-10),("global_source_balance_relative",1e-10),("wall_flux_max",1e-12),("bound_violation",1e-12),("energy_increase_relative",1e-10)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_bistable_diffusion."+key,val<=limit,val,limit,"Native full scalar time history, reaction-source balance, zero flux, bounds and energy.").to_dict())
        if case_name == "civil_lining_thermal_bridges":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_lining_thermal_bridges")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_flux_relative",.05),("global_flux_relative",.05),("energy_identity_relative",.05),("bounds_error",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_lining_thermal_bridges."+key,val<=limit,val,limit,"Unmodified learned cell values; conservative flux/energy reconstructed conditional on specified boundary data, not independently learned boundary traces.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_lining_thermal_bridges",None,detail="Missing hash-verified lining material/face flux and cell field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native lining evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_lining_thermal_bridges."+key,val<=limit,val,limit,"Native heterogeneous lining FV, material face flux, conservation and steady dissipation.").to_dict())
        if case_name == "academic_annular_harmonic":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_annular_harmonic")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_flux_relative",.05),("global_flux_relative",.05),("energy_identity_relative",.05),("mean_flux_relative",.05),("bounds_error",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_annular_harmonic."+key,val<=limit,val,limit,"Unmodified learned cell values; conservative flux/energy reconstructed conditional on specified boundary data, not independently learned boundary traces.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_annular_harmonic",None,detail="Missing hash-verified abstract annulus scalar face flux and cell field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native annular evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_annular_harmonic."+key,val<=limit,val,limit,"Native abstract annular scalar FV; independent analytic separation, flux and energy identity.").to_dict())
        if case_name == "academic_disk_radial":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_disk_radial")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_balance_relative",.05),("total_balance_relative",.05),("inner_boundary_relative",.05),("thermal_identity_relative",.05),("negativity_relative",.01),("luminosity_relative",.05)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_disk_radial."+key,val<=limit,val,limit,"Unmodified learned radial nodal fields: transformed source balance, actual inner node, thermal identity, positivity and integrated luminosity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_disk_radial",None,detail="Missing hash-verified radial source balance and nodal fields.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native radial evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_disk_radial."+key,val<=limit,val,limit,"Native normalized radial midpoint source quadrature, independent analytic profile and luminosity; no physical calibration.").to_dict())
        if case_name == "academic_riemann_conservation":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_riemann_conservation")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("mass_balance",.05),("momentum_balance",.05),("energy_balance",.05),("positivity_violation",0.),("nonpositive_fraction",0.)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_riemann_conservation."+key,val<=limit,val,limit,"Unmodified learned final mathematical profile; integrated conservation conditional on prescribed pre-interaction boundary states and positivity. No learned time-history claim.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_riemann_conservation",None,detail="Missing hash-verified mathematical conserved history and boundary increments.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native mathematical Riemann evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_riemann_conservation."+key,val<=limit,val,limit,"Native bounded mathematical FV reference; independent exact Riemann profile, full step-wise conservation and positivity.").to_dict())
        if case_name == "civil_solid_heat_opening":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_solid_heat_opening")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_balance_relative",.05),("global_balance_relative",.05),("energy_identity_relative",.05),("negativity_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_solid_heat_opening."+key,val<=limit,val,limit,"Unmodified learned solid cell temperature-rise values; conservative face heat reconstruction conditional on prescribed source/material/BCs, not learned boundary traces.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_solid_heat_opening",None,detail="Missing hash-verified solid material geometry/source/face flux and cell field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native solid conduction evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_solid_heat_opening."+key,val<=limit,val,limit,"Native 3D active hexahedra, exact source/volume, heat balance and dissipation.").to_dict())
        if case_name == "civil_water_pipe_elastic_ring":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_water_pipe_elastic_ring")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("weak_balance_relative",.05),("constraint_relative",.05),("reaction_relative",.05),("energy_identity_relative",.05),("stress_relative_l2",.1)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_water_pipe_elastic_ring."+key,val<=limit,val,limit,"Unmodified learned low-service civil water plumbing nodal displacement, weak force, constraints, energy and independently derived stress; no rating or operational validation.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_water_pipe_elastic_ring",None,detail="Missing hash-verified civil low-service elastic ring mesh/load/nodal field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native civil water ring evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_water_pipe_elastic_ring."+key,val<=limit,val,limit,"Native civilian low-service Q4 stress/displacement reference, analytic elastic check and force/energy ledger.").to_dict())
        if case_name == "civil_solid_necked_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_solid_necked_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("free_weak_relative",.05),("axial_force_relative",.05),("energy_relative",.05),("constraint_relative",.05),("max_strain",.005)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_solid_necked_coupon."+key,val<=limit,val,limit,"Unmodified learned solid coupon meridian displacement; weak force, constraints, energy and small-strain check, no rating or proprietary validation.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_solid_necked_coupon",None,detail="Missing hash-verified solid tensile material coupon mesh/load/nodal field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native civil coupon evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in ([(key,1e-8) for key in mod.KEYS]+[("max_strain",.005)]):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_solid_necked_coupon."+key,val<=limit,val,limit,"Native civilian axisymmetric Q4 force/energy and constitutive checks; smooth axial traction analytic control.").to_dict())
        if case_name == "civil_stepped_transient_solid":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_stepped_transient_solid")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_energy_relative",.05),("global_energy_relative",.05),("negativity_relative",.01),("peak_order_relative",.01),("integral_bound_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_stepped_transient_solid."+key,val<=limit,val,limit,"Unmodified learned final, peak and cumulative temperature integral; actual integrated linear heat flux and stored change reconstructed with prescribed source/BCs. No learned time trajectory.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_stepped_transient_solid",None,detail="Missing hash-verified transient solid history, source schedule, cell fields and boundary flux.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native transient solid evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_stepped_transient_solid."+key,val<=limit,val,limit,"Native 3D transient active-cell FV; full step and integrated energy, ordered peak and nonnegativity.").to_dict())
        if case_name == "academic_wave_calibration_box":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_wave_calibration_box")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("energy_relative",.05),("boundary_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_wave_calibration_box."+key,val<=limit,val,limit,"Unmodified learned final scalar and staggered velocity; discrete half-step energy and boundary traces reconstructed, no learned full trajectory or physical acoustic quantities.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_wave_calibration_box",None,detail="Missing hash-verified mathematical scalar wave node history and energy.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native mathematical wave evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_wave_calibration_box."+key,val<=limit,val,limit,"Native mathematical scalar 3D leapfrog, independent continuum/semidiscrete modes, exact Dirichlet and discrete energy.").to_dict())
        if case_name == "civil_warm_water_storage":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_warm_water_storage")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_energy_relative",.05),("global_energy_relative",.05),("water_energy_relative",.05),("insulation_energy_relative",.05),("bounds_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_warm_water_storage."+key,val<=limit,val,limit,"Unmodified learned water-bin and insulation-cell final/cumulative thermal fields; integrated heat ledger reconstructed, no learned fluid dynamics/history or pressure.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_warm_water_storage",None,detail="Missing hash-verified water storage thermal native histories and boundary flux.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native water storage evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_warm_water_storage."+key,val<=limit,val,limit,"Native axisymmetric insulation and radially lumped water bins; actual per-step and integrated component heat balance.").to_dict())
        if case_name == "civil_profiled_lining_thermal":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_profiled_lining_thermal")
            diag=mod.predicted_ledger(record["geometry"],record["operating"],predicted)
            for key,limit in (("energy_relative",.05),("negative_rise_k",.5),("upper_excess_k",.5)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_profiled_lining_thermal."+key,val<=limit,val,limit,"Unmodified final and BE-step mean temperature rise, independent global sensible energy and prescribed film flux integral. No learned full history.").to_dict())
            results.append(SurrogateGateResult("civil_profiled_lining_thermal.learned_step_residual",None,detail="Only final and step-mean temperatures predicted; no complete learned history.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_profiled_lining_thermal",None,detail="Missing hash-verified native thermal history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native civil lining evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_profiled_lining_thermal."+key,val<=limit,val,limit,"Actual native Q1 heat inventory and boundary film flux, weak residual and physical range.").to_dict())
        if case_name == "civil_profiled_plasticity":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_profiled_plasticity")
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_profiled_plasticity",None,detail="Missing hash-verified native integration-point material history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native civil coupon evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_profiled_plasticity."+key,val<=limit,val,limit,"Independent native force/constitutive/load history, not predicted full-field mechanics.").to_dict())
            val=float(max(0.,-predicted[:,names.index("equivalent_plastic_strain")].min()))
            results.append(SurrogateGateResult("civil_profiled_plasticity.nonnegative_peeq",val==0.,val,0.,"Unmodified final cell-mean equivalent plastic strain must be nonnegative.").to_dict())
            for key in ("learned_force_balance","learned_constitutive_history","learned_work_balance"):
                results.append(SurrogateGateResult("civil_profiled_plasticity."+key,None,detail="Final cell-mean axial displacement and PEEQ cannot reconstruct full stress, displacement or load history.").to_dict())
        if case_name == "civil_drill_joint_static":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_drill_joint_static")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("free_weak_relative",.05),("axial_force_relative",.05),("energy_relative",.05),("constraint_relative",.05),("stress_consistency_relative",.1),("max_strain",.005)):
                val=float(diag[key])
                results.append(SurrogateGateResult("civil_drill_joint_static."+key,val<=limit,val,limit,"Unmodified learned civil static meridian displacements and recovered axial stress; weak force, boundary support, energy and stress consistency, no rating.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_drill_joint_static",None,detail="Missing hash-verified civil static component mesh/load/strain and stress fields.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native civil component evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_drill_joint_static."+key,val<=limit,val,limit,"Independent native axisymmetric Q4 force, energy, constitutive and geometry checks.").to_dict())
        if case_name == "cornerpoint_waterflood_balance":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"cornerpoint_waterflood_balance")
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(record["geometry"],record["operating"],query,predicted)
            for key,limit in (("saturation_violation",.01),("pressure_table_violation_pa",0.),("water_increase_limit_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("cornerpoint_waterflood_balance."+key,val<=limit,val,limit,"Learned final fields only; physical saturation, PVT table envelope and scheduled-injection necessary bound.").to_dict())
            results.append(SurrogateGateResult("cornerpoint_waterflood_balance.learned_full_phase_balance",None,detail="Final pressure and saturation only; independent predicted cumulative well/face fluxes and transient states absent. No learned mass closure claim.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.cornerpoint_waterflood_balance",None,detail="Missing native OPM restart/summary pore-volume carrier ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native OPM evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.cornerpoint_waterflood_balance."+key,val<=limit,val,limit,"Actual native OPM restart/INIT/summary files and independent rigid carrier storage/well volume replay.").to_dict())
        if case_name == "countercurrent_axisymmetric_cht":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"countercurrent_axisymmetric_cht")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_energy_relative",.05),("global_energy_relative",.05),("regional_energy_relative",.05),("temperature_bound_k",.5)):
                val=float(diag[key])
                results.append(SurrogateGateResult("countercurrent_axisymmetric_cht."+key,val<=limit,val,limit,"Unmodified learned consecutive thermal snapshots; reconstructed native face fluxes and storage conditional on given BCs, not independently learned full history.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.countercurrent_axisymmetric_cht",None,detail="Missing hash-verified native CHT thermal history and face fluxes.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native CHT evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in mod.LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.countercurrent_axisymmetric_cht."+key,val<=limit,val,limit,"Actual native annular CHT FV and independent replay of physical face heat fluxes, region energy and total storage.").to_dict())
        if case_name == "academic_poisson_mixed":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_poisson_mixed")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("local_flux_relative",.05),("global_flux_relative",.05),("energy_identity_relative",.05)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_poisson_mixed."+key,val<=limit,val,limit,"Unmodified learned cell values; conservative flux/energy reconstructed conditional on specified boundary data, not independently learned boundary traces.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_poisson_mixed",None,detail="Missing hash-verified mathematical Poisson source/face flux and cell field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Poisson evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("analytic_relative_l2",.005),("source_integral_relative",1e-6),("local_flux_relative",1e-10),("global_flux_relative",1e-10),("energy_identity_relative",1e-10),("prescribed_neumann_error",1e-12)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_poisson_mixed."+key,val<=limit,val,limit,"Native mixed-boundary FV, explicit negative Laplacian source, independent analytical integration, conservation and energy.").to_dict())
        if case_name == "academic_nfw_radial":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_nfw_radial")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("potential_sign_violation",.01),("mass_nonnegative_violation",.01),("mass_monotone_violation",.01),("potential_monotone_violation",.01),("gradient_mass_identity_relative",.05),("gradient_potential_relative",.05),("source_mass_relative",.05)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_nfw_radial."+key,val<=limit,val,limit,"Unmodified normalized radial learned fields; independent derivative, enclosed-source mass and monotonicity identities.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_nfw_radial",None,detail="Missing hash-verified radial shell source/Poisson flux and field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native NFW evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("potential_exact_relative_l2",1e-3),("central_potential_relative",1e-3),("mass_exact_relative_l2",1e-7),("gradient_exact_relative_l2",1e-7),("local_flux_relative",1e-10),("potential_flux_relative",1e-10),("energy_identity_relative",1e-10),("independent_total_mass_relative",1e-7)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_nfw_radial."+key,val<=limit,val,limit,"Native conservative radial FV with independent analytic potential, source integral and energy identity.").to_dict())
        if case_name == "academic_lane_emden":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_lane_emden")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("center_error",.01),("theta_bounds_violation",.01),("monotonic_theta_violation",.01),("integral_mass_relative",.05),("theta_integral_relative",.05),("mass_derivative_identity_relative",.05)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_lane_emden."+key,val<=limit,val,limit,"Unmodified dimensionless learned fields, independent integral identities and regular centre.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_lane_emden",None,detail="Missing hash-verified dimensionless radial state/nodes/derivatives.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Lane–Emden evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("adaptive_relative_l2",5e-5),("independent_mass_relative",5e-4),("independent_theta_relative",5e-4),("center_error",1e-12),("max_theta_increase",1e-12)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_lane_emden."+key,val<=limit,val,limit,"Native regular-centre RK4 with independent adaptive and integral checks.").to_dict())
        if case_name == "volterra_unit_exp":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"volterra_unit_exp")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("causal_integral_residual",.05),("initial_value_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_causal_volterra."+key,val<=limit,val,limit,"Unmodified learned scalar, causal prefix trapezoid residual and initial identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_causal_volterra",None,detail="Missing hash-verified causal prefix ledger/nodes/solution.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Volterra evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("native_residual_relative",1e-10),("prefix_ledger_relative",1e-10),("independent_simpson_relative",1e-4),("exact_relative_l2",1e-4),("initial_value_error",1e-10)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_causal_volterra."+key,val<=limit,val,limit,"Native causal march, independent prefix ledger, Simpson and exact delayed ramp solution.").to_dict())
        if case_name == "fredholm_unit_exp":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"fredholm_unit_exp")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("independent_integral_residual",.05),("constant_shift_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_constant_fredholm."+key,val<=limit,val,limit,"Unmodified learned scalar, independent Simpson quadrature and constant-shift identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_constant_fredholm",None,detail="Missing hash-verified Nyström matrix/nodes/solution.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Fredholm evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("discrete_residual_relative",1e-8),("continuous_residual_relative",1e-8),("exact_relative_l2",1e-8),("condition_formula_relative",1e-8),("continuous_condition",1e4),("discrete_condition",1e4)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_constant_fredholm."+key,val<=limit,val,limit,"Native linear Nyström solve, independent continuous quadrature and exact rank-one solution/condition.").to_dict())
        if case_name == "abstract_two_body_hamiltonian":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_two_body_hamiltonian")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("energy_relative",.05),("angular_relative",.05),("linear_momentum_max",.01),("barycenter_max",.01),("initial_relative",.05),("periodic_return_relative",.05),("noncoincident_violation",0.)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_two_body."+key,val<=limit,val,limit,"Unmodified learned isolated dimensionless mathematical states and invariants; no physical or operational application.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_two_body",None,detail="Missing hash-verified dimensionless mathematical histories.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native abstract two-mass evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("position_recurrence_max",1e-9),("velocity_recurrence_max",1e-9),("initial_max",1e-9),("angular_relative",1e-9),("linear_momentum_max",1e-9),("barycenter_max",1e-9),("energy_relative",.002),("position_relative_l2",.01),("velocity_relative_l2",.01),("cycle_position_return",.01),("cycle_velocity_return",.01)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_two_body."+key,val<=limit,val,limit,"Native isolated dimensionless Hamiltonian invariant, numerical recurrence and independent mathematical ellipse.").to_dict())
        if case_name == "log_fredholm_product_integration":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"log_fredholm_product_integration")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            d=mod.predicted_ledger(cfg,query,predicted)
            val=float(d["independent_log_residual"])
            results.append(SurrogateGateResult("academic_log_fredholm.independent_log_residual",val<=.05,val,.05,"Unmodified learned values, independently integrated logarithmic kernel with self-cell weighted quadrature.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_log_fredholm",None,detail="Missing hash-verified product-integration matrix and nodal field.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native logarithmic integral evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                limit=1e-8 if cfg.curvature==0 else 1e-3
                for key,tol in (("linear_system_relative",1e-8),("constant_moment_max",1e-8),("linear_moment_max",1e-8),("independent_source_max",1e-8),("exact_relative_l2",limit),("independent_residual_relative",limit),("condition",1e4)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_log_fredholm."+key,val<=tol,val,tol,"Native exact-cell singular product integration, independent adaptive residual and manufactured analytical field.").to_dict())
        if case_name == "fredholm_separable_exp":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"fredholm_separable_exp")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            diag=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("independent_integral_residual",.05),("left_source_relative",.01)):
                val=float(diag[key])
                results.append(SurrogateGateResult("academic_fredholm."+key,val<=limit,val,limit,"Unmodified learned scalar, independent Simpson quadrature and endpoint identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_fredholm",None,detail="Missing hash-verified Nyström matrix/nodes/solution.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Fredholm evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("discrete_residual_relative",1e-8),("continuous_residual_relative",1e-8),("exact_relative_l2",1e-8),("condition_formula_relative",1e-8),("continuous_condition",1e4),("discrete_condition",1e4)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_fredholm."+key,val<=limit,val,limit,"Native linear Nyström solve, independent continuous quadrature and exact rank-one solution/condition.").to_dict())
        if case_name == "academic_heston_pde":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_heston_pde")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            d=mod.predicted_ledger(cfg,query,predicted,target)
            for key,limit in (("lower_bound_violation",.002),("upper_bound_violation",.002),("time_order_violation",.002),("interior_l2",.1)):
                val=float(d[key])
                results.append(SurrogateGateResult("academic_heston."+key,val<=limit,val,limit,"Unmodified synthetic mathematical call snapshots, bounds, time ordering and interior error; no whole-PDE residual or investment claim.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_heston",None,detail="Missing hash-verified full mathematical PDE history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native academic Heston evidence hash mismatch: {label}")
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("weak_step_max",1e-8),("boundary_max",1e-8),("lower_bound_violation",.002),("upper_bound_violation",.002),("interior_l2",.05),("quadrature_difference",1e-5)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_heston."+key,val<=limit,val,limit,"Native CN mixed PDE recurrence, declared boundary and independent characteristic quadrature.").to_dict())
        if case_name == "civil_furnace_thermal_load":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_furnace_thermal_load")
            d=mod.predicted_ledger(predicted)
            for key,limit in (("peak_negative_k",1.),("final_above_peak_k",1.),("absolute_temperature_violation_k",0.)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_furnace_thermal."+key,val<=limit,val,limit,"Unmodified predicted peak/final deviation domain/order only; not full transient residual.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_furnace_thermal",None,detail="Missing hash-verified native transient thermal history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native furnace thermal evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("volume_flux_max","energy_relative","local_relative","stock_energy_relative"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_furnace_thermal."+key,val<=1e-7,val,1e-7,"Native transient and stock thermal energy closure, fixed circulation volume conservation.").to_dict())
        if case_name == "classroom_static_wire":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"classroom_static_wire")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("weak_relative",.05),("gauge_relative",.01),("negative_relative",.01),("weak_energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("classroom_static_wire."+key,val<=limit,val,limit,"Unmodified learned static scalar potential, weak equation, gauge and normalized identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.classroom_static_wire",None,detail="Missing hash-verified native scalar reference.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native classroom wire evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("weak_relative",1e-8),("gauge_max",1e-8),("global_ampere_reaction_relative",1e-8),("energy_relative",1e-8),("polygon_current_relative",.025),("continuous_l2",.05),("continuous_h1",.15),("core_circulation_relative",.15),("outer_circulation_relative",.15)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.classroom_static_wire."+key,val<=limit,val,limit,"Native scalar weak balance, independent Ampere field and direct polygon gradient circulation.").to_dict())
        if case_name == "low_voltage_layered_dielectric":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"low_voltage_layered_dielectric")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("weak_relative",.05),("boundary_relative",.01),("normal_flux_relative",.05),("lateral_flux_relative",.05),("range_relative",.01),("analytic_energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("classroom_dielectric."+key,val<=limit,val,limit,"Unmodified learned low-voltage nodal field; weak equation, boundary and normalized scalar flux/energy.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.classroom_dielectric",None,detail="Missing hash-verified fitted layer reference.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native classroom evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("weak_relative","boundary_relative","global_balance","energy_relative","mesh_area_relative","normal_flux_relative","lateral_flux_relative","analytic_energy_relative","continuous_l2","continuous_h1"):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.classroom_dielectric."+key,val<=1e-8,val,1e-8,"Fitted static scalar weak reference, independently compared to piecewise-linear exact limit.").to_dict())
        if case_name == "abstract_three_state_bilinear_exchange":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_three_state_bilinear_exchange")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("mass_abs_error",.02),("initial_abs_error",.02),("negative_violation",.001),("upper_violation",.001),("a_increase_violation",.001),("c_decrease_violation",.001),("integrated_identity_abs_error",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_bilinear_exchange."+key,val<=limit,val,limit,"Unmodified learned abstract mathematical states, total, bounds, monotonicity and independent integrated identities.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_bilinear_exchange",None,detail="Missing hash-verified abstract mathematical history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native mathematical exchange evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("mass_abs_error",1e-10),("initial_abs_error",1e-10),("negative_violation",1e-10),("upper_violation",1e-10),("a_increase_violation",1e-10),("c_decrease_violation",1e-10),("integrated_identity_abs_error",1e-5),("adaptive_relative_l2",1e-6),("log_identity_abs_error",1e-6)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_bilinear_exchange."+key,val<=limit,val,limit,"Native mathematical SSPRK3, independent DOP853 and conservation/integral identity.").to_dict())
        if case_name == "abstract_bounded_weak_parameter_integral":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_bounded_weak_parameter_integral")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("initial_abs_scaled",.01),("increment_negative_scaled",.001),("remainder_identity_scaled",.01),("remainder_lower_scaled",.001),("remainder_upper_scaled",.001),("independent_prefix_abs_scaled",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_bounded_integral."+key,val<=limit,val,limit,"Unmodified learned mathematical scalar integral and independent Taylor remainder bounds, no physical mapping.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_bounded_integral",None,detail="Missing hash-verified mathematical samples and cumulative quadrature.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native mathematical integral evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("initial_abs_scaled",1e-9),("increment_negative_scaled",1e-9),("remainder_identity_scaled",1e-9),("remainder_lower_scaled",1e-9),("remainder_upper_scaled",1e-9),("integral_relative_l2",1e-8),("independent_prefix_abs_scaled",1e-6)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_bounded_integral."+key,val<=limit,val,limit,"Native composite Simpson and independent analytic asinh/Taylor theorem.").to_dict())
        if case_name == "civil_static_annular_torsion":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_static_annular_torsion")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("free_residual_relative",.05),("force_relative",.05),("moment_relative",.05),("fixed_relative",.01),("energy_relative",.05),("twist_relative",.1)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_annular_torsion."+key,val<=limit,val,limit,"Unmodified learned static displacement, reconstructed Q1 equilibrium and elastic energy/twist.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_annular_torsion",None,detail="Missing hash-verified native annular mesh, strain/stress and reactions.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native annular torsion evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("free_residual_relative",1e-8),("force_relative",1e-8),("moment_relative",1e-8),("fixed_relative",1e-8),("energy_relative",1e-8),("applied_force_relative",1e-8),("applied_moment_relative",1e-8),("volume_relative",1e-8),("twist_relative",.06)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_annular_torsion."+key,val<=limit,val,limit,"Native mapped Q1, independent constitutive and circular Saint-Venant comparison.").to_dict())
        if case_name == "abstract_linear_reaction_diffusion":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_linear_reaction_diffusion")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("boundary_abs_error",.01),("negative_violation",.001),("maximum_principle_violation",.01),("mass_increase_relative",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_linear_decay."+key,val<=limit,val,limit,"Unmodified learned half/final scalar; boundary and bounds/mass monotonic, no full transient equation claim.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_linear_decay",None,detail="Missing hash-verified scalar history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native linear decay evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("balance_relative",1e-8),("local_equation_relative",1e-8),("boundary_abs_error",1e-8),("negative_violation",1e-8),("maximum_principle_violation",1e-8),("mass_increase_relative",1e-8),("continuum_relative_l2",.005),("semidiscrete_relative_l2",.0001)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_linear_decay."+key,val<=limit,val,limit,"Native conservative CN, independent continuum/semidiscrete modes and boundary outflow/sink balance.").to_dict())
        if case_name == "civil_thermoelastic_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_thermoelastic_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in tuple((key,.01 if "boundary" in key or "fixed" in key or "bound" in key else .05) for key in mod.KEYS):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_thermoelastic_coupon."+key,val<=limit,val,limit,"Unmodified learned temperature and displacement, reconstructed Q4 heat and thermoelastic balances.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_thermoelastic_coupon",None,detail="Missing hash-verified native mesh, displacement/strain/stress.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native thin coupon evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in (*mod.KEYS,"constitutive_relative","sigma_zz_relative"):
                    val=float(diag[key])
                    limit=1e-8
                    results.append(SurrogateGateResult("native_reference.civil_thermoelastic_coupon."+key,val<=limit,val,limit,"Native Q4 steady conduction, eigenstrain, force and energy balances.").to_dict())
        if case_name == "civil_grooved_annular_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_grooved_annular_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("free_weak_relative",.05),("axial_force_relative",.05),("constraint_relative",.01),("energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_grooved_annular_coupon."+key,val<=limit,val,limit,"Unmodified learned meridian displacement, reconstructed axisymmetric Q4 equilibrium and work.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_grooved_annular_coupon",None,detail="Missing hash-verified native mesh, displacement/strain/stress.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native thin coupon evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in mod.KEYS:
                    val=float(diag[key])
                    limit=1e-8
                    results.append(SurrogateGateResult("native_reference.civil_grooved_annular_coupon."+key,val<=limit,val,limit,"Native r-weighted Q4 and independent 3D constitutive law, volume, force and work.").to_dict())
        if case_name == "civil_full_ship_axial_refined":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"full_ship_refinement")
            results.append(SurrogateGateResult("civil_ship.learned_full_field_equilibrium",None,detail="Fixed sampled LPM queries are not a complete structural nodal field; no learned equilibrium or work claim.").to_dict())
            native_dir=out/"native"/label
            files=native_cases.get(label,{}).get("files",{})
            required=("native_fields.npz","geometry.npz","structural_regions.npz","ccx/job.dat")
            if any(k not in files or not (native_dir/k).is_file() for k in required):
                results.append(SurrogateGateResult("native_reference.civil_ship",None,detail="Missing complete hash-verified native mesh and structural fields.").to_dict())
            else:
                for k in required:
                    if _hash(_contained(out,native_dir/k))!=files[k]["sha256"]:
                        raise ValueError(f"Native civil ship evidence hash mismatch: {label}/{k}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_dir/"native_fields.npz",record["geometry"],record["operating"],query,target)
                for key,limit in mod.NATIVE_LIMITS.items():
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.civil_ship."+key,val<=limit,val,limit,"Actual native restrained hull and independent Gauss-point internal force/work and principal invariant.").to_dict())
        if case_name == "civil_biaxial_stress_invariant":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_biaxial_stress_invariant")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("free_relative",.05),("force_relative",.05),("moment_relative",.05),("support_reaction_relative",.05),("fixed_relative",.01),("energy_relative",.05),("learned_vm_relative",.10),("negative_vm_relative",.0)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_biaxial_stress_invariant."+key,val<=limit,val,limit,"Unmodified learned displacement and invariant, reconstructed Q4 equilibrium/work and independently derived von Mises.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_biaxial_stress_invariant",None,detail="Missing hash-verified native mesh, displacement/strain/stress.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native thin coupon evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in mod.KEYS:
                    val=float(diag[key])
                    limit=1e-8
                    results.append(SurrogateGateResult("native_reference.civil_biaxial_stress_invariant."+key,val<=limit,val,limit,"Native plane-stress Q4 and independent 3D constitutive and spectral stress invariant.").to_dict())
        if case_name == "civil_plane_stress_tapered_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_plane_stress_tapered_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("free_residual_relative",.05),("force_relative",.05),("moment_relative",.05),("fixed_relative",.01),("energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_plane_stress_coupon."+key,val<=limit,val,limit,"Unmodified learned in-plane displacement, reconstructed Q4 equilibrium and elastic work.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_plane_stress_coupon",None,detail="Missing hash-verified native mesh, displacement/strain/stress.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native thin coupon evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("free_residual_relative","force_relative","moment_relative","fixed_relative","energy_relative","applied_force_relative","applied_moment_relative","area_relative","sigma_zz_relative","constitutive_relative","epsilon_zz_relative"):
                    val=float(diag[key])
                    limit=1e-8
                    results.append(SurrogateGateResult("native_reference.civil_plane_stress_coupon."+key,val<=limit,val,limit,"Native plane-stress Q4 and independent 3D constitutive/out-of-plane strain, equilibrium/work.").to_dict())
        if case_name == "civil_plane_strain_hole":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_plane_strain_hole")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            d=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("free_residual_relative",.05),("force_relative",.05),("moment_relative",.05),("fixed_relative",.01),("energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_plane_strain_hole."+key,val<=limit,val,limit,"Unmodified learned in-plane displacement, mapped Q4 plane-strain weak residual, reactions and independent Lamé energy.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_plane_strain_hole",None,detail="Missing hash-verified native displacement/strain/stress/reaction.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native plane strain evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("free_residual_relative","force_relative","moment_relative","fixed_relative","energy_relative","applied_force_relative","applied_moment_relative","polygon_area_relative"):
                    val=float(diag[key])
                    limit=1e-7
                    results.append(SurrogateGateResult("native_reference.civil_plane_strain_hole."+key,val<=limit,val,limit,"Native mapped Q4 plane strain, independent constitutive stress including sigma_zz and force/energy ledger.").to_dict())
        if case_name == "civil_shelf_bracket":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_shelf_bracket")
            cfg=mod.config_for(record["geometry"],record["operating"])
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            d=mod.predicted_ledger(cfg,query,predicted)
            for key,limit in (("free_residual_relative",.05),("force_relative",.05),("moment_relative",.05),("fixed_relative",.01),("energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_shelf_bracket."+key,val<=limit,val,limit,"Unmodified learned 3D displacement, Q1 weak residual, reactions, strain energy.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_shelf_bracket",None,detail="Missing hash-verified native displacement/strain/stress/reaction.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native shelf bracket evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("free_residual_relative","force_relative","moment_relative","fixed_relative","energy_relative","applied_force_relative","applied_moment_relative","volume_relative"):
                    val=float(diag[key])
                    limit=1e-7
                    results.append(SurrogateGateResult("native_reference.civil_shelf_bracket."+key,val<=limit,val,limit,"Native Q1 FEA, independent constitutive stress and force/energy ledger.").to_dict())
        if case_name == "abstract_two_compartment_transfer":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_two_compartment_transfer")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("total_mass_abs_error",.02),("initial_abs_error",.02),("negative_violation",.001),("upper_violation",.001),("sink_decrease_violation",.001),("live_increase_violation",.001),("integrated_ode_max_abs_error",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_exchange."+key,val<=limit,val,limit,"Unmodified learned abstract mathematical transfer/sink; total, positivity, monotonic and independent integral identities.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_exchange",None,detail="Missing hash-verified mathematical history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native abstract exchange evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("total_mass_abs_error",1e-10),("initial_abs_error",1e-10),("negative_violation",1e-10),("upper_violation",1e-10),("sink_decrease_violation",1e-10),("live_increase_violation",1e-10),("integrated_ode_max_abs_error",1e-5),("matrix_exponential_relative_l2",1e-6)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.abstract_exchange."+key,val<=limit,val,limit,"Native mathematical exchange plus sink, independent exact matrix exponential and integrated ODE.").to_dict())
        if case_name == "civil_pcb_transient_sheet":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_pcb_transient_sheet")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("nonnegative_violation",.001),("peak_order_violation",.01),("storage_upper_violation",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_pcb_sheet."+key,val<=limit,val,limit,"Unmodified learned peak/switch/final temperature rises; bounds/storage upper bound only, not full history energy.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_pcb_sheet",None,detail="Missing hash-verified thermal cell and power histories.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native PCB sheet evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("local_energy_relative","global_energy_relative","source_fraction_relative","temperature_lower_violation"):
                    val=float(diag[key])
                    limit=1e-8
                    results.append(SurrogateGateResult("native_reference.civil_pcb_sheet."+key,val<=limit,val,limit,"Native conservative thickness-averaged sheet temperature and independent local/global film/storage/source balance.").to_dict())
        if case_name == "academic_periodic_taylor_green":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_periodic_taylor_green")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("divergence_relative",.05),("pressure_poisson_relative",.05),("mean_velocity_scaled",.01),("pressure_gauge_scaled",.01),("velocity_relative_l2",.1),("pressure_relative_l2",.1)):
                val=float(d[key])
                results.append(SurrogateGateResult("academic_periodic_vortex."+key,val<=limit,val,limit,"Unmodified final learned periodic velocity/pressure; divergence and discrete pressure consistency, no learned time history.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_periodic_vortex",None,detail="Missing hash-verified periodic vorticity history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native periodic vortex evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key,limit in (("divergence_relative",1e-8),("pressure_poisson_relative",1e-8),("circulation_scaled",1e-8),("enstrophy_increase_scaled",1e-8),("velocity_relative_l2",.015),("pressure_relative_l2",.04),("semidiscrete_relative_l2",1e-5),("trajectory_relative_l2",1e-5)):
                    val=float(diag[key])
                    results.append(SurrogateGateResult("native_reference.academic_periodic_vortex."+key,val<=limit,val,limit,"Native periodic history, independent analytic continuum and semidiscrete exponential.").to_dict())
        if case_name == "civil_phasefield_tensile_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_phasefield_tensile_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("elastic_residual_relative",.05),("force_relative",.05),("boundary_relative",.01),("phase_residual_relative",.05),("damage_bound_violation",.001)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_phasefield_coupon."+key,val<=limit,val,limit,"Unmodified learned final displacement/damage, instantaneous driving approximation only, no predicted history certification.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_phasefield_coupon",None,detail="Missing hash-verified native incremental fields.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native phase coupon evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("elastic_residual_relative","force_relative","boundary_relative","phase_residual_relative","elastic_energy_relative","damage_bound_violation","history_lower_violation","irreversibility_violation"):
                    val=float(diag[key])
                    limit=1e-6
                    results.append(SurrogateGateResult("native_reference.civil_phasefield_coupon."+key,val<=limit,val,limit,"Native incremental AT2 history and weak elasticity/phase equations; unnotched civil coupon.").to_dict())
        if case_name == "civil_static_elasticity_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_static_elasticity_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("free_residual_relative",.05),("force_relative",.05),("moment_relative",.05),("fixed_relative",.01),("energy_relative",.05),("mean_axial_stress_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_static_elasticity."+key,val<=limit,val,limit,"Unmodified learned 3D displacement, Q1 weak residual, reactions, strain energy.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_static_elasticity",None,detail="Missing hash-verified native displacement/strain/stress/reaction.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native elasticity evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("free_residual_relative","force_relative","moment_relative","fixed_relative","energy_relative","mean_axial_stress_relative"):
                    val=float(diag[key])
                    limit=1e-7
                    results.append(SurrogateGateResult("native_reference.civil_static_elasticity."+key,val<=limit,val,limit,"Native Q1 FEA, independent constitutive stress and force/energy ledger.").to_dict())
        if case_name == "academic_harmonic_rectangle":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"academic_harmonic_rectangle")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("boundary_relative",.01),("interior_residual_relative",.05),("green_relative",.05),("net_flux_relative",.05),("maximum_principle_violation",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("academic_harmonic."+key,val<=limit,val,limit,"Unmodified learned dimensionless harmonic nodal field; boundary, discrete flux and Green identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.academic_harmonic",None,detail="Missing hash-verified harmonic nodal archive.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native harmonic evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("boundary_relative","interior_residual_relative","green_relative","net_flux_relative","maximum_principle_violation","analytic_relative_l2","analytic_max_error"):
                    val=float(diag[key])
                    limit=.004 if key.startswith("analytic_") else 1e-8
                    results.append(SurrogateGateResult("native_reference.academic_harmonic."+key,val<=limit,val,limit,"Native harmonic grid, independent separated exact field, discrete Green/flux balance.").to_dict())
        if case_name == "abstract_weak_integral_elliptic":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_weak_integral_elliptic")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("weak_residual_relative",.05),("dirichlet_relative",.01),("weak_energy_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_weak_integral."+key,val<=limit,val,limit,"Unmodified learned abstract scalar Galerkin weak residual, boundary and energy identity.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_weak_integral",None,detail="Missing hash-verified abstract mesh/weak load and scalar.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native abstract integral evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                for key in ("weak_residual_relative","dirichlet_relative","weak_energy_relative","global_balance_relative","mesh_measure_relative","volume_load_archive_relative","natural_load_archive_relative","reaction_archive_relative","analytic_l2_relative","analytic_h1_seminorm_relative","analytic_net_dirichlet_flux_relative"):
                    val=float(diag[key])
                    limit=.1 if key.startswith("analytic_") else 1e-8
                    results.append(SurrogateGateResult("native_reference.abstract_weak_integral."+key,val<=limit,val,limit,"Abstract finite-element weak equation, independent continuous manufactured integral quadrature and boundary flux.").to_dict())
        if case_name == "abstract_rectangular_eigenvalues":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"abstract_rectangular_eigenvalues")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("fundamental_sign_scaled",.001),("fundamental_boundary_scaled",.02),
                              ("fundamental_norm_error",.05),("pair_density_negative_scaled",.001),
                              ("pair_boundary_scaled",.02),("pair_density_norm_error",.05),
                              ("eigenvalue_nonconstant_scaled",.02),("eigenvalue_negative_scaled",.0),
                              ("eigenvalue_order_scaled",.001),("fundamental_rayleigh_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("abstract_eigen."+key,val<=limit,val,limit,"Observed normalized mathematical eigenfield, boundary, pair density and approximate query-grid Rayleigh quotient.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.abstract_eigen_ledger",None,detail="Missing hash-verified numerical eigenpairs.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native abstract eigen evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("equation_relative","mass_orthogonality_max","rayleigh_relative","mesh_area_relative","fundamental_sign_violation")))
                results.append(SurrogateGateResult("native_reference.abstract_eigen_ledger",res<=1e-8,res,1e-8,"Actual generalized eigenvalue residual, mass orthogonality, Rayleigh and mesh measure.").to_dict())
                err=float(max(diag[k] for k in ("eigenvalue_max_relative","fundamental_continuous_l2","pair_density_continuous_l2","pair_principal_sin_angle")))
                results.append(SurrogateGateResult("native_reference.abstract_eigen_analytic",err<=.05,err,.05,"Independent analytic dimensionless eigenvalues, sine mode and pair-invariant density/subspace.").to_dict())
        if case_name == "visible_glass_microrod":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"visible_glass_microrod")
            d=mod.predicted_ledger(predicted)
            for key,limit in (("intensity_negative_scaled",.001),("intensity_complex_consistency_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("visible_glass."+key,val<=limit,val,limit,"Locked near-field normalized intensity and complex optical-field agreement; no full Maxwell residual.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.visible_glass_ledger",None,detail="Missing hash-verified native fitted complex optical fields.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native optical evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("weak_residual_relative","robin_imaginary_identity_relative","polygon_area_relative","analytical_truncation_relative")))
                results.append(SurrogateGateResult("native_reference.visible_glass_ledger",res<=1e-8,res,1e-8,"Native fitted complex FEM weak residual, imaginary identity and geometry.").to_dict())
                net=float(diag["total_boundary_net_flux_normalized"])
                results.append(SurrogateGateResult("native_reference.visible_glass_net_flux",net<=.02,net,.02,"Native lossless total optical contour flux normalized to incident reference.").to_dict())
                error=float(diag["near_field_complex_relative_l2"])
                results.append(SurrogateGateResult("native_reference.visible_glass_analytic",error<=.1,error,.1,"Independent near-field cylindrical transmission complex field discrepancy.").to_dict())
        if case_name == "server_multi_thermal":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"server_multi_thermal")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("negative_rise_scaled",.001),("switch_exceeds_peak_scaled",.01),
                              ("end_exceeds_peak_scaled",.01),("switch_energy_excess_scaled",.01),
                              ("end_energy_excess_scaled",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("server_multi."+key,val<=limit,val,limit,"Locked solid/air thermal bounds and stored-energy upper bounds, not full transient CFD or safety approval.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.server_multi_ledger",None,detail="Missing hash-verified native server cell histories and conductance topology.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native server thermal evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("mass_relative","global_flow_relative","local_energy_relative","global_energy_relative","step_energy_relative","volume_relative","source_relative")))
                results.append(SurrogateGateResult("native_reference.server_multi_ledger",res<=1e-8,res,1e-8,"Independent native face/coupling energy, lane volume conservation, finite volume and source closure.").to_dict())
        if case_name == "civil_rack_ventilation":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_rack_ventilation")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("pressure_mass_reconstructed_relative",.02),("pressure_return_flow_relative",.05),
                              ("pressure_negative_relative",.001),("velocity_pressure_disagreement_relative",.1),
                              ("negative_temperature_scaled",.001),("end_exceeds_peak_scaled",.01),
                              ("stored_energy_excess_scaled",.01)):
                val=float(d[key])
                results.append(SurrogateGateResult("rack_ventilation."+key,val<=limit,val,limit,"Locked fields compared to reduced resistance law and thermal bounds, not full NS or turbulence residual.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.rack_ventilation_ledger",None,detail="Missing hash-verified native reduced ventilation history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native rack ventilation evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("mass_relative","global_flow_relative","pressure_law_relative","work_relative","thermal_local_relative","thermal_energy_relative","thermal_step_relative","volume_relative")))
                results.append(SurrogateGateResult("native_reference.rack_ventilation_ledger",res<=1e-8,res,1e-8,"Native independently reconstructed reduced pressure law, mass/pressure work, thermal balances and volume closure.").to_dict())
        if case_name == "gray_angular_phonon_slab":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"gray_angular_phonon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("initial_temp_scaled",.05),("initial_flux_scaled",.05),
                              ("temperature_bound_scaled",.01),("flux_bound_scaled",.01),
                              ("temperature_antisym_scaled",.05),("flux_symmetry_scaled",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("gray_angular."+key,val<=limit,val,limit,"Observed locked macroscopic initial and moment bounds/symmetries; not angular transport PDE residual.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.gray_angular_ledger",None,detail="Missing hash-verified full angular histories and wall flux.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native gray angular evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("recurrence_relative","collision_relative","energy_step_relative","energy_global_relative","antisymmetry_relative","bound_violation_scaled")))
                results.append(SurrogateGateResult("native_reference.gray_angular_ledger",res<=1e-8,res,1e-8,"Native angular RTA zero collision moment, energy wall exchange, recurrence and bounds.").to_dict())
        if case_name == "cpu_package_cooldown":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"cpu_package_cooldown")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("negative_rise_scaled",.001),("end_exceeds_peak_scaled",.01),
                              ("final_excess_energy_scaled",.01),("final_negative_energy_scaled",.001)):
                val=float(d[key])
                results.append(SurrogateGateResult("cpu_cooldown."+key,val<=limit,val,limit,"Peak/end field consistency, nonnegative heating and final stored energy bound; not transient PDE residual.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.cpu_cooldown_ledger",None,detail="Missing hash-verified 3D solid temperature and face flux history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native CPU evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("local_residual_relative","energy_residual_relative","energy_step_relative","volume_relative")))
                results.append(SurrogateGateResult("native_reference.cpu_cooldown_ledger",res<=1e-8,res,1e-8,"Actual independently assembled local flux/energy, geometry and source closure.").to_dict())
        if case_name == "local_atmospheric_shallow_water":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"atmospheric_channel")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("initial_height_scaled",.05),("initial_velocity_scaled",.05),
                              ("mass_anomaly_scaled",.02),("height_nonpositive",0.),("energy_growth_scaled",.02)):
                val=float(d[key])
                results.append(SurrogateGateResult("local_atmosphere."+key,val<=limit,val,limit,"Locked block-averaged physical field consistency; no full PDE residual or forecast validation.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.local_atmosphere_ledger",None,detail="Missing hash-verified conserved substep history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native atmospheric evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("mass_relative","momentum_step_relative","recurrence_relative","wall_mass_flux_max")))
                results.append(SurrogateGateResult("native_reference.local_atmosphere_ledger",res<=1e-8,res,1e-8,"Native full-state finite-volume mass, wall flux, momentum impulse and recurrence.").to_dict())
                growth=float(diag["energy_growth_relative"])
                results.append(SurrogateGateResult("native_reference.local_atmosphere_energy_growth",growth<=.01,growth,.01,"Available energy growth screen, not exact inviscid energy conservation.").to_dict())
        if case_name == "burgers_fixed_wall_conservative":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"burgers_fixed_wall")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("boundary_relative",.02),("initial_relative",.05),("maximum_bound_relative",.01),
                              ("energy_growth_relative",.01),("odd_symmetry_relative",.05),("mass_symmetry_relative",.02)):
                val=float(d[key])
                results.append(SurrogateGateResult("burgers_fixed."+key,val<=limit,val,limit,"Observed locked raw fixed-endpoint field, initial condition, energy and symmetry; not full continuous residual.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.burgers_fixed_ledger",None,detail="Missing hash-verified native conservative substep history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native Burgers evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                res=float(max(diag[k] for k in ("time_axis_error","recurrence_max","mass_step_relative","mass_global_relative",
                    "energy_step_relative","energy_global_relative","energy_growth_relative","boundary_max","maximum_bound_violation","odd_symmetry_max")))
                results.append(SurrogateGateResult("native_reference.burgers_fixed_ledger",res<=1e-8,res,1e-8,"Independent native flux and discrete energy replay including RK defect.").to_dict())
                err=float(diag["exact_relative_l2"])
                results.append(SurrogateGateResult("native_reference.burgers_fixed_cole_hopf",err<=.05,err,.05,"Independent heat-kernel analytical field agreement on original fixed-wall family.").to_dict())
                quad=float(diag["cole_hopf_quadrature_relative"])
                results.append(SurrogateGateResult("native_reference.burgers_fixed_analytic_quadrature",quad<=1e-4,quad,1e-4,"Separate quadrature consistency study for independent Cole-Hopf integral.").to_dict())
        if case_name == "civil_agricultural_soil_bin":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_agricultural_soil_bin")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("pressure_negativity_relative",.001),("shear_cap_violation_relative",.001),
                              ("negative_shear_work_relative",.001),("resultant_replay_relative",.05),
                              ("resultant_constancy_relative",.05),("shaft_work_relative",.05)):
                val=float(d[key])
                results.append(SurrogateGateResult("civil_soil_bin."+key,val<=limit,val,limit,"Unmodified learned contact tractions and dimensional resultant/work replay; synthetic agricultural bin only.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_soil_bin_ledger",None,detail="Missing hash-verified native contact evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native soil-bin evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k]/1e-8 for k in ("power_relative","constitutive_relative","shear_displacement_replay_m",
                    "tangential_velocity_replay_m_s","local_replay_relative","global_replay_relative","pressure_negativity_pa",
                    "shear_cap_violation_pa","negative_shear_power_w")))
                results.append(SurrogateGateResult("native_reference.civil_soil_bin_ledger",residual<=1.,residual,1.,"Independent native constitutive/force/shaft-work and traction verification; no field calibration.").to_dict())
                err=float(max(diag["adaptive_force_scaled_l2"],diag["front_normal_analytic_relative"]))
                results.append(SurrogateGateResult("native_reference.civil_soil_bin_quadrature",err<=.02,err,.02,"Independent existing adaptive force integral and analytic n=1 front pressure integral.").to_dict())
        if case_name == "civil_stationary_flow_distributor":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_stationary_flow_distributor")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key,limit in (("section_flux_relative",.05),("speed_identity_m_s",.001*cfg.inlet_pressure_pa*cfg.length_m/cfg.viscosity_pa_s),
                              ("span_mirror_rms",.01)):
                value=float(d[key])
                results.append(SurrogateGateResult("stationary_distributor."+key,value<=limit,value,limit,"Raw learned cell-query section flux, velocity-vector norm and mirror replay. Not local PDE verification.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.stationary_distributor_ledger",None,detail="Missing hash-verified native face flux evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native distributor evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("continuity_max","momentum_relative","wall_face_error","cell_velocity_replay","work_relative","global_flux_relative")))
                results.append(SurrogateGateResult("native_reference.stationary_distributor_ledger",residual<=1e-7,residual,1e-7,"Independent native face continuity, momentum and pressure work; not surrogate local conservation.").to_dict())
        if case_name == "civil_porous_screen_bank":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_porous_screen_bank")
            cfg=mod.config_for(record["geometry"],record["operating"])
            d=mod.predicted_ledger(cfg,predicted)
            for key, limit in (("local_continuity_relative",.05),("global_continuity_relative",.05),("work_relative",.05),
                               ("velocity_consistency_relative",.10),("pressure_bound_violation_pa",.01*cfg.inlet_gauge_pa),
                               ("speed_identity_m_s",.00005)):
                value=float(d[key])
                results.append(SurrogateGateResult("porous_screen."+key,value<=limit,value,limit,"Unmodified locked cell predictions and independent Darcy face replay.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.porous_screen_ledger",None,detail="Missing hash-verified native porous flow evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native porous screen evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("local_continuity_relative","global_continuity_relative","darcy_face_relative","sealed_boundary_relative","work_relative","pressure_bound_violation_pa","cell_velocity_replay_m_s")))
                results.append(SurrogateGateResult("native_reference.porous_screen_ledger",residual<=1e-8,residual,1e-8,"Independent native pressure/mass/energy and material replay; stationary porous specimen only.").to_dict())
        if case_name == "civil_stationary_duct_coupon":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"stationary_duct_coupon")
            cfg=mod.config_for(record["geometry"],record["operating"])
            a,b,c,d=[names.index(k) for k in ("velocity_x_m_s","velocity_y_m_s","velocity_z_m_s","speed_m_s")]
            identity=float(np.max(abs(np.linalg.norm(predicted[:,[a,b,c]],axis=1)-predicted[:,d])))
            symmetry=mod.predicted_symmetry(cfg,predicted)
            pressure_gauge=float(abs(predicted[:,names.index("pressure_gauge_pa")].mean()))
            pscale=cfg.viscosity_pa_s*cfg.inlet_speed_m_s/cfg.length_m
            results.extend([
                SurrogateGateResult("stationary_duct.speed_identity",identity<=.05*cfg.inlet_speed_m_s,identity,.05*cfg.inlet_speed_m_s,"Raw predicted vector magnitude consistency.").to_dict(),
                SurrogateGateResult("stationary_duct.mirror_symmetry",symmetry<=.10,symmetry,.10,"Cell-query mirror symmetry for centred fixed rectangular coupon.").to_dict(),
                SurrogateGateResult("stationary_duct.pressure_gauge",pressure_gauge<=.05*pscale,pressure_gauge,.05*pscale,"Volume-mean zero pressure gauge, not absolute pressure.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.stationary_duct_ledger",None,detail="Missing hash-verified native 3D staggered flux evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native stationary duct evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("continuity_max","momentum_relative","discrete_energy_relative","boundary_face_error","cell_replay_error","pressure_gauge","flux_relative")))
                results.append(SurrogateGateResult("native_reference.stationary_duct_ledger",residual<=1e-7,residual,1e-7,"Independent local face flux and viscous work replay; not learned face continuity or experimental validation.").to_dict())
        if case_name == "civil_stationary_s809_low_re":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"stationary_wind_section_lab")
            a,b,c=[names.index(k) for k in ("velocity_x_m_s","velocity_y_m_s","speed_m_s")]
            identity=float(np.max(abs(np.hypot(predicted[:,a],predicted[:,b])-predicted[:,c])))
            results.append(SurrogateGateResult("stationary_s809.speed_identity",identity<=0.001,identity,0.001,
                "Speed magnitude agrees with velocity vector norm within 0.001 m/s.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.stationary_s809_ledger",None,
                    detail="Missing hash-verified native mixed FEM field evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native stationary S809 evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("momentum_relative","weak_divergence","boundary_velocity_error","energy_relative")))
                results.append(SurrogateGateResult("native_reference.stationary_s809_ledger",residual<=1e-7,residual,1e-7,
                    "Native low-Re momentum/weak continuity/energy and boundary replay, not high-Re or learned CFD verification.").to_dict())
                with np.load(native_field_path,allow_pickle=False) as native:
                    wall=native["wall_query_mask"]
                wall_speed=float(np.max(np.hypot(predicted[wall,a],predicted[wall,b])))
                results.append(SurrogateGateResult("stationary_s809.no_slip_wall",wall_speed<=0.001,wall_speed,0.001,
                    "Stationary specimen velocity should vanish within 0.001 m/s.").to_dict())
        if case_name == "civil_spm_servo_magnetic":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"servo_magnetic_refined")
            a,b,c,d,e=[names.index(k) for k in ("flux_x_t","flux_y_t","flux_magnitude_t","torque_nm","active_copper_loss_w")]
            identity=float(np.max(abs(np.hypot(predicted[:,a],predicted[:,b])-predicted[:,c])))
            copper=float(max(0.,-predicted[:,e].min()))
            scalar_t=float(np.ptp(predicted[:,d]))
            scalar_p=float(np.ptp(predicted[:,e]))
            results.extend([
                SurrogateGateResult("civil_servo.flux_vector_identity",identity<=0.02,identity,0.02,
                    "Flux magnitude must agree with computed vector norm within 0.02 T.").to_dict(),
                SurrogateGateResult("civil_servo.copper_loss_nonnegative",copper<=0.,copper,0.,
                    "Active-stack DC copper loss is nonnegative.").to_dict(),
                SurrogateGateResult("civil_servo.scalar_torque",scalar_t<=0.01,scalar_t,0.01,
                    "Torque is a global scalar and must be spatially constant (N m).").to_dict(),
                SurrogateGateResult("civil_servo.scalar_copper_loss",scalar_p<=0.01,scalar_p,0.01,
                    "Copper loss is a global scalar and must be spatially constant (W).").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_servo_ledger",None,
                    detail="Missing hash-verified native magnetic potential/flux/current evidence.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native servo evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag["weak_relative"]/1e-7,diag["energy_relative"]/1e-7,diag["normal_flux_jump_relative"]/1e-7,
                    diag["slot_current_error_a_turn"]/1e-7,diag["copper_loss_relative"]/1e-9))
                results.append(SurrogateGateResult("native_reference.civil_servo_ledger",residual<=1.,residual,1.,
                    "Independent native nonlinear weak/energy/divergence and slot current copper ledger; not learned electromagnetic verification.").to_dict())
        if case_name == "steel_footbridge_frame":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"footbridge_frame")
            cfg=mod.config_for(record["geometry"],record["operating"])
            a,b,c=[names.index(k) for k in ("downward_deflection_m","vertical_mode_amplitude","vertical_frequency_hz")]
            mode_bound=float(max(0.,-predicted[:,b].min(),predicted[:,b].max()-1.))
            freq_bound=float(max(0.,-predicted[:,c].min()))
            freq_const=float(np.ptp(predicted[:,c]))
            ns=cfg.bays*cfg.elements_per_bay
            supports=[0,ns,ns+1,2*ns+1]
            support=float(np.max(abs(predicted[supports,a])))
            mode_support=float(np.max(abs(predicted[supports,b])))
            results.extend([
                SurrogateGateResult("footbridge.normalized_mode_bounds",mode_bound<=0.,mode_bound,0.,
                    "Phase-invariant normalized vertical amplitude must lie in [0,1].").to_dict(),
                SurrogateGateResult("footbridge.positive_frequency",freq_bound<=0.,freq_bound,0.,
                    "Nonnegative elastic eigenfrequency.").to_dict(),
                SurrogateGateResult("footbridge.constant_frequency",freq_const<=0.01,freq_const,0.01,
                    "First vertical frequency is a single scalar (Hz), not local field.").to_dict(),
                SurrogateGateResult("footbridge.support_displacement",support<=1e-4,support,1e-4,
                    "Vertical displacement at four native support nodes within 0.1 mm.").to_dict(),
                SurrogateGateResult("footbridge.support_mode",mode_support<=0.01,mode_support,0.01,
                    "Normalized vertical mode must vanish at four supports within 0.01.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.footbridge_frame_ledger",None,
                    detail="Missing hash-verified native frame load/reaction/mode ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native footbridge evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag["force_relative"]/1e-8,diag["moment_relative"]/1e-8,diag["static_residual_relative"]/1e-8,
                    diag["energy_relative"]/1e-8,diag["modal_residual_relative"]/1e-6,diag["mass_orthogonality_error"]/1e-7))
                results.append(SurrogateGateResult("native_reference.footbridge_frame_ledger",residual<=1.,residual,1.,
                    "Native force/moment/energy/modal ledger against declared thresholds, not learned structural certification.").to_dict())
        if case_name == "plate_fin_heatsink_conjugate":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"plate_fin_conjugate")
            cfg=mod.config_for(record["geometry"],record["operating"])
            a,b,c,d=[names.index(k) for k in ("temperature_k","temperature_rise_k","axial_velocity_m_s","channel_pressure_drop_pa")]
            identity=float(np.max(abs(predicted[:,a]-cfg.air_inlet_k-predicted[:,b])))
            bounds=float(max(0.,cfg.air_inlet_k-predicted[:,a].min(),-predicted[:,c].min(),-predicted[:,d].min()))
            constant=float(np.ptp(predicted[:,d]))
            results.extend([
                SurrogateGateResult("plate_fin.temperature_identity",identity<=1.,identity,1.,
                    "Temperature minus inlet equals rise.").to_dict(),
                SurrogateGateResult("plate_fin.positive_thermal_flow_bounds",bounds<=0.,bounds,0.,
                    "Positive heat load, no sub-inlet temperatures, reverse velocity or negative loss.").to_dict(),
                SurrogateGateResult("plate_fin.scalar_channel_loss",constant<=0.01,constant,0.01,
                    "Scalar channel pressure loss must be spatially constant (Pa), not a local pressure field.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.plate_fin_ledger",None,
                    detail="Missing hash-verified native solid/air heat ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native plate-fin evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("thermal_global_relative","thermal_local_relative","momentum_relative","flow_relative")))
                results.append(SurrogateGateResult("native_reference.plate_fin_ledger",residual<=1e-8,residual,1e-8,
                    "Independent native conjugate heat and duct momentum/flow audit, not learned PDE verification.").to_dict())
                with np.load(native_field_path,allow_pickle=False) as native:
                    solid=native["solid"].ravel()
                solid_velocity=float(np.max(abs(predicted[solid,c])))
                results.append(SurrogateGateResult("plate_fin.zero_solid_velocity",solid_velocity<=0.01,solid_velocity,0.01,
                    "Solid cells should have zero axial fluid velocity (0.01 m/s numerical tolerance).").to_dict())
        if case_name == "civil_water_distribution_eps":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"water_district_eps")
            a,b,c=[names.index(k) for k in ("pressure_head_m","minimum_pressure_head_m","delivered_demand_fraction")]
            bounds=float(max(0.,-predicted[:,b].min(),-predicted[:,c].min(),predicted[:,c].max()-1.))
            envelope=float(max(0.,np.max(predicted[:,b]-predicted[:,a])))
            results.extend([
                SurrogateGateResult("civil_water_district.demand_fraction_and_pressure_bounds",bounds<=0.,bounds,0.,
                    "Minimum gauge pressure positive and delivered fraction between 0 and 1; not service certification.").to_dict(),
                SurrogateGateResult("civil_water_district.pressure_envelope",envelope<=0.,envelope,0.,
                    "Minimum pressure head <= final pressure head.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_water_district_ledger",None,
                    detail="Missing hash-verified native pressure, flow and tank-storage ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native water district evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag["max_node_mass_residual_m3_s"]/1e-8,diag["max_energy_residual_w"]/1e-4,
                    diag["max_pipe_head_residual_m"]/1e-6,diag["volume_residual_m3"]/1e-3))
                results.append(SurrogateGateResult("native_reference.civil_water_district_ledger",residual<=1.,residual,1.,
                    "Independent native hydraulic balance, scaled by declared mass/head/power/volume tolerances; not learned flow validation.").to_dict())
        if case_name == "steam_pipe_insulation_multilayer":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"steam_insulation_rz")
            cfg=mod.config_for(record["geometry"],record["operating"])
            a,b,c=[names.index(k) for k in ("temperature_k","temperature_rise_k","peak_temperature_k")]
            identity=float(np.max(abs(predicted[:,a]-cfg.initial_k-predicted[:,b])))
            envelope=float(max(0.,cfg.ambient_k-predicted[:,a].min(),predicted[:,c].max()-cfg.steam_k,np.max(predicted[:,a]-predicted[:,c])))
            results.extend([
                SurrogateGateResult("steam_insulation.temperature_identity",identity<=1.,identity,1.,
                    "Final temperature minus initial temperature must equal predicted rise.").to_dict(),
                SurrogateGateResult("steam_insulation.thermal_bounds",envelope<=0.,envelope,0.,
                    "Raw locked temperature within prescribed boundary envelope and final <= peak.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.steam_insulation_ledger",None,
                    detail="Missing hash-verified native multilayer heat ledger.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native insulation evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("max_global_energy_residual","max_local_energy_residual")))
                results.append(SurrogateGateResult("native_reference.steam_insulation_ledger",residual<=1e-7,residual,1e-7,
                    "Reassembled native cell and global heat balance; not a learned PDE validation.").to_dict())
        if case_name == "civil_pump_meridional_npsh":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"pump_meridional")
            cfg=mod.config_for(record["geometry"],record["operating"])
            from pinneapple_physics.closed_form.pump_npsh import iapws97_psat
            p,m=[names.index(k) for k in ("pressure_abs_pa","vapor_margin_pa")]
            pv=iapws97_psat(cfg.water_temp_c)
            mismatch=float(np.max(abs(predicted[:,p]-pv-predicted[:,m])))
            invalid=float(max(0.,-predicted[:,m].min(),pv-predicted[:,p].min()))
            results.extend([
                SurrogateGateResult("civil_pump.vapor_margin_identity",mismatch<=500.,mismatch,500.,
                    "Raw locked absolute pressure minus IAPWS vapor pressure equals reported margin.").to_dict(),
                SurrogateGateResult("civil_pump.single_phase_screen",invalid<=0.,invalid,0.,
                    "No below-vapor single-phase learned labels; not cavitation or NPSH3 qualification.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_pump_ledger",None,
                    detail="Missing hash-verified native mixed flux and pressure screen.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native pump evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("local_mass_relative","section_flux_relative","mixed_stationarity_relative","mechanical_head_identity_relative","section_head_identity_relative")))
                results.append(SurrogateGateResult("native_reference.civil_pump_ledger",residual<=1e-8,residual,1e-8,
                    "Native mixed meridional conservation and prescribed mechanical-head replay, not learned momentum verification.").to_dict())
        if case_name == "civil_water_main_transient":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"civil_water_hammer")
            cfg=mod.config_for(record["geometry"],record["operating"])
            i,lo,hi=[names.index(k) for k in ("pressure_abs_pa","minimum_pressure_abs_pa","maximum_pressure_abs_pa")]
            envelope=float(max(0.,np.max(predicted[:,lo]-predicted[:,i]),np.max(predicted[:,i]-predicted[:,hi])))
            invalid=float(max(0.,cfg.vapor_pa+cfg.pressure_margin_pa-predicted[:,lo].min()))
            results.extend([
                SurrogateGateResult("civil_water_main.pressure_envelope_order", envelope<=100.,envelope,100.,
                    "Raw locked minimum <= final <= maximum absolute pressure.").to_dict(),
                SurrogateGateResult("civil_water_main.single_liquid_lower_bound",invalid<=0.,invalid,0.,
                    "Surrogate lower pressure must remain in native single-liquid domain; not a pressure safety certification.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.civil_water_main_ledger",None,
                    detail="No hash-verified native transient histories.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native water-main evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("characteristic_relative","valve_relative","mass_relative","momentum_relative","global_acoustic_energy_relative")))
                results.append(SurrogateGateResult("native_reference.civil_water_main_ledger",residual<=1e-8,
                    residual,1e-8,"Independent native dimensional mass/momentum/perturbation acoustic energy replay; not learned PDE verification.").to_dict())
        if case_name == "shell_tube_cooler_baffled":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"shell_tube_baffled")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ti,si,pi=[names.index(v) for v in ("temperature_k","startup_temperature_k","path_pressure_loss_pa")]
            thermal=max(float(np.max(np.maximum(0.,cfg.cold_inlet_k-predicted[:,[ti,si]]))),
                        float(np.max(np.maximum(0.,predicted[:,[ti,si]]-cfg.hot_inlet_k))))
            pressure_neg=float(max(0.,-predicted[:,pi].min()))
            results.extend([
                SurrogateGateResult("baffled_shell_tube.passive_temperature_envelope",thermal<=.1,thermal,.1,
                    "Raw locked steady and startup temperatures bounded by inlets.").to_dict(),
                SurrogateGateResult("baffled_shell_tube.nonnegative_path_loss",pressure_neg<=1.,pressure_neg,1.,
                    "Cumulative correlation path loss, not local CFD pressure.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.baffled_shell_tube_energy",None,
                    detail="No hash-verified native thermal history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native shell-tube evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                diag=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                residual=float(max(diag[k] for k in ("local_energy_relative","global_energy_relative","steady_duty_relative","mass_relative","exchange_area_relative")))
                results.append(SurrogateGateResult("native_reference.baffled_shell_tube_energy",residual<=1e-9,
                    residual,1e-9,"Independent native graph energy, hydraulic correlation, flow and exchange-area evidence; not surrogate physics validation.").to_dict())
        if case_name == "binary_phase_heat_treatment_refined":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"phase_plate")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ti,pi,ai,bi,axi,bxi,li=[names.index(v) for v in ("temperature_k","peak_temperature_k","alpha_fraction","beta_fraction","alpha_b_mole_fraction","beta_b_mole_fraction","latent_inventory_density_j_m3")]
            def checks(v):
                closure=float(np.max(abs(v[:,ai]+v[:,bi]-1.)))
                mass=float(np.max(abs(v[:,ai]*v[:,axi]+v[:,bi]*v[:,bxi]-cfg.bulk_b_mole_fraction)))
                latent=float(np.max(abs(v[:,li]-cfg.latent_heat_j_m3*v[:,bi]))/max(cfg.latent_heat_j_m3,1.))
                peak=float(np.max(np.maximum(0.,v[:,ti]-v[:,pi]))/1000.)
                return closure,mass,latent,peak
            closure,mass,latent,peak=np.maximum(checks(predicted),checks(target)).tolist()
            results.extend([
                SurrogateGateResult("refined_phase.fraction_closure",closure<=.01,closure,.01,"Raw locked alpha+beta mole fraction.").to_dict(),
                SurrogateGateResult("refined_phase.component_closure",mass<=.01,mass,.01,"Raw locked binary component closure.").to_dict(),
                SurrogateGateResult("refined_phase.latent_inventory",latent<=.02,latent,.02,"Raw locked phenomenological latent enthalpy relation.").to_dict(),
                SurrogateGateResult("refined_phase.peak_temperature",peak<=.01,peak,.01,"Peak temperature not below final.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.refined_phase_energy",None,
                    detail="No hash-verified native coupled thermal/phase histories.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native refined phase evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                phase,kinetics,energy=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.refined_phase_component",phase<=1e-9,phase,1e-9,"Native constrained binary partition.").to_dict(),
                    SurrogateGateResult("native_reference.refined_phase_kinetics",kinetics<=1e-10,kinetics,1e-10,"Native coupled nonisothermal phase update recurrence.").to_dict(),
                    SurrogateGateResult("native_reference.refined_phase_energy",energy<=1e-9,energy,1e-9,"Native per-cell and global sensible/latent heat ledger.").to_dict()])
        if case_name == "binary_phase_heat_treatment":
            ai,bi,axi,bxi=[names.index(v) for v in phase_fraction_names]
            closure=float(max(np.max(abs(predicted[:,ai]+predicted[:,bi]-1)),
                              np.max(abs(target[:,ai]+target[:,bi]-1))))
            bulk=record["operating"]["bulk_b_mole_fraction"]
            mass=float(max(np.max(abs(predicted[:,ai]*predicted[:,axi]+predicted[:,bi]*predicted[:,bxi]-bulk)),
                            np.max(abs(target[:,ai]*target[:,axi]+target[:,bi]*target[:,bxi]-bulk))))
            results.extend([
                SurrogateGateResult("phase_fraction.closure",closure<=.01,closure,.01,"Raw locked alpha/beta sum.").to_dict(),
                SurrogateGateResult("binary_composition.mass_balance",mass<=.01,mass,.01,"Raw locked composition lever-rule closure.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.phase_ledger",None,
                    detail="No hash-verified native phase and thermal histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:raise ValueError("Native phase evidence hash mismatch")
                prefix=(__package__+".") if __package__ else ""
                audit=importlib.import_module(prefix+"phase_heat_treatment").audit_native
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                mm,hh,gg,kk=audit(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.solute_closure",mm<=1e-12,mm,1e-12,"Native-only local binary solute closure.").to_dict(),
                    SurrogateGateResult("native_reference.sensible_energy",hh<=1e-9,hh,1e-9,"Native-only sensible thermal inventory/film heat closure.").to_dict(),
                    SurrogateGateResult("native_reference.gibbs_excess",gg>=-1e-8,gg,-1e-8,"Native-only kinetic state Gibbs not below exact equilibrium convex hull; lower bound.").to_dict(),
                    SurrogateGateResult("native_reference.phase_kinetic_recurrence",kk<=1e-12,kk,1e-12,"Native-only local Arrhenius phase history recurrence.").to_dict()])
        if case_name == "metal_hatch_additive":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"hatch_additive")
            cfg=mod.config_for(record["geometry"],record["operating"])
            it,ip,ifrac,idur,ia,ic=[names.index(v) for v in ("temperature_k","peak_temperature_k","peak_liquid_fraction","liquid_time_s","activation_time_s","post_liquid_cooling_rate_k_s")]
            duration=cfg.layers*(cfg.tracks*cfg.length_m/cfg.scan_speed_m_s+(cfg.tracks-1)*cfg.turn_dwell_s+cfg.layer_dwell_s)+cfg.final_cool_s
            def hatch_bounds(v):
                temp=float(max(np.max(np.maximum(0.,cfg.ambient_k-v[:,it])),np.max(np.maximum(0.,v[:,it]-v[:,ip])),np.max(np.maximum(0.,v[:,ip]-cfg.max_temperature_k)))/cfg.max_temperature_k)
                phase=float(max(np.max(np.maximum(0.,-v[:,ifrac])),np.max(np.maximum(0.,v[:,ifrac]-1.)),np.max(np.abs(v[:,ifrac]-cfg.liquid(v[:,ip])))))
                timing=float(max(np.max(np.maximum(0.,-v[:,ia])),np.max(np.maximum(0.,-v[:,idur])),np.max(np.maximum(0.,v[:,ia]+v[:,idur]-duration)))/duration)
                cooling=float(np.max(np.maximum(0.,-v[:,ic]))/1e5)
                return temp,phase,timing,cooling
            temp,phase,timing,cooling=np.maximum(hatch_bounds(predicted),hatch_bounds(target)).tolist()
            results.extend([
                SurrogateGateResult("hatch.thermal_bounds",temp<=.01,temp,.01,"Raw locked final/peak temperature ordering and native envelope.").to_dict(),
                SurrogateGateResult("hatch.phase_consistency",phase<=.02,phase,.02,"Raw locked peak liquid fraction vs declared equilibrium mushy relation.").to_dict(),
                SurrogateGateResult("hatch.activation_time_bounds",timing<=.01,timing,.01,"Raw locked nonnegative activation/exposure and liquid time; duration bounds.").to_dict(),
                SurrogateGateResult("hatch.cooling_sign",cooling<=.01,cooling,.01,"Nonnegative raw post-liquid cooling rate proxy, not microstructure admission.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.hatch_enthalpy",None,detail="No hash-verified hatch history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native hatch history hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                energy,local,mass,area=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.hatch_global_energy",energy<=1e-9,energy,1e-9,"Native sensible/latent and source/loss/activation ledger replay.").to_dict(),
                    SurrogateGateResult("native_reference.hatch_local_enthalpy",local<=1e-9,local,1e-9,"Independent six-direction native per-cell FV recurrence.").to_dict(),
                    SurrogateGateResult("native_reference.hatch_mass",mass<=1e-9,mass,1e-9,"Native mass addition and activated volume.").to_dict(),
                    SurrogateGateResult("native_reference.hatch_exposed_faces",area<=1e-9,area,1e-9,"Native evolving exposed cooling face areas and base.").to_dict()])
        if case_name == "metal_layerwise_additive":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"layerwise_additive")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ti,pi,li,pli,mi=[names.index(v) for v in ("temperature_k","peak_temperature_k","liquid_fraction","peak_liquid_fraction","liquid_time_s")]
            duration=cfg.layers*(cfg.length_m/cfg.scan_speed_m_s+cfg.interlayer_dwell_s)+cfg.final_cool_s
            def physical_bounds(v):
                return float(max(np.max(np.maximum(0.,v[:,ti]-v[:,pi]))/1000.,
                    np.max(np.maximum(0.,v[:,li]-v[:,pli])),np.max(np.maximum(0.,-v[:,pli])),
                    np.max(np.maximum(0.,v[:,pli]-1.)),np.max(np.maximum(0.,-v[:,mi]))/duration,
                    np.max(np.maximum(0.,v[:,mi]-duration))/duration))
            bounds=max(physical_bounds(predicted),physical_bounds(target))
            relation=float(max(np.max(abs(v[:,li]-cfg.liquid(v[:,ti]))) for v in (predicted,target)))
            peak_relation=float(max(np.max(abs(v[:,pli]-cfg.liquid(v[:,pi]))) for v in (predicted,target)))
            results.extend([
                SurrogateGateResult("additive.peak_and_duration_bounds",bounds<=.01,bounds,.01,"Raw locked peak/final and liquid-time domain.").to_dict(),
                SurrogateGateResult("additive.final_liquid_temperature_relation",relation<=.02,relation,.02,"Raw locked final temperature/liquid fraction constitutive check.").to_dict(),
                SurrogateGateResult("additive.peak_liquid_temperature_relation",peak_relation<=.02,peak_relation,.02,"Raw locked peak temperature/liquid fraction constitutive check.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.additive_enthalpy_ledger",None,
                    detail="No hash-verified native active-layer enthalpy data").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:raise ValueError("Native additive evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                heat,step=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.additive_energy_closure",heat<=1e-10,heat,1e-10,"Native enthalpy inventory, source, loss and added material.").to_dict(),
                    SurrogateGateResult("native_reference.additive_step_closure",step<=1e-9,step,1e-9,"Independent native per-step energy event and path check.").to_dict()])
        if case_name == "layered_biot_2d":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"biot2d")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ip,ux,uz,ex,ez,es,eff,fluid,peak=[names.index(v) for v in ("pressure_pa","horizontal_displacement_m","vertical_displacement_m","horizontal_strain","vertical_strain","engineering_shear_strain","effective_compression_increment_pa","fluid_content_increment","peak_compaction_m")]
            with np.load(path,allow_pickle=False) as saved:
                query=saved["query_m"]
            _,_,S,alpha,D=mod.material(cfg,query[:,[0,2]])
            def checks(v):
                strain=v[:,[ex,ez,es]]
                stress=np.einsum("eij,ej->ei",D,strain)
                s=float(np.max(abs(v[:,eff]+stress[:,1]))/max(cfg.depletion_pa,1.))
                content=float(np.max(abs(v[:,fluid]-(S*(v[:,ip]-cfg.initial_pressure_pa)+alpha*(v[:,ex]+v[:,ez]))))/.001)
                comp=float(max(np.max(np.maximum(0.,-v[:,peak])),np.max(np.maximum(0.,-v[:,uz]-v[:,peak])))/.01)
                return s,content,comp
            stress,content,comp=np.maximum(checks(predicted),checks(target)).tolist()
            results.extend([
                SurrogateGateResult("biot2d.effective_stress_constitutive",stress<=.02,stress,.02,"Raw plane strain effective vertical stress vs local elastic tensor.").to_dict(),
                SurrogateGateResult("biot2d.fluid_content_constitutive",content<=.02,content,.02,"Raw local Biot pressure and volumetric strain law, not PDE conservation.").to_dict(),
                SurrogateGateResult("biot2d.compaction_bounds",comp<=.02,comp,.02,"Raw peak historical downward displacement >= final downward and >=0.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.biot2d_force_and_fluid",None,detail="No hash-verified native finite-element history").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native 2D Biot evidence hash mismatch")
                constitutive,force,moment,flux,mass=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.biot2d_constitutive",constitutive<=1e-9,constitutive,1e-9,"Independent barycentric strain, pore pressure, effective and total stress and Darcy.").to_dict(),
                    SurrogateGateResult("native_reference.biot2d_force",force<=1e-8,force,1e-8,"Independent elemental weak force and support/traction reactions.").to_dict(),
                    SurrogateGateResult("native_reference.biot2d_moment",moment<=1e-8,moment,1e-8,"Independent reference-coordinate moment balance.").to_dict(),
                    SurrogateGateResult("native_reference.biot2d_fluid_flux",flux<=1e-8,flux,1e-8,"Independent consistent storage/dilatation/Darcy nodal residual and boundary reaction.").to_dict(),
                    SurrogateGateResult("native_reference.biot2d_mass",mass<=1e-8,mass,1e-8,"Independent coupled fluid-content inventory and boundary volume.").to_dict()])
        if case_name == "layered_biot_consolidation":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"biot_consolidation")
            cfg=mod.config_for(record["geometry"],record["operating"])
            M,alpha,S,_=cfg.material
            ip,iu,ie,isig,iflu,ipeak=[names.index(v) for v in ("pressure_pa","vertical_displacement_m","vertical_strain","effective_compression_increment_pa","fluid_content_increment","peak_compaction_m")]
            def coupled_checks(v):
                p=v[:,ip]-cfg.initial_pressure_pa
                strain=v[:,ie]
                u=v[:,iu]
                stress=v[:,isig]
                fluid=v[:,iflu]
                stress_err=float(max(np.max(abs(stress+alpha*p-cfg.load_increment_pa)),
                    np.max(abs(stress+M*strain)))/max(cfg.depletion_pa+cfg.load_increment_pa,1.))
                content_err=float(np.max(abs(fluid-alpha*strain-S*p))/.002)
                compat=float(np.max(abs(u-(np.cumsum(strain*cfg.dz_m)-.5*strain*cfg.dz_m)))/.08)
                peak=float(max(np.max(np.maximum(0.,-v[:,ipeak])),
                    np.max(np.maximum(0.,-u-v[:,ipeak])))/.08)
                return stress_err,content_err,compat,peak
            stress_err,content_err,compat,peak=np.maximum(coupled_checks(predicted),coupled_checks(target)).tolist()
            results.extend([
                SurrogateGateResult("biot.raw_force_constitutive",stress_err<=.02,stress_err,.02,"Raw locked effective/total stress and strain law.").to_dict(),
                SurrogateGateResult("biot.raw_fluid_content",content_err<=.02,content_err,.02,"Raw locked fluid content constitutive law, not transient PDE conservation.").to_dict(),
                SurrogateGateResult("biot.raw_displacement_compatibility",compat<=.02,compat,.02,"Raw locked cell-center displacement reconstructed from vertical strain and fixed base.").to_dict(),
                SurrogateGateResult("biot.raw_peak_compaction_bounds",peak<=.02,peak,.02,"Raw locked peak compaction >= nonnegative final compaction.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.biot_fluid_content",None,
                    detail="No hash-verified native pressure/mechanics/flux history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native Biot evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                force,kin,flow,fluid=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.biot_force",force<=1e-9,force,1e-9,"Native total/effective stress equilibrium.").to_dict(),
                    SurrogateGateResult("native_reference.biot_compatibility",kin<=1e-9,kin,1e-9,"Native strain/vertical displacement compatibility and fixed base.").to_dict(),
                    SurrogateGateResult("native_reference.biot_darcy_boundary",flow<=1e-9,flow,1e-9,"Native harmonic face Darcy flux, sealed base, prescribed top.").to_dict(),
                    SurrogateGateResult("native_reference.biot_fluid_content",fluid<=1e-9,fluid,1e-9,"Native coupled fluid content/flux local and global balance.").to_dict()])
        if case_name == "layered_compositional_2d":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"compositional2d")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ip,it,iz,ib,isg,ix,iy,ind=[names.index(v) for v in ("pressure_pa","temperature_k","co2_mole_fraction","vapor_mole_fraction","vapor_volume_fraction","liquid_co2_mole_fraction","vapor_co2_mole_fraction","total_molar_density_mol_m3")]
            def checks(v):
                fr=v[:,[iz,ib,isg,ix,iy]]
                bounds=float(max(np.max(np.maximum(0.,-fr)),np.max(np.maximum(0.,fr-1.))))
                lever=float(np.max(abs((1-v[:,ib])*v[:,ix]+v[:,ib]*v[:,iy]-v[:,iz])))
                if bounds>0 or np.any((v[:,ip]<4e6)|(v[:,ip]>19e6)) or np.any((v[:,it]<290.)|(v[:,it]>380.)) or np.any(v[:,ind]<=0):
                    return bounds,lever,1.,1.
                b,x,y,vl,vv,sg,vm=mod.independent_flash(cfg,v[:,iz],v[:,ip],v[:,it])
                flash=float(np.max(abs(v[:,[ib,ix,iy,isg]]-np.column_stack((b,x,y,sg)))))
                volume=float(np.max(abs(v[:,ind]*((1-v[:,ib])*vl+v[:,ib]*vv)-1.)))
                return bounds,lever,flash,volume
            bounds,lever,flash,volume=np.maximum(checks(predicted),checks(target)).tolist()
            results.extend([
                SurrogateGateResult("layered_compositional.fraction_bounds",bounds<=.01,bounds,.01,"Raw fraction domain.").to_dict(),
                SurrogateGateResult("layered_compositional.component_lever",lever<=.01,lever,.01,"Raw locked mole-fraction lever rule.").to_dict(),
                SurrogateGateResult("layered_compositional.phase_and_saturation",flash<=.02,flash,.02,"Raw locked illustrative flash and unequal volume fraction law.").to_dict(),
                SurrogateGateResult("layered_compositional.pore_volume",volume<=.02,volume,.02,"Raw locked molar-density and phase volume closure, not PDE conservation.").to_dict()])
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.layered_compositional_volume",None,detail="No hash-verified native pressure-volume and transport history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native layered compositional evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                phase,vol,component,heat,faces=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.layered_phase_equilibrium",phase<=1e-9,phase,1e-9,"Independent binary flash and phase volume fraction.").to_dict(),
                    SurrogateGateResult("native_reference.layered_pore_volume",vol<=1e-8,vol,1e-8,"Native fixed pore occupancy with unequal compressible molar volumes.").to_dict(),
                    SurrogateGateResult("native_reference.layered_component_recurrence",component<=1e-8,component,1e-8,"Independent signed 2D component mole flux recurrence.").to_dict(),
                    SurrogateGateResult("native_reference.layered_sensible_recurrence",heat<=1e-8,heat,1e-8,"Independent sensible rock/fluid energy recurrence.").to_dict(),
                    SurrogateGateResult("native_reference.layered_boundary_flux",faces<=1e-8,faces,1e-8,"Independent pressure-driven phase volume, component and sensible boundary flux.").to_dict()])
        if case_name == "binary_compositional_displacement":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"compositional_displacement")
            cfg=mod.config_for(record["geometry"],record["operating"])
            ip,it,iz,ib,ix,iy=[names.index(v) for v in ("pressure_pa","temperature_k","co2_mole_fraction","vapor_fraction","liquid_co2_mole_fraction","vapor_co2_mole_fraction")]
            def fraction_bounds(v):
                f=v[:,[iz,ib,ix,iy]]
                return float(max(np.max(np.maximum(-f,0.)),np.max(np.maximum(f-1.,0.))))
            def closure(v):
                return float(np.max(abs((1-v[:,ib])*v[:,ix]+v[:,ib]*v[:,iy]-v[:,iz])))
            domain=max(fraction_bounds(predicted),fraction_bounds(target))
            mass=max(closure(predicted),closure(target))
            results.extend([
                SurrogateGateResult("binary_compositional.fraction_domain",domain<=.01,domain,.01,"Raw locked phase and component fractions.").to_dict(),
                SurrogateGateResult("binary_compositional.local_component_closure",mass<=.01,mass,.01,"Raw locked phase mole fraction lever rule; not transport conservation.").to_dict()])
            from pinneapple_simulation.oilfield.compositional_displacement import binary_flash
            def flash_mismatch(v):
                if fraction_bounds(v)>0. or np.any(v[:,ip]<=0.) or np.any((v[:,it]<280.)|(v[:,it]>400.)):
                    return 1.
                k1,k2=cfg.k_values(v[:,ip],v[:,it])
                if np.any(k1<=1.) or np.any((k2<=0.)|(k2>=1.)):
                    return 1.
                bb,xx,yy=binary_flash(v[:,iz],k1,k2)
                return float(np.max(abs(v[:,[ib,ix,iy]]-np.column_stack((bb,xx,yy)))))
            mismatch=max(flash_mismatch(predicted),flash_mismatch(target))
            results.append(SurrogateGateResult("binary_compositional.flash_consistency",mismatch<=.02,mismatch,.02,
                "Raw locked output against declared illustrative flash law including virtual absent-phase composition.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.binary_component_ledger",None,
                    detail="No hash-verified native pressure, phase, component and thermal history.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native compositional evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                phase,eq,pressure,component,thermal=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.binary_phase_closure",phase<=1e-10,phase,1e-10,"Native binary phase component balance.").to_dict(),
                    SurrogateGateResult("native_reference.binary_flash_equilibrium",eq<=1e-10,eq,1e-10,"Native two-phase K-value equilibrium.").to_dict(),
                    SurrogateGateResult("native_reference.binary_darcy_closure",pressure<=1e-7,pressure,1e-7,"Native Darcy imposed rate and outlet pressure.").to_dict(),
                    SurrogateGateResult("native_reference.binary_component_transport",component<=1e-9,component,1e-9,"Native CO2 and pseudo-oil transport and per-step closure.").to_dict(),
                    SurrogateGateResult("native_reference.binary_sensible_thermal",thermal<=1e-9,thermal,1e-9,"Native sensible heat advection and rock exchange ledger.").to_dict()])
        if case_name == "civil_virtual_pulse_echo_3d":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"acoustic3d")
            cfg=mod.config_for(record["geometry"],record["operating"])
            peak,time_idx,rms,mismatch=[names.index(v) for v in ("echo_peak_pa","echo_peak_time_s","echo_rms_pa","sound_mismatch_rms_pa")]
            def echo_bounds(v):
                return float(max(np.max(np.maximum(0.,-v[:,peak]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,-v[:,rms]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,-v[:,mismatch]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,v[:,rms]-v[:,peak]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,cfg.blank_until_s-v[:,time_idx]))/cfg.duration_s,
                    np.max(np.maximum(0.,v[:,time_idx]-cfg.duration_s))/cfg.duration_s))
            violation=max(echo_bounds(predicted),echo_bounds(target))
            results.append(SurrogateGateResult("acoustic3d.sensor_feature_domain",violation<=.01,violation,.01,
                "Raw locked differential peak/RMS and sound-mismatch RMS bounds; measured peak window, not direct defect TOF or calibrated detectability.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.acoustic3d_wave_ledger",None,detail="No hash-verified 3D native waveform histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native 3D acoustic evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                work,energy=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.acoustic3d_source_work",work<=1e-9,work,1e-9,"Independent work replay from measured finite aperture pressure and source.").to_dict(),
                    SurrogateGateResult("native_reference.acoustic3d_damped_energy",energy<=1e-9,energy,1e-9,"Native derivative wave energy plus sponge dissipation and center 3D field replay.").to_dict()])
        if case_name == "civil_virtual_pulse_echo":
            prefix=(__package__+".") if __package__ else ""
            mod=importlib.import_module(prefix+"pulse_echo")
            cfg=mod.config_for(record["geometry"],record["operating"])
            peak,time_idx,rms=[names.index(v) for v in ("echo_peak_pa","echo_peak_time_s","echo_rms_pa")]
            def echo_bounds(v):
                return float(max(np.max(np.maximum(0.,-v[:,peak]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,-v[:,rms]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,v[:,rms]-v[:,peak]))/cfg.source_amplitude_pa,
                    np.max(np.maximum(0.,cfg.blank_until_s-v[:,time_idx]))/cfg.duration_s,
                    np.max(np.maximum(0.,v[:,time_idx]-cfg.duration_s))/cfg.duration_s))
            violation=max(echo_bounds(predicted),echo_bounds(target))
            results.append(SurrogateGateResult("pulse_echo.sensor_feature_domain",violation<=.01,violation,.01,
                "Raw locked nonnegative differential peak/RMS, RMS not above peak, and measured peak time in acquisition window.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.acoustic_work_energy",None,
                    detail="No hash-verified native acoustic traces/energy histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native acoustic evidence hash mismatch")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                work,energy=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.acoustic_source_work",work<=1e-9,work,1e-9,"Independent source-work integration from measured aperture pressure and driving pulse.").to_dict(),
                    SurrogateGateResult("native_reference.acoustic_discrete_energy",energy<=1e-9,energy,1e-9,"Native-only discrete acoustic energy identity and central-shot field replay.").to_dict()])
        if case_name in {"sheet_three_tool_bending", "sheet_three_tool_bending_frictionless"}:
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.three_tool_reaction_ledger",None,
                    detail="No hash-verified native three-tool reaction histories").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native three-tool evidence hash mismatch")
                prefix=(__package__+".") if __package__ else ""
                mod=importlib.import_module(prefix+"three_tool_bend")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                force,moment,release,datum=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.three_tool_force_closure",force<=.03,force,.03,"Native force closure including explicitly computed weak datum force.").to_dict(),
                    SurrogateGateResult("native_reference.three_tool_moment_closure",moment<=.03,moment,.03,"Native deformed-coordinate moment closure.").to_dict(),
                    SurrogateGateResult("native_reference.three_tool_release",release<=.03,release,.03,"Native punch and die release, actual contact and clearance checks.").to_dict(),
                    SurrogateGateResult("native_reference.three_tool_datum",datum<=.005,datum,.005,"Weak datum force relative to peak punch force; never presented as physical support.").to_dict()])
        if case_name == "sheet_punch_springback":
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.sheet_reaction_ledger",None,
                    detail="No hash-verified native load/release reaction ledger").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native sheet evidence hash mismatch")
                prefix=(__package__+".") if __package__ else ""
                audit=importlib.import_module(prefix+"sheet_springback").audit_native
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                force,moment,release=audit(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.sheet_force_closure",force<=.03,force,.03,"Native reactions balance.").to_dict(),
                    SurrogateGateResult("native_reference.sheet_moment_closure",moment<=.03,moment,.03,"Native deformed-coordinate reaction moment balance.").to_dict(),
                    SurrogateGateResult("native_reference.sheet_punch_release",release<=.03,release,.03,"Native tool reaction after geometric clearance.").to_dict()])
        if case_name == "metal_rolling_bite_refined":
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.refined_roll_balance",None,
                    detail="No hash-verified paired native roll thermal/reaction histories.").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Refined paired-roll raw data hash mismatch")
                prefix=(__package__+".") if __package__ else ""
                mod=importlib.import_module(prefix+"rolling_refined")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                heat,force=mod.audit_native(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.paired_roll_heat_balance",heat<=.025,heat,.025,"Independent two-face sensible heat ledger.").to_dict(),
                    SurrogateGateResult("native_reference.paired_roll_force_balance",force<=.03,force,.03,"Independent opposed roll reaction magnitude and contact checks.").to_dict()])
        if case_name == "metal_rolling_bite":
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.roll_bite_balance",None,
                    detail="No hash-verified native roll-bite thermal and force ledger").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError("Native roll bite evidence hash mismatch")
                prefix=(__package__+".") if __package__ else ""
                audit=importlib.import_module(prefix+"rolling_bite").audit_native_ledger
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                heat,force=audit(native_field_path,record["geometry"],record["operating"],query,target)
                results.extend([
                    SurrogateGateResult("native_reference.thermal_energy",heat<=.025,heat,.025,
                        "Native-only sensible heat and integrated film flux; not surrogate PDE closure.").to_dict(),
                    SurrogateGateResult("native_reference.contact_force_balance",force<=.03,force,.03,
                        "Native-only tool and symmetry support force balance.").to_dict()])
        if case_name in {"steel_continuous_casting", "steel_casting_graded"}:
            prefix = (__package__+".") if __package__ else ""
            casting = importlib.import_module(prefix+("graded_casting" if case_name == "steel_casting_graded" else "continuous_casting"))
            config = casting.config_for(record["geometry"],record["operating"])
            # Constitutive consistency of raw output, without normalisation/clipping.
            tj,fj = names.index("temperature_k"),names.index("liquid_fraction")
            def phase(t):
                return np.where(t<=config.solidus_k,0.,np.where(t>=config.liquidus_k,1.,
                         (t-config.solidus_k)/(config.liquidus_k-config.solidus_k)))
            mismatch = float(max(np.max(np.abs(predicted[:,fj]-phase(predicted[:,tj]))),
                                 np.max(np.abs(target[:,fj]-phase(target[:,tj])))))
            results.append(SurrogateGateResult("liquid_fraction.enthalpy_constitutive_relation",mismatch<=.02,
                mismatch,.02,"Raw phase prediction must agree with its predicted temperature and declared freezing interval.").to_dict())
            native_field_path=out/"native"/label/"native_fields.npz"
            expected=native_cases.get(label,{}).get("files",{}).get("native_fields.npz",{}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.casting_energy_closure",None,
                    detail="No hash-verified native boundary-power and enthalpy history").to_dict())
            else:
                if _hash(_contained(out,native_field_path))!=expected:
                    raise ValueError(f"Native casting evidence hash mismatch: {label}")
                with np.load(path,allow_pickle=False) as saved:
                    query=saved["query_m"]
                residual=casting.audit_native_energy(native_field_path,record["geometry"],record["operating"],query,target)
                results.append(SurrogateGateResult("native_reference.casting_energy_closure",residual<=1e-9,
                    residual,1e-9,"Independent reference energy storage and actual raw boundary flux reconstruction, not surrogate PDE verification.").to_dict())
        if case_name in {"iron_reduction_shaft", "iron_reduction_axisymmetric"}:
            indices = [names.index(field) for field in reduction_species]
            deviation = float(max(np.max(np.abs(predicted[:, indices].sum(axis=1)-1.)),
                                  np.max(np.abs(target[:, indices].sum(axis=1)-1.))))
            results.append(SurrogateGateResult("gas_mole_fraction.closure", deviation <= .01,
                deviation, .01, "Species sum must be one, checked on raw locked outputs; not PDE conservation."
                ).to_dict())
            native_field_path = out/"native"/label/"native_fields.npz"
            expected = native_cases.get(label, {}).get("files", {}).get("native_fields.npz", {}).get("sha256")
            if not expected or not native_field_path.is_file():
                results.append(SurrogateGateResult("native_reference.inventory_closure", None,
                    detail="No hash-verified native shaft history and boundary ledger").to_dict())
            else:
                if _hash(_contained(out, native_field_path)) != expected:
                    raise ValueError(f"Native shaft evidence hash mismatch: {label}")
                prefix = (__package__+".") if __package__ else ""
                audit_native_ledger = importlib.import_module(prefix+("axisymmetric_shaft" if case_name == "iron_reduction_axisymmetric" else "reduction_shaft")).audit_native_ledger
                with np.load(path, allow_pickle=False) as saved:
                    query = saved["query_m"]
                residual = audit_native_ledger(native_field_path, record["geometry"],
                                               record["operating"], query, target)
                results.append(SurrogateGateResult("native_reference.inventory_closure",
                    residual <= 1e-9, residual, 1e-9,
                    "Native reference only: independently recalculated Fe/O/H/C/N and energy boundary/wall inventory closure; not surrogate PDE conservation."
                    ).to_dict())
        cases.append({"label": label, "prediction_sha256": _hash(path), "checks": results})
    statuses = [c["status"] for r in cases for c in r["checks"]]
    native_gates = card["evidence"]["gates"]
    # The native card originates from the validation cases, not solver
    # verification. Keep their gate statuses explicit; never upgrade them.
    native_statuses = [v["status"] for v in native_gates.values()]
    required_independent_checks = [
        SurrogateGateResult("experimental_or_independent_physical_validation", None, None, None,
                            "Only native numerical labels available; no independent plant or experiment validation"),
        SurrogateGateResult("uq_calibration", None, None, None,
                            "Ensemble spread/OOD signature are not calibrated physical prediction intervals"),
        SurrogateGateResult("surrogate_conservation_boundary_residual_locked", None, None, None,
                            "Scoped field predictions do not carry validated operators, boundary and full physics "
                            "data required to check all independent conservation and PDE conditions")
    ]
    required_statuses = [c.status for c in required_independent_checks]
    field_metrics = {}
    for i, (name, unit) in enumerate(zip(names, units, strict=True)):
        denom = squared_reference[i]
        field_metrics[name] = {"unit": unit, "relative_l2": float(np.sqrt(squared_error[i]/denom)) if denom else None,
                               "constant_baseline_relative_l2": (
                                   float(np.sqrt(squared_baseline[i]/denom)) if denom else None),
                               "rmse": float(np.sqrt(squared_error[i]/n_locked_points))}
    scaled_denom = float(np.sum(squared_reference/scales**2))
    scaled_error = float(np.sqrt(np.sum(squared_error/scales**2)/scaled_denom)) if scaled_denom else None
    scaled_baseline = float(np.sqrt(np.sum(squared_baseline/scales**2)/scaled_denom)) if scaled_denom else None
    regional_metrics = {name: {"unit": "K", "relative_l2": math.sqrt(e/ref),
                              "constant_baseline_relative_l2": math.sqrt(b/ref),
                              "rmse": math.sqrt(e/n), "n_points": n}
                        for name, (e, ref, b, n) in regional_sums.items()}
    envelope_entries = [c for row in cases for c in row["checks"]
                        if c["check_id"] == "temperature_k.engineering_envelope"]
    envelope_summary = None
    if envelope_entries:
        n = sum(v["n_points"] for v in envelope_entries)
        bad = sum(v["prediction_violating_points"] for v in envelope_entries)
        envelope_summary = {"n_points": n, "prediction_violating_points": bad,
                            "prediction_violation_fraction": bad/n,
                            "reference_violating_points": sum(v["reference_violating_points"] for v in envelope_entries),
                            "worst_prediction_violation_k": max(v["prediction_violation_k"] for v in envelope_entries),
                            "worst_reference_violation_k": max(v["reference_violation_k"] for v in envelope_entries)}
    supplemental_thermal = None
    thermal_statuses = []
    if case_name in {"exchanger_cht", "furnace_wall"}:
        # Reuse the sector-specific verifier for full native provenance
        # alignment and CHT volume-weighted diagnostics. Its envelope agrees
        # with our per-design gate, checked to avoid contradictory reports.
        prefix = (__package__+".") if __package__ else ""
        inspect_thermal = importlib.import_module(prefix+"thermal_evidence").inspect_saved_thermal_run
        supplemental_thermal = inspect_thermal(out)
        if (supplemental_thermal["prediction_rows_outside"] != envelope_summary["prediction_violating_points"]
                or supplemental_thermal["native_rows_outside"] != envelope_summary["reference_violating_points"]):
            raise ValueError("Thermal evidence envelope counts disagree with required field checks")
        thermal_statuses = ["passed" if (supplemental_thermal["screen_passed"]
                            and supplemental_thermal["native_rows_outside"] == 0) else "failed"]
    payload = {"source": "pinneapple_veriphysics.surrogate_gates.relative_l2 and SurrogateGateResult",
               "scope": "individual locked field agreement and universal sign/range; not plant or PDE certification",
               "native_card_validation_gates": native_gates,
               "native_data_vs_surrogate_note": "Native solver artifacts and geometry/physical checks in case "
                                                "provenance justify label provenance only; they do not verify the surrogate.",
               "required_independent_checks": [r.to_dict() for r in required_independent_checks],
               "locked_case_reports": cases, "field_metrics": field_metrics,
               "regional_temperature_metrics": regional_metrics,
               "thermal_envelope_summary": envelope_summary,
               "sector_specific_thermal_verification": supplemental_thermal,
               "scaled_locked_relative_l2": scaled_error,
               "scaled_constant_train_mean_relative_l2": scaled_baseline,
               "baseline_note": "Constant field vector fit only on training targets, weighted by native query count. "
                                "Dimensionless aggregate uses the problem's predeclared scales, not fitted weights; "
                                "inspect each field before interpreting the aggregate.",
               "n_locked_points": n_locked_points, "n_train_points": n_train_points,
               "failed": statuses.count("failed"),
               "passed": statuses.count("passed"), "not_run": statuses.count("not run"),
               "native_validation_failed": native_statuses.count("failed"),
               "native_validation_not_run": native_statuses.count("not run"),
               "required_checks_not_run": required_statuses.count("not run"),
               "verdict": verification_decision(statuses+native_statuses+required_statuses+thermal_statuses),
               "production_approved": False,
               "notes": "No locked-test selection. Conservation/BC/PDE require applicable physical operators; "
                        "missing gates remain not run. This supplemental report never approves deployment."}
    _write_json(out/"locked_veriphysics.json", payload)
    # Native card schema stays immutable. Adjacent evidence links exact report
    # bytes, retaining a failure/review without writing an approval flag.
    _write_json(out/"model"/"industrial_veriphysics.json", {
        "report": "../locked_veriphysics.json", "sha256": _hash(out/"locked_veriphysics.json"),
        "verdict": payload["verdict"], "production_approved": False,
        "scope": payload["scope"],
    })
    state_path = out/"pipeline_status.json"
    if state_path.is_file():
        existing = _read_json(state_path)
        existing.update(verification=payload["verdict"], production_approved=False)
        _write_json(state_path, existing)
    return payload


def run_pipeline(case_name, config, out, *, factory=None, generate_only=False, blender=False):
    """Execute one predeclared solver campaign; a native failure never becomes training data."""
    import pinneapple as pp

    if case_name not in CASES and factory is None:
        raise ValueError(f"Unknown case {case_name!r}")
    if not isinstance(config, PipelineConfig):
        raise TypeError("PipelineConfig required")
    if not pp.lpm.architectures()[config.architecture]["available"]:
        raise ValueError("Requested LPM architecture unavailable")
    if factory is None:
        # Works when run as a script or imported as examples.industrial_lpm.run.
        module_name = CASES[case_name][0]
        prefix = (__package__+".") if __package__ else ""
        factory = importlib.import_module(prefix+module_name).make
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    status_path = out/"pipeline_status.json"
    stage = "configuration"
    try:
        native_dir = out/"native"
        native_dir.mkdir()
        problem, simulate = factory(case_name, native_dir)
        if problem.name != case_name:
            raise ValueError("Factory problem name must match case ID")
        _write_json(out/"configuration.json", {"case": case_name, "pipeline": asdict(config),
                                              "problem": problem.describe(), "generate_only": generate_only, "blender": blender})
        native_records = {}

        def solve_and_archive(spec):
            case = simulate(spec)
            # Native generate_dataset checks unchanged parameters and shape.
            native_records[spec.label] = archive_native(native_dir, spec.label, spec)
            _write_json(out/"native_manifest.json", {"cases": native_records})
            return case

        stage = "native_generation"
        _write_json(status_path, {"state": "running", "stage": stage, "production_approved": False})
        manifest = pp.lpm.generate_dataset(
            problem, out/"dataset", n_geometries=config.geometries,
            conditions_per_geometry=config.conditions, seed=config.seed,
            simulate=solve_and_archive, cache_local=config.architecture in {"mlp", "attention"}, progress_every_s=30.,
        )
        data_audit = audit_dataset(out/"dataset", manifest, native_records, config)
        _write_json(out/"dataset_audit.json", data_audit)
        if generate_only:
            result = {"state": "dataset_ready", "dataset": data_audit, "production_approved": False,
                      "configuration_sha256": _hash(out/"configuration.json"),
                      "native_manifest_sha256": _hash(out/"native_manifest.json")}
            _write_json(status_path, result)
            return result

    except Exception as exc:
        _write_json(status_path, {"state": "failed", "stage": stage,
                                  "error": f"{type(exc).__name__}: {exc}", "production_approved": False})
        raise

    return _fit_and_verify(case_name, config, out, problem, manifest, data_audit, blender=blender)


def _fit_and_verify(case_name, config, out, problem, manifest, data_audit, *, blender):
    """Fit and export only after a complete native dataset with audited lineage."""
    import pinneapple as pp
    status_path = out/"pipeline_status.json"
    stage = "fit"
    try:
        stage = "fit"
        _write_json(status_path, {"state": "running", "stage": stage, "production_approved": False})
        # Architecture/hyperparameters fixed above; no locked metric influences
        # training or selection. Native fit splits by geometry and calibrates
        # its OOD signature on the validation groups, not locked test groups.
        summary = pp.lpm.fit(
            dataset=out/"dataset", out_dir=out, problem=problem, architecture=config.architecture,
            n_geometries=config.geometries, conditions_per_geometry=config.conditions,
            epochs=config.epochs, seed=config.seed, holdout_fraction=config.holdout_fraction,
            locked_fraction=config.locked_fraction, width=config.width, code=config.code,
            n_heads=config.ensemble_heads, attn_layers=config.attention_layers, batch_designs=config.batch_designs,
            device=config.device, lr=config.lr, evidence_designs=4,
            **({"resume": True, "progress_every_s": 10.0} if case_name in ("shell_tube_cooler_baffled", "civil_water_main_transient", "civil_pump_meridional_npsh", "steam_pipe_insulation_multilayer", "civil_solid_bolted_joint") else {}),
        )
        stage = "verify_and_export"
        _write_json(status_path, {"state": "running", "stage": stage, "production_approved": False})
        card = pp.lpm.card(out)
        view = _read_json(out/"model"/"view.json")
        split = audit_split(manifest, view)
        _write_json(out/"split_audit.json", split)
        locked = card.get("locked_test")
        if not locked or locked.get("used_for_selection") is not False:
            raise ValueError("Native card lacks a measured, selection-independent locked test")
        predictions = _predict_locked(pp, out, manifest, split["labels"]["locked"], config)
        verification = verify_saved_run(out, prediction_reports=predictions)
        error, baseline = locked["relative_l2"], locked["constant_field_baseline_relative_l2"]
        measured = bool(error is not None and math.isfinite(error))
        beats = bool(measured and baseline is not None and math.isfinite(baseline) and error < baseline)
        # A baseline or tolerance success is not an experimental/VeriPhysics
        # acceptance. Native card's trust statuses are copied without upgrades.
        result = {
            "state": "research_measured", "case": case_name,
            "architecture": config.architecture, "production_approved": False,
            "dataset": data_audit, "split": split,
            "native_validation_relative_l2": summary["held_out_relative_l2"],
            "locked_test_relative_l2": error, "locked_constant_baseline_relative_l2": baseline,
            "locked_beats_constant_baseline": beats,
            "locked_within_declared_research_tolerance": bool(measured and error <= locked["tolerance"]),
            "research_tolerance": locked["tolerance"], "native_gates": summary["gates"],
            "native_trust_decision": card["trust"]["decision"],
            "locked_veriphysics": {k: verification[k] for k in ("verdict", "passed", "failed", "not_run")},
            "locked_predictions": predictions, "field_names": card["family"]["field_names"],
            "field_units": card["family"]["field_units"], "model_parameters": card["model"]["parameters"],
            "uq_note": "Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.",
            "limits": "Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.",
        }
        _write_json(out/"industrial_summary.json", result)
        stage = "visualization"
        prefix = (__package__+".") if __package__ else ""
        render = importlib.import_module(prefix+"visualization").render_saved_run
        _write_json(status_path, {"state": "running", "stage": stage,
                                  "verification": verification["verdict"], "production_approved": False})
        visualization = render(out, blender=blender)
        result["visualization"] = {"state": visualization["state"], "manifest": "visualization/render_status.json",
                                   "sha256": _hash(out/"visualization/render_status.json")}
        _write_json(out/"industrial_summary.json", result)
        _write_json(status_path, {"state": result["state"], "stage": "complete",
                                  "verification": verification["verdict"], "visualization": "complete", "production_approved": False})
        return result
    except Exception as exc:
        _write_json(status_path, {"state": "failed", "stage": stage,
                                  "error": f"{type(exc).__name__}: {exc}", "production_approved": False})
        raise


def fit_existing_run(out, *, factory=None):
    """Continue a completed generate-only run; cannot change budget or inspect a prior locked model.

    No simulator is called here. Check saved configuration, native manifest,
    every native artefact and dataset blob before entering the fit.
    """
    out = Path(out).resolve()
    status_path = out/"pipeline_status.json"
    status = _read_json(status_path)
    if status.get("state") != "dataset_ready":
        raise ValueError("Only a complete, unfitted generate-only dataset may be fitted")
    if any((out/name).exists() for name in ("model", "locked_predictions", "industrial_summary.json", "locked_veriphysics.json")):
        raise ValueError("Refusing to overwrite an existing fit or locked evidence")
    for name,key in (("configuration.json","configuration_sha256"),("native_manifest.json","native_manifest_sha256")):
        if status.get(key) != _hash(_contained(out,out/name)):
            raise ValueError(f"Saved {name} hash does not match native generation checkpoint")
    saved = _read_json(out/"configuration.json")
    case_name = saved["case"]
    if saved.get("generate_only") is not True:
        raise ValueError("Expected an explicitly generate-only campaign")
    config = PipelineConfig(**saved["pipeline"])
    if factory is None:
        if case_name not in CASES: raise ValueError("Unknown saved case")
        prefix = (__package__+".") if __package__ else ""
        factory = importlib.import_module(prefix+CASES[case_name][0]).make
    problem, _ = factory(case_name,out/"native")
    if problem.name != case_name or json.loads(json.dumps(problem.describe())) != saved["problem"]:
        raise ValueError("Current problem declaration differs from the saved native campaign")
    manifest = _read_json(out/"dataset"/"manifest.json")
    audit = audit_dataset(out/"dataset",manifest,_read_json(out/"native_manifest.json")["cases"],config)
    if audit != status.get("dataset"):
        raise ValueError("Saved native dataset audit differs from generation checkpoint")
    return _fit_and_verify(case_name,config,out,problem,manifest,audit,blender=bool(saved["blender"]))


def main():
    prefix = (__package__+".") if __package__ else ""
    profiles = importlib.import_module(prefix+"campaign_profiles")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show supported scoped cases and architecture rationale")
    parser.add_argument("--profile", choices=profiles.PROFILES, default="smoke",
                        help="Predeclared smoke, research or large campaign budget")
    parser.add_argument("--plan", action="store_true", help="Show resolved budget, native solver and split without running")
    parser.add_argument("--fit-existing", type=Path, help="Fit a complete hash-verified generate-only campaign without resimulation")
    parser.add_argument("--verify-run", type=Path, help="Supplement saved locked predictions with field checks; no refit")
    parser.add_argument("--render-run", type=Path, help="Render archived locked fields to PNG, PLY and offline HTML; no refit")
    parser.add_argument("--render-label", help="Explicit locked held-out label for --render-run (default first by label)")
    parser.add_argument("--blender", action="store_true", help="Additionally render primary field with installed Blender and save editable .blend")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--geometries", type=int)
    parser.add_argument("--conditions", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--architecture", choices=("attention", "mlp", "geotokens"))
    parser.add_argument("--device")
    parser.add_argument("--code", type=int)
    parser.add_argument("--attention-layers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--holdout-fraction", type=float)
    parser.add_argument("--locked-fraction", type=float)
    parser.add_argument("--batch-designs", type=int)
    parser.add_argument("--ensemble-heads", type=int)
    parser.add_argument("--generate-only", action="store_true", help="Stop after native fields and checked dataset")
    args = parser.parse_args()
    if args.fit_existing is not None:
        if args.case or args.out or args.plan or args.list or args.render_run or args.verify_run or args.generate_only or args.blender or args.profile!="smoke" or any(getattr(args,k) is not None for k in PipelineConfig.__dataclass_fields__):
            parser.error("--fit-existing uses only the saved immutable campaign configuration")
        result=fit_existing_run(args.fit_existing)
        print(json.dumps({k:v for k,v in result.items() if k not in {"split","locked_predictions"}},indent=2))
        return
    if args.render_run is not None:
        prefix = (__package__+".") if __package__ else ""
        render = importlib.import_module(prefix+"visualization").render_saved_run
        print(json.dumps(render(args.render_run, label=args.render_label, blender=args.blender), indent=2))
        return
    if args.render_label is not None:
        parser.error("--render-label requires --render-run")
    if args.verify_run is not None:
        report = verify_saved_run(args.verify_run)
        print(json.dumps({k:v for k,v in report.items() if k != "locked_case_reports"}, indent=2))
        return
    if args.list:
        print(json.dumps({k: {"recommended": v[1], "scope": v[2]} for k, v in CASES.items()}, indent=2))
        return
    if args.case is None or (args.out is None and not args.plan):
        parser.error("--case and --out (fresh directory) required unless --plan")
    defaults=asdict(PipelineConfig())
    overrides={k:getattr(args,k) for k in PipelineConfig.__dataclass_fields__ if getattr(args,k) is not None}
    config = PipelineConfig(**{**defaults,"architecture":CASES[args.case][1],
                                **profiles.profile_parameters(args.case,args.profile),**overrides})
    if args.plan:
        if args.out is not None:
            parser.error("--plan is read-only; omit --out")
        print(json.dumps(profiles.plan_details(args.case,args.profile,config),indent=2))
        return
    result = run_pipeline(args.case, config, args.out, generate_only=args.generate_only, blender=args.blender)
    print(json.dumps({k: v for k,v in result.items() if k not in {"split", "locked_predictions"}}, indent=2))


if __name__ == "__main__":
    main()
