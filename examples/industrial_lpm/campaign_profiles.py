"""Predeclared industrial LPM training budgets; no accuracy guarantee.

Research and large budgets are intentionally different from smoke examples.
Native mesh convergence/material verification and calibrated uncertainty are
separate requirements, not implied by dataset size or training epochs.
"""
from __future__ import annotations

# Geometry groups (distinct geometries), operating points per geometry, native
# solver and declared physics gates that require independent future evidence.
# Preserve every family, including the 10 refined/comprehensive cases.
CASE_BUDGETS = {
    "classroom_dielectric_differential": (192, 6, "Native unfitted layer differential FV", "Normalized static <=1V scalar classroom; independent exact integrated interface resistance and analytic manufactured field, reconstructed flux and normalized identity; no physical storage or equipment."),
    "abstract_three_state_bilinear_exchange": (192, 6, "Native abstract bilinear mathematical exchange SSPRK3", "Independent adaptive and analytic limits, total, positivity and integrated identities, dimensionless"),
    "abstract_bounded_weak_parameter_integral": (192, 6, "Native bounded mathematical Simpson quadrature", "Independent asinh, Taylor remainder bound and recurrence; strictly abstract mathematical interval"),
    "civil_static_annular_torsion": (192, 6, "Native mapped 3D Q1 annular static elasticity", "Independent circle Saint-Venant limit, Lamé, forces/moments/work and mesh sensitivity; civil material test"),
    "abstract_linear_reaction_diffusion": (192, 6, "Native mathematical linear diffusion-decay CN", "Independent continuum and semidiscrete modes, mass/outflow/sink balance, positivity and mesh/time; mathematical"),
    "civil_grooved_annular_coupon": (192, 6, "Native sparse r-weighted Q4", "Smooth annular tension exact limit, independent 3D constitutive, axial force/volume/work"),
    "civil_biaxial_stress_invariant": (192, 6, "Native mapped Q4 plane stress biaxial traction", "Independent principal-stress invariant, exact affine mixed/equibiaxial/pure-shear limits, balance and mesh"),
    "civil_thermoelastic_coupon": (192, 6, "Native coupled Q4 steady conduction to thermal eigenstrain", "Free/fixed uniform expansion and linear conduction limits, heat/force/energy balances"),
    "civil_plane_stress_tapered_coupon": (192, 6, "Native shared mapped Q4 plane stress", "Independent 3D constitutive reconstruction, affine patch, rectangular control, force energy and mesh sensitivity; civil thin coupon"),
    "civil_plane_strain_hole": (192, 6, "Native mapped Q4 civil plane strain", "Actual force/moment/energy, independent sigma_zz and affine patch, plane strain not plane stress"),
    "civil_shelf_bracket": (192, 6, "Native Q1 3D nonconvex structural support", "Actual force/reaction/moment, constitutive energy, affine patch; no corner stress qualification"),
    "abstract_two_compartment_transfer": (192, 6, "Native dimensionless abstract linear exchange RK4", "Independent augmented matrix exponential, total, positivity/monotonicity and integral identities; no dimensional or clinical application"),
    "civil_pcb_transient_sheet": (192, 6, "Native anisotropic thickness-averaged thermal sheet FV", "Independent uniform RC/cosine mode, exact component area overlap, energy, spatial/time; civil board"),
    "academic_periodic_taylor_green": (192, 6, "Native periodic vorticity FDM RK4", "Independent Taylor–Green continuum and discrete eigenmode decay, divergence, circulation/enstrophy and pressure Poisson; mathematical"),
    "civil_phasefield_tensile_coupon": (192, 6, "Native P1 plane-strain AT2 staggered", "Independent homogeneous analytic diffuse damage, history, weak residual, reaction and energy, mesh/load increments; civil coupon"),
    "civil_static_elasticity_coupon": (192, 6, "Native 3D static Q1 hexahedral elasticity", "Independent Lamé constitutive stress, uniform affine nu=0, reactions and energy, mesh sensitivity; civil coupon"),
    "academic_harmonic_rectangle": (192, 6, "Native sparse five-point harmonic FDM", "Independent separated exact harmonic field, discrete Green and flux identities, boundary and mesh order; dimensionless"),
    "civil_circular_pipe_openfoam": (192, 6, "Native OpenFOAM circular O-grid water pipe", "PISO flux/wall/pressure BC and independent Hagen-Poiseuille developed laminar flow"),
    "civil_cavity_openfoam": (192, 6, "OpenFOAM icoFoam native 3D cavity", "Actual PISO flux balance, wall BC, spanwise symmetry; separate published Re100 numerical comparison"),
    "abstract_bistable_diffusion": (192, 6, "Native abstract bounded SSPRK2 reaction diffusion", "Mathematical source balance, zero flux, energy and analytic limits; no real social data"),
    "civil_lining_thermal_bridges": (192, 6, "Native heterogeneous refractory lining FV", "Material seams, heat balance, bounds, dissipation; layered analytic control"),
    "academic_annular_harmonic": (192, 6, "Native bounded planar annular scalar FV", "Analytic Dirichlet separation, periodic flux and energy; pure math only"),
    "academic_disk_radial": (192, 6, "Native normalized log-radius midpoint source quadrature", "Analytic radial profile, source balance, thermal identity and luminosity"),
    "academic_riemann_conservation": (192, 6, "Native bounded 1D mathematical conservative FV", "Exact academic Riemann profile, unclipped positivity, mass/momentum/energy balance"),
    "civil_solid_heat_opening": (192, 6, "Native real 3D solid FV with through service opening", "Exact volume/source, heat balance, dissipation, no-opening analytic slab control"),
    "civil_water_pipe_elastic_ring": (192, 6, "Native low-service civil water plumbing Q4 FE", "Analytic elastic displacement/stress, force and energy, no rating or legacy mapping"),
    "civil_solid_necked_coupon": (192, 6, "Native low-load civil solid tensile Q4 FE", "Independent smooth-cylinder limit, force and energy, no actual connector or rating"),
    "civil_stepped_transient_solid": (192, 6, "Native true 3D stepped solid transient FV", "Step and integrated energy ledger, analytic uniform and slab controls, no full learned history"),
    "academic_wave_calibration_box": (192, 6, "Native bounded 3D mathematical scalar wave", "Independent separated modes, Dirichlet, discrete invariant; no physical acoustic device"),
    "civil_warm_water_storage": (192, 6, "Native ordinary terrestrial warm-water passive thermal storage", "Water/insulation integrated heat balance, independent two-capacity control; no pressure or aerospace"),
    "civil_profiled_lining_thermal": (192, 6, "Native sparse Q1 3D refractory thermal FE", "Two material layers, physical profile, prescribed nonuniform film, global/step energy and mesh/time control; no plant calibration"),
    "civil_profiled_plasticity": (192, 5, "Native CalculiX C3D8 civil coupon", "Force/constitutive history, PEEQ and mesh/increment sensitivity; synthetic material only"),
    "civil_drill_joint_static": (192, 6, "Independent native static axisymmetric civil drilling component Q4", "Force/energy/constitutive and smooth pipe limit; no thread/rotation/pressure/rating"),
    "cornerpoint_waterflood_balance": (192, 6, "Native OPM Flow rigid-carrier corner point", "Independent EGRID/INIT pore and actual well/field cumulative volume, rigid oil/water inventory, lateral/report sensitivity; learned full flux unavailable."),
    "countercurrent_axisymmetric_cht": (192, 6, "Native annular conjugate thermal FV", "Mass-normalized exact laminar profiles, native local/regional/global energy and independent manufactured conduction; distinct from 3D OpenFOAM."),
    "academic_poisson_mixed": (192, 6, "Native conservative mixed-boundary manufactured Poisson FV", "Explicit negative Laplacian, independent exact source/field, Neumann flux and energy; alias family dedup"),
    "academic_nfw_radial": (192, 6, "Native spherical radial NFW finite volume", "Independent exact mass/potential/gradient, flux/energy identity, central limit; normalized mathematical interval"),
    "academic_lane_emden": (192, 6, "Native regular-centre RK4 Lane–Emden", "Independent DOP853, exact n=0/1/5, integral identities, root events; dimensionless interior"),
    "volterra_unit_exp": (192, 6, "Native causal trapezoid Nyström Volterra", "Independent analytic delayed ramp, causal prefix integral and initial value; dimensionless interval"),
    "fredholm_unit_exp": (192, 6, "Native constant-kernel weighted Nyström Fredholm", "Independent analytic integral/amplification, constant-shift invariant and continuous quadrature; dimensionless interval"),
    "abstract_two_body_hamiltonian": (192, 6, "Native isolated abstract two-mass Verlet Hamiltonian", "Dimensionless independent mathematical ellipse, total energy/angular/linear momenta, centroid and temporal refinement, no physical conversion"),
    "log_fredholm_product_integration": (192, 6, "Native P1 log singular product integration", "Analytic self-cell weights, independent adaptive weighted log quadrature, linear/quadratic manufactured fields and mesh order; pure mathematical"),
    "fredholm_separable_exp": (192, 6, "Native rank-one weighted Nyström Fredholm", "Independent analytic moment/amplification, continuous quadrature residual, condition and singularity screens; pure mathematical interval"),
    "academic_heston_pde": (192, 6, "Native correlated Heston log PDE CN/Rannacher", "Independent characteristic inversion and integrated-variance limit, recurrence and bounds, space/time/domain sensitivity; synthetic academic only"),
    "civil_furnace_thermal_load": (192, 6, "Native 2D prescribed-load implicit FV sensible heat", "Full transient source/wall/stock balance, independent diffusion/insulated energy and sensitivity; no combustion or resolved CFD"),
    "classroom_static_wire": (192, 6, "Native low-current DC circular P1 Poisson", "Independent Ampere scalar potential, gauge, normalized energy and direct polygon flux; ordinary classroom scope"),
    "low_voltage_layered_dielectric": (192, 6, "Native static fitted dielectric P1 Galerkin", "Low-voltage classroom layered scalar weak equation; independent exact flux/energy, separate manufactured convergence and learned Galerkin gates"),
    "abstract_weak_integral_elliptic": (192, 6, "Native abstract P1 mixed-boundary Galerkin", "Pure dimensionless scalar integral identity, independent manufactured L2/H1/flux quadrature, learned weak residual and boundary; not Maxwell."),
    "abstract_rectangular_eigenvalues": (128, 6, "PINNeAPPle pure dimensionless P1 generalized eigensystem", "Independent exact mathematical sine modes/eigenvalues and separable FD eigenvalues, normalized fundamental and pair-invariant density/subspace, spatial convergence only"),
    "visible_glass_microrod": (128, 6, "PINNeAPPle fitted scalar complex visible optical FEM", "Independent near-field cylindrical transmission, fitted mesh and outer-boundary approximation refinement, lossless contour flux; no measured optical qualification"),
    "server_multi_thermal": (128, 6, "PINNeAPPle coupled multi-component solid/air thermal FV", "Actual board/chassis footprints/contact, air lane conservation, local/global thermal balance, independent RC and plug controls; transient/mesh convergence, no measured product qualification"),
    "civil_rack_ventilation": (128, 6, "PINNeAPPle nonlinear reduced porous resistance FV + thermal", "Native civil ventilation effective pressure losses, mass/work, heat closure, independent plug limit and sensitivity; full high-Re CFD and rack calibration separate"),
    "gray_angular_phonon_slab": (128, 6, "PINNeAPPle gray angular ordinate FV", "Independent collisionless flight-front and stationary characteristic limits; angular/space/time refinement and dimensional energy/wall closure, no material calibration"),
    "cpu_package_cooldown": (128, 6, "PINNeAPPle conforming 3D solid thermal FV", "Die/TIM/spreader/base/fin contact resistance, transient independent local and global heat ledgers, planar series resistance, mesh and temporal convergence; no product qualification"),
    "civil_round_ac_conductor": (192, 6, "Native complex cylindrical RMS FV", "Civil low-frequency isolated round conductor; Maxwell/Ampere/current and complex-power balance, independent cylindrical Bessel reference; learned RMS current/Joule consistency."),
    "synthetic_passive_tracer_sheet": (192, 6, "Native harmonic FV implicit Euler", "Dimensionless synthetic tracer sheet, mixed boundary inventory and independent Fourier mixed-boundary control; no pharmaceutical, clinical or toxicological use."),
    "civil_electric_furnace_shell": (192, 6, "Native 3D electric solid shell FV conduction and conservative nonlinear exchange node", "Civil electric furnace warmup/cooldown shell/door/sample, source energy, nonlinear surface and global inventory; no gas/combustion/qualification."),
    "civil_room_acoustic_pressure": (192, 6, "Native 3D complex scalar Helmholtz passive Robin/bulk-loss FV", "Civil low-amplitude room RMS pressure, analytic rigid cosine control, local/global complex flux and passive power; no audio generation, high amplitude or defense."),
    "civil_enclosure_exchange": (192, 6, "Actual OpenFOAM steady laminar fixed heat-flux enclosure", "Stationary civil prescribed lower/upper slots and heated wall panel; native mass, heat input and thermal balance, no rotor/RANS; missing learned face flux marked not run."),
    "civil_rack_room_openfoam": (192, 6, "Actual OpenFOAM v1912 buoyantBoussinesqSimpleFoam laminar beta=0", "Controlled viscous room analogue, actual solid racks and overhead bypass; native mass/heat/mesh and temperature range; no high-Re room validation."),
    "heterogeneous_darcy3d": (192, 6, "Native 3D harmonic TPFA Darcy pressure", "Civil single-phase block; aligned diagonal K, local/global mass, face flux and pressure-work checks; uniform/layered/manufactured analytical limits."),
    "abstract_three_body_equilibrium": (192, 6, "Native dimensionless implicit midpoint", "Short bounded academic equilibrium exercise; independent DOP853, initial condition and Jacobi invariant checks; not navigation or mission design."),
    "transient_beta_plane_gyre": (192, 6, "PINNeAPPle transient linear beta-plane vorticity midpoint", "Native signed vorticity/circulation, impermeable streamfunction transport, dimensional energy drag/wind and skew beta, independent continuous manufactured mode and space/time sensitivity; learned wall flow and shutdown energy decay, idealized not climate forecast."),
    "local_atmospheric_shallow_water": (128, 6, "PINNeAPPle MUSCL SSPRK2 rotating FV", "Local SI hydrostatic mass and momentum closure; energy dissipation, spatial/time and independent linear wave controls; no forecast qualification"),
    "transient_rectangular_duct": (192, 6, "PINNeAPPle 3D transient staggered Stokes implicit midpoint", "Native face continuity, dimensional kinetic/dissipation/pressure work and momentum, independent developed rectangular transient Fourier solution, spatial/temporal refinement; learned time snapshots and active pressure, distinct from legacy developing-flow pressure-gradient contract."),
    "civil_control_arm_cyclic_lab": (192, 6, "Gmsh OCC conforming P1 solid tetrahedral linear elasticity", "Actual two-leg geometry and three bores, two fully reversed proportional laboratory load cases, independent force/moment/energy/constitutive and illustrative cycle index; beam and mesh sensitivity, no fatigue life qualification."),
    "civil_car_scale_tunnel": (192, 6, "PINNeAPPle 3D stationary Stokes finite volume with voxelized civilian passenger scale model", "Native actual part geometry, face continuity, pressure work, wall conditions, empty rectangular duct analytic limit and mesh/geometry sensitivity; learned section balance and symmetry; not road or high-Re RANS validation."),
    "civil_solid_rotor_pad_thermal": (192, 6, "Native 3D cylindrical FV conduction and rotor material advection", "Finite solid rotor/hub/sector pads, contact heat and cooling schedule, exact annular and sector volumes/area, local/global thermal energy, independent insulated uniform heating and space/time sensitivity; no braking rating."),
    "burgers_fixed_wall_conservative": (192, 6, "PINNeAPPle conservative nodal flux SSPRK2 fixed-wall Burgers", "Independent substep flux, discrete physical/artificial energy and RK defect, generalized Cole-Hopf, separate space/time convergence; grouped initial conditions/viscosities, learned fixed-wall constraints and energy/symmetry; not periodic operator dataset."),
    "european_log_price_call_put": (192, 6, "Native log-price European CN/Rannacher FD", "Independent analytic price/delta/gamma and old call-only comparison, payoff and recurrence replay, space/time/domain sensitivity; mathematical PDE only, no financial advice."),
    "civil_agricultural_soil_bin": (192, 6, "PINNeAPPle resolved Bekker-Wong soil-bin arc/width contact quadrature", "Independent adaptive force integral and analytic n=1 front pressure, native contact traction cap, signed shaft/translation work, angular and uniform-width sensitivity; learned stress/resultant and work consistency, no measured soil calibration."),
    "civil_axisymmetric_compression_coupon": (192, 6, "Native sparse 3×3-quadrature axisymmetric Q4 solid elasticity", "True hoop strain and axis regularity, exact uniform compression, applied force and energy replay, meridian mesh sensitivity; no qualification."),
    "civil_stationary_flow_distributor": (192, 6, "PINNeAPPle 3D staggered stationary Stokes finite volume", "Native geometric face continuity, pressure work and momentum, independent straight rectangular duct exact flow, grid sensitivity, learned section-integrated flux and mirror symmetry; no rotating stage, compression or experimental qualification."),
    "civil_stationary_air_utility": (192, 6, "Native implicit midpoint ideal gas and radial wall FV", "Civil utility prescribed flow, energy/EOS and wall recurrence, analytical blowdown and independent space/time convergence; no rotor or pressure-vessel qualification."),
    "civil_porous_screen_bank": (192, 6, "PINNeAPPle conservative stationary porous Darcy FV", "Independent signed mass, face conductance and pressure-work replay, pressure bounds, exact full-width series resistance and mesh sensitivity; learned pressure-to-face continuity and velocity consistency, not rotating machinery or experimental validation."),
    "civil_stationary_building_box": (192, 6, "PINNeAPPle 3D C3D8I compatible solid FE", "Hollow building-member mesh, independent beam limit, force/moment, strain-energy and boundary checks; no structural certification."),
    "civil_stationary_duct_coupon": (192, 6, "PINNeAPPle staggered 3D Stokes finite volume", "Native local face continuity, momentum and viscous work; manufactured sinusoidal empty-duct limit, spatial sensitivity, and learned speed and mirror checks; fixed civilian lab coupon only."),
    "civil_ipm_period_loss": (192, 6, "Native conformal nonlinear V-IPM P1 moving-band full-period FEA", "Independent weak/energy/current/divergence, Maxwell-dq/virtual-work torque, active copper I²R and first-harmonic iron catalogue replay with extrapolation gates; no calibrated efficiency or rated performance."),
    "civil_finite_eddy_coupon": (192, 6, "PINNeAPPle finite circular coupon MQS FV", "Complex power/passivity, independent skin-depth solution, same-mesh intact/air reference, mesh/air-box sensitivity, learned complex current and Joule consistency; no instrument calibration or detection qualification."),
    "civil_resolved_pcb_junction": (192, 6, "PINNeAPPle resolved PCB package 3D anisotropic conduction FV", "Explicit die/attach/solder/leadframe/board and via geometry, dimensional conductance- and heat-flow ledger, analytical layered resistance and mesh sensitivity; no measured calibration or cabinet CFD."),
    "civil_solid_bolted_joint": (192, 6, "Native CalculiX 3D solid pretension and face contact", "Native interface and seat force balance, shear Coulomb bound, actual pre-tension, stress resultant and geometric mesh convergence; no thread, bearing, tool tightening or joint qualification."),
    "civil_curved_particle_bend": (192, 6, "PINNeAPPle developed curved Stokes P1 plus dilute parcels", "Independent pressure-work, mass and particle first-event ledgers, straight Poiseuille limit, mesh/particle/time sensitivity; no turbulence, calibrated erosion or service qualification."),
    "civil_stationary_s809_low_re": (192, 6, "PINNeAPPle fixed civil S809 low-Re mixed FEM", "Native weak momentum/continuity/energy and no-slip, independent annular creeping Couette analytic limit and mesh/wall grading sensitivity; separate from high-Re air and no qualification."),
    "civil_spm_servo_magnetic": (192, 6, "PINNeAPPle refined nonlinear moving-band P1 magnetostatics", "Native nonlinear weak/energy/normal-flux continuity, slot current and active copper loss, Maxwell annuli and virtual work and analytic wire limit; no motor qualification."),
    "steel_footbridge_frame": (192, 6, "PINNeAPPle 3D elastic frame FE", "Native dimensional force and moment, static energy and modal residual/orthogonality, independent simple beam and longitudinal mesh sensitivity; no design certification."),
    "plate_fin_heatsink_conjugate": (192, 6, "PINNeAPPle 3D solid-air conjugate thermal FV", "Independent heat, resolved duct momentum and volume flux, exact rectangular pressure loss and constant-h fin limit; separate spatial mesh sensitivities, no component qualification."),
    "civil_water_distribution_eps": (192, 6, "PINNeAPPle pressure-dependent hydraulic graph EPS", "Independent native dimensional continuity, head loss/pump curve, power balance and tank inventory, flow-cycle nullspace snapshot and time/graph sensitivity; no field qualification."),
    "steam_pipe_insulation_multilayer": (192, 6, "PINNeAPPle nonlinear solid thermal FV", "Independent native local and global heat balance, exact logarithmic conduction limit, separate mesh and time sensitivities; no experimental qualification."),
    "civil_pump_meridional_npsh": (192, 6, "PINNeAPPle axisymmetric mixed RT0 meridional flow", "Conservative local/section flow and variational stationarity, prescribed Euler-work head and vapor margin, straight annular analytic limit and spatial convergence; no resolved cavitation/NPSH3."),
    "civil_water_main_transient": (192, 6, "PINNeAPPle conservative acoustic FV", "Civil elevated single-liquid transient; independent dimensional mass/momentum/acoustic energy ledger, benign characteristic limit and grid/time sensitivity; no pressure safety certification."),
    "civil_formed_head_vessel": (192, 6, "PINNeAPPle formed-head axisymmetric Q4", "Native full meridional traction and force/energy balance, independent Lamé midsection and mesh sensitivity; no rating or qualification"),
    "shell_tube_cooler_baffled": (192, 6, "PINNeAPPle sparse conservative shell-tube FV graph", "Independent row/compartment energy and flow/area closure, geometric tube/baffle layout, correlation pressure provenance, mesh/time sensitivity; no resolved CFD or certification."),
    "layered_biot_2d": (192, 6, "PINNeAPPle sparse coupled plane-strain triangular Biot FE", "Independent strain/stress, force/moment, local Darcy and fluid-content recurrence; homogeneous Terzaghi limit and mesh/time sensitivity; no 3D field qualification"),
    "layered_compositional_2d": (192, 6, "PINNeAPPle 2D compressible binary FV", "Independent pressure-volume/phase law, signed Darcy fluxes, component mole and sensible thermal recurrence; mesh/time sensitivity, actual PVT and field qualification required"),
    "civil_virtual_pulse_echo_3d": (192, 6, "PINNeAPPle 3D scalar pressure FV", "Finite aperture paired raw defect/reference/mismatch traces, damped derivative-energy and work replay, numerical time-of-flight/dispersion/reflection proxy; actual elastic/transducer/material qualification required"),
    "metal_hatch_additive": (192, 6, "PINNeAPPle 3-D graded hatch enthalpy FV", "Independent segment mass, sensible/latent inventory, dynamic face exposure, cellwise recurrence and laser-domain integral; mesh/time sensitivity and actual material verification required"),
    "sheet_three_tool_bending_frictionless": (192, 6, "CalculiX three-tool frictionless contact", "Distinct zero-friction domain; native force/moment, complete withdrawal, datum closure; do not transfer accuracy to frictional contact"),
    "sheet_three_tool_bending": (192, 6, "CalculiX three-tool frictional contact", "Native loaded/unloaded sheet and three-tool reactions, calibrated weak datum ceiling, geometric clearance and plastic strain; independent reference and mesh/time sensitivity; material calibration outstanding"),
    "binary_phase_heat_treatment_refined": (192, 6, "PINNeAPPle 2D coupled thermal/latent FV", "Full-section four-film boundary heat, sensible and latent energy/kinetics and binary phase closure; independent mesh/time and calibrated material validation required"),
    "metal_rolling_bite_refined": (192, 6, "CalculiX DC3D8 + nonlinear paired C3D8 contact", "Full cross-section two-roll contact, two-face sensible heat, force closure, independent mesh/time sensitivity and calibrated material/rolling geometry still required"),
    "axisymmetric_pipe_integrity": (192, 6, "PINNeAPPle moving annular thermal FV and axisymmetric thermoelastic Q4 FEM", "Native mass/heat/recurrence and pressure/thermal FE traction, initial geometry-only split, constitutive and mesh/time sensitivity; measured material and industrial qualification required"),
    "integrated_pipe_integrity": (128, 6, "PINNeAPPle coupled FV + Lamé", "Independent fluid mass, sensible heat, corrosion wall removal, pressure traction and prescribed-cycle index checks; actual materials/well loading and industrial validation required"),
    "layered_biot_consolidation": (192, 5, "PINNeAPPle coupled linear Biot FV", "Native harmonic Darcy flux, fluid content, total force/effective stress and displacement compatibility; Terzaghi analytical limit and mesh/time convergence; no field qualification"),
    "thermal_gas_liquid_flowline": (192, 6, "PINNeAPPle variable-area thermal total-energy FV", "Independent EOS volume/caloric closure, signed boundary flux, area/gravity/drag impulses, fluid and wall thermal energy; mesh/time sensitivity, measured PVT and heat transfer required"),
    "transient_gas_liquid_flowline": (128, 6, "PINNeAPPle 1-D isothermal Rusanov", "Native two-phase mass and momentum, EOS and boundary/source replay; slip, transient correlations, heat and field validation required"),
    "binary_compositional_displacement": (192, 5, "PINNeAPPle binary flash Darcy/thermal FV", "Native phase and component transport/thermal conservation, closed Darcy rate and outlet pressure; independent material data, EOS and resolution required"),
    "reservoir_layered_history_match": (192, 6, "PINNeAPPle 3-D anisotropic TPFA/upwind FV", "Independent local pressure and water/oil recurrence, fixed physical support observations, cross-grid inverse fit and locked changed-control forecast; field/PVT/geology validation required"),
    "reservoir_history_match_fv": (128, 6, "PINNeAPPle 2-D TPFA/FV", "Independent pressure and phase ledger, forward field accuracy; separate calibration-only history fit and untouched future; geological/PVT and field data validation required"),
    "civil_virtual_pulse_echo": (128, 5, "PINNeAPPle 2D heterogeneous acoustic FDTD", "Native paired reference traces, discrete source work/energy, measured feature domains and independent mesh/time/probe/material validation; no field detection claim"),
    "machining_tool_holder_3d": (192, 6, "PINNeAPPle 3-D solid insert/holder FV", "Independent cell/contact/conservation, variable duty and local wear censoring, causal sensor replay; numerical mesh/time and measured material validation required"),
    "machining_tool_wear": (128, 6, "PINNeAPPle FV + lumped holder", "Independently reconstructed thermal, wear, cycle and sensor history; distinct material/condition/operational regime and industrial wear validation required"),
    "metal_layerwise_additive": (128, 5, "PINNeAPPle 3D activation enthalpy FV", "Layer activation sensible enthalpy, exact domain Gaussian absorption, thermal losses, latent heat and peak phase/duration bounds; independent material and mesh/time convergence"),
    "multipass_welding_deposited": (160, 6, "PINNeAPPle activated 3-D enthalpy FV + sectional fibres", "Replay activation mass/energy, source and exposed faces, phase/thermal exposure, solid reset and weighted section force/moments; experimental material and full tensor validation required"),
    "multipass_welding_section": (128, 6, "PINNeAPPle 3-D FV + section fibres", "Normalized moving heat input, thermal replay and section force/moment/constitutive closure; measured metallurgy and full tensor compatibility outside scope"),
    "sheet_punch_springback": (128, 5, "CalculiX", "Native clamped sheet finite-strain punch loading, release clearance, force/moment and plastic strain; independent material/mesh verification required"),
    "refractory_recession_rz": (192, 6, "PINNeAPPle moving annular r-z FV", "Independently replayed nonmatching shared axial flux, local conduction/recession/remap and per-column threshold/censoring; no plant life validation"),
    "refractory_recession_life": (128, 6, "PINNeAPPle radial moving FV", "Conservative conduction, material-loss enthalpy, native recession and censoring closure; independent geometry/time refinement and measured degradation parameters required"),
    "binary_phase_heat_treatment": (128, 5, "PINNeAPPle thermal FV + binary Gibbs", "Exact binary Gibbs convex hull, solute/sensible energy closure and temperature/fraction bounds; independent material data, transformation kinetics and resolution convergence required"),
    "steel_casting_graded": (192, 6, "PINNeAPPle graded 3-D enthalpy FV", "Independent variable-volume storage, face-by-face cooling and advective flux closure, equilibrium phase. Mesh/time convergence and measured material/cooling data."),
    "steel_continuous_casting": (160, 6, "PINNeAPPle 3-D FV", "Enthalpy/latent heat and independently reconstructed zoned boundary-energy closure; phase-temperature bounds, axial/transverse and time refinement; measured steel-grade/cooling data needed"),
    "metal_rolling_bite": (128, 5, "CalculiX", "Sequential transient film cooling and finite-strain contact; energy/force checks, mesh/time refinement, independently calibrated steel data; not continuous rolling"),
    "exchanger_cht": (128, 5, "OpenFOAM", "CHT temperature and regional energy balance; mesh/time-step sensitivity"),
    "exchanger_double_pipe_refined": (192, 6, "OpenFOAM", "CHT region flux continuity, fluid/solid energy balance, mesh/time-step convergence"),
    "iron_reduction_axisymmetric": (192, 6, "PINNeAPPle annular r-z FV", "Independent native species/energy with wall heat, uniform radial limit and space/time refinement; experiment and kinetics validation still required"),
    "iron_reduction_shaft": (128, 5, "PINNeAPPle 1-D FV", "Fe/O/H/C/N and energy inventory/boundary closure; species bounds; axial/time refinement, independent reaction thermochemistry and experimental validation required"),
    "furnace_wall": (128, 5, "DOLFINx", "Thermal BC/energy budget and temporal/mesh sensitivity"),
    "furnace_lining": (192, 6, "DOLFINx", "Radial/axial/azimuthal resolution, energy balance, experimental refractory properties"),
    "drill_pipe": (128, 4, "CalculiX", "Force balance, stress/displacement, mesh and independent load cases"),
    "drill_tool_joint": (192, 5, "CalculiX", "Force/torque scope, stress concentration mesh convergence, applied-load and support checks"),
    "automotive_impact": (96, 4, "CalculiX", "Time integration convergence, energy, momentum/contact, no safety ratings"),
    "automotive_crash_box": (128, 4, "CalculiX", "Energy/momentum/contact and independent time-step/mesh convergence; elastic component only"),
    "automotive_full_car_impact": (128, 4, "CalculiX", "Early-contact energy/momentum/contact; independent mesh/time-step and material verification; no crashworthiness claims"),
    "oil_reservoir": (192, 5, "OPM Flow", "Component mass conservation, pressure/saturation bounds and time/grid sensitivity"),
    "oil_reservoir_corner_point": (256, 6, "OPM Flow", "Corner-point cell acceptance, well/phase mass balance and time/grid convergence; independent geology"),
    "civil_hull_panel": (128, 4, "CalculiX", "Hydrostatic load and structural force equilibrium; mesh refinement"),
    "civil_stiffened_hull_panel": (192, 5, "CalculiX", "Force equilibrium, stress and deformation on native mesh, local refinement and uncertainty"),
    "civil_full_ship_axial_refined": (128, 5, "Native CalculiX C3D8 axial subdivision", "Full native force/moment, independent element work/reaction, physical mass and axial sensitivity; sampled LPM is not full-field equilibrium."),
    "civil_full_ship": (128, 5, "CalculiX", "Supported hull force/moment balance, hull-girder/plate mesh convergence and independent load cases"),
    "elastoplastic_coupon": (128, 5, "CalculiX", "Load/unload force, permanent strain and independently measured plastic work/material data"),
    "elastoplastic_profiled_coupon": (192, 5, "CalculiX", "Free unload, native integration-point PEEQ, instability exclusion, material calibration and mesh sensitivity"),
    "civil_aerospace_ground_storage": (128, 5, "CalculiX", "Stationary ground thermal jacket only; analytic annulus agreement, BC/energy and mesh sensitivity"),
}

PROFILES = ("smoke", "research", "large")


def profile_parameters(case: str, profile: str) -> dict:
    """Return deterministic starting budgets, overridable before case generation."""
    if case not in CASE_BUDGETS:
        raise ValueError(f"Unknown campaign {case!r}")
    if profile not in PROFILES:
        raise ValueError(f"Unknown campaign profile {profile!r}")
    if profile == "smoke":
        return {}
    n, k, _, _ = CASE_BUDGETS[case]
    if profile == "research":
        return dict(geometries=n, conditions=k, epochs=300, width=64,
                    code=32, attention_layers=2, ensemble_heads=8,
                    holdout_fraction=.30, locked_fraction=.50, lr=.001,
                    batch_designs=2, seed=1729)
    return dict(geometries=4*n, conditions=k+2, epochs=600, width=128,
                code=64, attention_layers=3, ensemble_heads=12,
                holdout_fraction=.30, locked_fraction=.50, lr=.0007,
                batch_designs=2, seed=1729)


def plan_details(case: str, profile: str, config) -> dict:
    """Compute the exact planned design/group counts with the native split rule."""
    from dataclasses import asdict

    _, _, solver, required = CASE_BUDGETS[case]
    n, conditions = config.geometries, config.conditions
    held = min(max(1, round(n * config.holdout_fraction)), n-1)
    locked = round(held * config.locked_fraction)
    groups = {"train": n-held, "validation": held-locked, "locked": locked}
    return {
        "case": case, "profile": profile, "native_solver": solver,
        "configuration": asdict(config), "native_designs": n*conditions,
        "geometry_groups": groups,
        "native_design_counts": {k: v*conditions for k,v in groups.items()},
        "required_outputs": ["native inputs/fields/provenance", "hashed dataset and split",
                             "model checkpoint/card", "locked predictions/ensemble spread",
                             "VeriPhysics report", "3D evidence and Blender when requested"],
        "quality_requirements_not_implied_by_budget": required,
        "independent_work_remaining": [
            "mesh/time-step convergence and independent reference data for applicable physics",
            "calibrated UQ on independent validation conditions, not ensemble spread alone",
            "locked out-of-geometry field agreement, OOD and compare with baseline",
        ],
        "admission": "All planned native cases must complete and pass their screens; no partial training, fabricated or clipped labels.",
        "selection": "Predeclare seed and split. Validation only for selection; locked cases reserved for final reporting.",
        "state": "plan_only", "production_approved": False,
        "warning": "A larger dataset and model do not guarantee best accuracy. No solver or training has been executed by this plan.",
    }
