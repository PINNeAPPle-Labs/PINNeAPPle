/Users/yanbarros/Documents/GitHub/pinneapple-labs/PINNeAPPle/docs/dev/CATALOGO_METODOS.mdrtir de `pinneapple_catalog/methods.py` e dos testes. Não editar à mão: rode o script de novo.

**Regra (D5 de `PEDIDOS_2026-09-24.md`):** ✅ = existe teste que compara o método com uma referência independente (solução fechada, solução manufaturada, valor publicado ou tabelado), na mesma função de teste. 🟡 = há teste, mas nenhum compara com referência. ⚪ = nenhum teste encontrado. Só ✅ entra na lista oficial (`validated_methods()`). O resto fica **pendente: paper + benchmark**; nenhum código foi apagado.

Referências: "no código" = já citadas no docstring do módulo; "adicionadas" = fonte canônica incluída no catálogo porque o código não citava nada. Todo arXiv foi conferido contra o título em 2026-09-24.

| Categoria | ✅ | 🟡 | ⚪ |
|---|---|---|---|
| A. Solvers (S) | 36 | 13 | 1 |
| B. Métodos de treino (T) | 6 | 18 | 2 |
| C. Equações físicas (E) | 56 | 15 | 2 |
| D. Problemas físicos (P) | 31 | 38 | 1 |

## A. Solvers (S)

### S1 — Finite differences 1D/2D/3D
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_solvers/test_fdm_robin.py::test_robin_heat_transient_relaxes_to_same_steady_state`; `PINNeAPPle/tests/pinneapple_solvers/test_fdm_robin.py::test_robin_poisson_matches_analytical_linear_profile`
- **Código:** `pinneapple_simulation/numerical_solvers/fdm.py`, `pinneapple_simulation/numerical_solvers/fdm3d.py`
- **Referências adicionadas:** LeVeque, Finite Difference Methods for Ordinary and Partial Differential Equations, SIAM, 2007

### S2 — Finite elements (linear) + nonlinear beam FEM
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_flow_runtime.py::test_trust_card_with_a_source_and_boundary_dirichlet`; `PINNeAPPle/tests/test_meshless.py::test_helmholtz_on_the_disk_and_heat_on_the_plate_with_a_hole`; `PINNeAPPle/tests/test_meshless.py::test_kansa_is_accurate_but_ill_conditioned` (+4)
- **Código:** `pinneapple_simulation/numerical_solvers/fem.py`, `pinneapple_simulation/numerical_solvers/nonlinear_beam_fem.py`
- **Referências adicionadas:** Hughes, The Finite Element Method: Linear Static and Dynamic FEA, Dover, 2000 · Zienkiewicz, Taylor & Zhu, The Finite Element Method: Its Basis and Fundamentals, 7th ed., 2013

### S3 — Finite volumes
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_design_studies.py::test_heatsink_fidelities_agree_and_torch_matches_numpy`; `PINNeAPPle/tests/test_solver_exact_solutions_batch3.py::test_fvm_diffusion_decays_the_first_mode_at_the_exact_rate`
- **Código:** `pinneapple_simulation/numerical_solvers/fvm.py`
- **Referências adicionadas:** Versteeg & Malalasekera, An Introduction to Computational Fluid Dynamics: The Finite Volume Method, 2nd ed., Pearson, 2007 · LeVeque, Finite Volume Methods for Hyperbolic Problems, Cambridge University Press, 2002

### S4 — Spectral (Fourier pseudo-spectral)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_gradient_backends_agree_laplace_2d`; `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_gradient_backends_agree_reaction_diffusion_2d`; `PINNeAPPle/tests/test_solver_exact_solutions_batch3.py::test_spectral_poisson_is_exact_for_a_fourier_mode`
- **Código:** `pinneapple_simulation/numerical_solvers/spectral.py`
- **Referências adicionadas:** Trefethen, Spectral Methods in a numerical-computing environment, SIAM, 2000 · Canuto, Hussaini, Quarteroni & Zang, Spectral Methods: Fundamentals in Single Domains, Springer, 2006

### S5 — Lattice Boltzmann D2Q9 / D3Q19 (+ Smagorinsky LES)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_lab.py::test_repo_results_import_and_dataset_catalog`; `PINNeAPPle/tests/test_lbm_tunnel.py::test_force_driven_poiseuille`
- **Código:** `pinneapple_simulation/numerical_solvers/lbm.py`
- **Referências no código:** Zou & He, Phys. Fluids 9 (1997) 1591 -- pressure/velocity boundary conditions · Hou, Sterling, Chen & Doolen (1994) -- Smagorinsky LES-LBM
- **Referências adicionadas:** Krueger et al., The Lattice Boltzmann Method: Principles and Practice, Springer, 2017

### S6 — SPH / ISPH / DFSPH
- **Estado:** ⚪ sem teste
- **Código:** `pinneapple_simulation/numerical_solvers/sph.py`, `pinneapple_simulation/numerical_solvers/isph.py`, `pinneapple_simulation/numerical_solvers/dfsph.py`
- **Referências no código:** Morris, Fox & Zhu, J. Comput. Phys. 136 (1997) -- SPH viscosity · Cummins & Rudman, J. Comput. Phys. 152 (1999) 584-607 -- ISPH · Shao & Lo, Adv. Water Resour. 26 (2003) 787-800 -- ISPH · Bender & Koschier, SCA 2015 / IEEE TVCG 2017 -- DFSPH
- **Referências adicionadas:** Monaghan, Smoothed particle hydrodynamics, Rep. Prog. Phys. 68 (2005) 1703

### S7 — Meshfree RBF collocation (Kansa)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_solver_exact_solutions_batch4.py::test_kansa_converges_to_exact_solution`
- **Código:** `pinneapple_simulation/numerical_solvers/meshfree.py`
- **Referências adicionadas:** Kansa, Multiquadrics, Comput. Math. Appl. 19(8-9) (1990) 147-161

### S8 — X-TFC (IVP, PDE, subdomains)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_xtfc_pde.py::test_heat_1d_matches_closed_form_solution`; `PINNeAPPle/tests/test_xtfc_subdomain.py::test_extra_param_reuses_features_and_shifts_solution`; `PINNeAPPle/tests/test_xtfc_subdomain.py::test_stiff_chain_matches_closed_form_and_scipy` (+1)
- **Código:** `pinneapple_simulation/numerical_solvers/xtfc_ivp.py`, `pinneapple_simulation/numerical_solvers/xtfc_pde.py`, `pinneapple_simulation/numerical_solvers/xtfc_subdomain.py`
- **Referências no código:** Schiassi et al., Extreme Theory of Functional Connections, arXiv:2005.10632 · Schiassi et al., PI X-TFC for parameter discovery, arXiv:2008.05554 · Leake & Mortari, Deep Theory of Functional Connections, arXiv:1812.08625

### S9 — Discrete-time PINN / implicit Runge-Kutta Gauss-Legendre
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_discrete_time_pinn.py::test_discrete_time_rk_residual_shapes_and_zero_for_matching_data`; `PINNeAPPle/tests/test_discrete_time_pinn.py::test_registered_in_solver_registry_and_forward_runs`
- **Código:** `pinneapple_simulation/numerical_solvers/discrete_time_pinn.py`, `pinneapple_simulation/numerical_solvers/irk_gauss_legendre.py`
- **Referências no código:** Raissi et al., Physics Informed Deep Learning (Part II), arXiv:1711.10566
- **Referências adicionadas:** Raissi, Perdikaris & Karniadakis, Physics Informed Deep Learning (Part I), arXiv:1711.10561 · Hairer & Wanner, Solving Ordinary Differential Equations II: Stiff and DAE Problems, 2nd ed., Springer, 1996

### S10 — Stiff kinetics ODE
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_xtfc_subdomain.py::test_stiff_chain_matches_closed_form_and_scipy`
- **Código:** `pinneapple_simulation/numerical_solvers/stiff_kinetics_ode.py`
- **Referências adicionadas:** Hairer & Wanner, Solving Ordinary Differential Equations II: Stiff and DAE Problems, 2nd ed., Springer, 1996

### S11 — TVD advection
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_solver_exact_solutions_batch3.py::test_tvd_advection_second_order_on_smooth_data_and_no_new_extrema`
- **Código:** `pinneapple_simulation/numerical_solvers/tvd_advection.py`
- **Referências adicionadas:** Harten, High resolution schemes for hyperbolic conservation laws, J. Comput. Phys. 49 (1983) 357-393 · Sweby, High resolution schemes using flux limiters, SIAM J. Numer. Anal. 21(5) (1984) 995-1011

### S12 — Immersed boundary (FDM)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_immersed_boundary_fdm.py::test_channel_flow_rate_equals_the_inlet_flux_at_every_cross_section`
- **Código:** `pinneapple_simulation/numerical_solvers/immersed_boundary_fdm.py`
- **Referências adicionadas:** Peskin, The immersed boundary method, Acta Numerica 11 (2002) 479-517 · Mittal & Iaccarino, Immersed boundary methods, Annu. Rev. Fluid Mech. 37 (2005) 239-261

### S13 — Beam BVP FDM / 3D elasticity FDM
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_solver_exact_solutions_batch3.py::test_beam_bvp_is_second_order`; `PINNeAPPle/tests/test_solver_exact_solutions_batch3.py::test_beam_bvp_matches_textbook_deflections`
- **Código:** `pinneapple_simulation/numerical_solvers/beam_bvp_fdm.py`, `pinneapple_simulation/numerical_solvers/elasticity3d_fdm.py`
- **Referências adicionadas:** Timoshenko & Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970 · LeVeque, Finite Difference Methods for Ordinary and Partial Differential Equations, SIAM, 2007

### S14 — Eddy current FDM
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_eddy_current_fdm_coil_field_matches_loop_formula`; `PINNeAPPle/tests/test_maxwell_checks.py::test_eddy_current_and_frequency_kinds`; `PINNeAPPle/tests/test_presets.py::test_eddy_fdm_block_solve_equals_complex_solve_and_dodd_deeds_limits` (+1)
- **Código:** `pinneapple_simulation/numerical_solvers/eddy_current_fdm.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999

### S15 — Bekker-Wong terramechanics
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_bekker_wong_terramechanics_satisfying_solution_gives_zero_residual`
- **Código:** `pinneapple_simulation/numerical_solvers/bekker_wong.py`, `pinneapple_simulation/particle_dynamics/terramechanics.py`
- **Referências no código:** Wong 1978
- **Referências adicionadas:** Bekker, Introduction to Terrain-Vehicle Systems, University of Michigan Press, 1969 · Wong, Theory of Ground Vehicles, Wiley, 1978 (4th ed. 2008)

### S16 — N-body (REBOUND)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_flow_runtime.py::test_trust_card_with_a_source_and_boundary_dirichlet`; `PINNeAPPle/tests/test_nbody_rebound.py::test_cr3bp_l4_stays_fixed_in_rotating_frame`
- **Código:** `pinneapple_simulation/numerical_solvers/nbody_rebound.py`
- **Referências no código:** Rein & Liu, REBOUND, Astron. Astrophys. 537 (2012) A128

### S17 — JAX-CFD
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_jax_cfd_solver.py::test_jax_cfd_registered_in_registry`; `PINNeAPPle/tests/test_jax_cfd_solver.py::test_jax_cfd_solver_raises_clear_error_when_missing`; `PINNeAPPle/tests/test_jax_cfd_solver.py::test_registry_build_returns_working_solver`
- **Código:** `pinneapple_simulation/numerical_solvers/jax_cfd_solver.py`
- **Referências no código:** Dresdner et al., Learning to correct spectral methods, arXiv:2207.00556
- **Referências adicionadas:** Kochkov et al., Machine learning accelerated CFD, PNAS 118(21) (2021), arXiv:2102.01010

### S18 — Particle dynamics: rigid body, MPM, molecular dynamics
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_bekker_wong_robust.py::test_invalid_inputs_raise`; `PINNeAPPle/tests/test_bekker_wong_robust.py::test_non_integer_sinkage_exponent_converges`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_mpm_simulator` (+10)
- **Código:** `pinneapple_simulation/particle_dynamics/`
- **Referências no código:** Stomakhin et al., A material point method for snow simulation, ACM TOG 32(4) (2013) · Hu et al., A moving least squares material point method, ACM TOG 37(4) (2018) · Swope, Andersen, Berens & Wilson, J. Chem. Phys. 76 (1982) 637 -- velocity Verlet
- **Referências adicionadas:** Featherstone, Rigid Body Dynamics Algorithms, Springer, 2008

### S19 — Signal decomposition: CEEMDAN, EEMD, VMD, HHT, SSA, SST, STL, FFT, wavelet
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_solver_registry_build`; `PINNeAPPle/tests/test_solar_cycle.py::test_eemd_small_ensemble_reconstructs_on_average`
- **Código:** `pinneapple_simulation/numerical_solvers/ceemdan.py`, `pinneapple_simulation/numerical_solvers/eemd.py`, `pinneapple_simulation/numerical_solvers/vmd.py`, `pinneapple_simulation/numerical_solvers/hilbert_huang.py`, `pinneapple_simulation/numerical_solvers/ssa.py`, `pinneapple_simulation/numerical_solvers/sst.py`, `pinneapple_simulation/numerical_solvers/stl.py`, `pinneapple_simulation/numerical_solvers/fft.py`, `pinneapple_simulation/numerical_solvers/wavelet.py`
- **Referências no código:** Torres et al., CEEMDAN, ICASSP 2011 · Wu & Huang, EEMD, Adv. Adapt. Data Anal. 1(1) (2009) · Dragomiretskiy & Zosso, Variational Mode Decomposition, IEEE TSP 62(3) (2014)
- **Referências adicionadas:** Huang et al., The empirical mode decomposition and the Hilbert spectrum, Proc. R. Soc. A 454 (1998) 903-995 · Golyandina, Nekrutkin & Zhigljavsky, Analysis of Time Series Structure: SSA and Related Techniques, 2001 · Daubechies, Lu & Wu, Synchrosqueezed wavelet transforms, Appl. Comput. Harmon. Anal. 30 (2011) 243-261 · Cleveland et al., STL: a seasonal-trend decomposition procedure based on loess, J. Off. Stat. 6(1) (1990) · Cooley & Tukey, Math. Comput. 19 (1965) 297-301 -- FFT · Mallat, A Wavelet Tour of Signal Processing, 3rd ed., Academic Press, 2009

### S20 — Co-simulation (graph + engine, algebraic loops by Tarjan SCC)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_cosim_analytical_node`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_cosim_blackbox_node`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_cosim_graph_and_engine` (+8)
- **Código:** `pinneapple_systems/cosimulation/`
- **Referências adicionadas:** Gomes et al., Co-simulation: a survey, ACM Comput. Surv. 51(3) (2018) · Tarjan, Depth-first search and linear graph algorithms, SIAM J. Comput. 1(2) (1972) 146-160

### S21 — Digital twin state estimation: KF/EKF/UKF/EnKF, prognostics, signal reconstruction
- **Estado:** 🟡 testado, sem referência
- **Revisão manual:** the only 'reference' hit is an OPC-UA live-stream test; no state-estimation result is compared with an independent reference
- **Evidência:** `PINNeAPPle/tests/test_cooled_part_twin.py::test_voxels_and_passages_of_a_plate`; `PINNeAPPle/tests/test_digital_twin_streams_scada_live.py::test_opcua_stream_reads_real_values_from_a_real_server`; `PINNeAPPle/tests/test_telemetry_conditioning.py::test_first_order_filter_matches_closed_form_step_response_with_irregular_sampling`
- **Código:** `pinneapple_systems/digital_twin/`, `pinneapple_neural/architectures/classical_ts/`
- **Referências adicionadas:** Kalman, A new approach to linear filtering and prediction problems, J. Basic Eng. 82 (1960) 35-45 · Julier & Uhlmann, Unscented filtering and nonlinear estimation, Proc. IEEE 92(3) (2004) 401-422 · Evensen, Sequential data assimilation with a nonlinear QG model, J. Geophys. Res. 99(C5) (1994) 10143 · Simon, Optimal State Estimation, Wiley, 2006

### S22 — 1D process components (pipe network, transient pipe, heat exchanger, valve, reaction, polytropic path, compressor map)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_advection_dispersion_reaction_solver`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_process_component_exceptions`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_transient_pipe` (+9)
- **Código:** `pinneapple_systems/process_components/`
- **Referências no código:** PennWell 2003 (compressor similarity map)
- **Referências adicionadas:** Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, 7th ed., Wiley, 2011 · White, Fluid Mechanics, 7th ed., McGraw-Hill, 2011 · IEC 60534-2-1 / ANSI/ISA-75.01.01 -- control valve sizing · Schultz, The polytropic analysis of centrifugal compressors, J. Eng. Power 84(1) (1962) 69-82 · Bell, Wronski, Quoilin & Lemort, CoolProp, Ind. Eng. Chem. Res. 53(6) (2014) 2498-2508

### S23 — Explicit equation-system solver (evaluation order)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_process_component_exceptions`
- **Código:** `pinneapple_systems/process_components/explicit_equation_system.py`
- **Referências adicionadas:** Tarjan, Depth-first search and linear graph algorithms, SIAM J. Comput. 1(2) (1972) 146-160

### S24 — External solvers: OpenFOAM, FEniCS, a commercial CAE platform/CFD formats, a numerical-computing environment, Modelica/FMI, MuJoCo, Genesis, TurboDesigner
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_fmi_runner.py::test_simulate_fmu_matches_exact_solution`; `PINNeAPPle/tests/test_freecad_openfoam_pipeline.py::test_fake_templates_are_closed_and_named`
- **Código:** `pinneapple_simulation/external_solvers/`
- **Referências adicionadas:** Weller, Tabor, Jasak & Fureby, A tensorial approach to CFD, Comput. Phys. 12(6) (1998) 620-631 (OpenFOAM) · Baratta et al., DOLFINx: the next generation FEniCS problem solving environment, 2023 · Blochwitz et al., The Functional Mockup Interface, Modelica Conference 2011 · Todorov, Erez & Tassa, MuJoCo, IROS 2012

### S25 — Causal telemetry conditioning (Hampel one-step, rate limit, first-order filter, gaps)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_telemetry_conditioning.py::test_first_order_filter_matches_closed_form_step_response_with_irregular_sampling`
- **Código:** `pinneapple_systems/digital_twin/conditioning.py`
- **Referências no código:** Hampel, The influence curve and its role in robust estimation, J. Am. Stat. Assoc. 69 (1974) 383-393 · Pearson, Outliers in process modeling and identification, IEEE Trans. Control Syst. Technol. 10(1) (2002) 55-63

### S26 — 2D shallow-water finite volumes (MUSCL + HLL, wet/dry, walls, gates, virtual sensors, health checks)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_shallow_water_fv.py::test_ritter_dry_bed_dam_break`
- **Código:** `pinneapple_simulation/numerical_solvers/shallow_water_fv.py`
- **Referências adicionadas:** Toro, Shock-Capturing Methods for Free-Surface Shallow Flows, Wiley, 2001 · Ritter, Die Fortpflanzung der Wasserwellen, Z. Vereines Deutscher Ingenieure 36 (1892) 947-954 · Stoker, Water Waves, Interscience, 1957 (wet-bed dam break)

### S27 — ETDRK4 exponential integrator for stiff semilinear PDEs (contour phi-functions, blow-up guard)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_rea_harvest_numerics.py::test_etdrk4_blowup_is_detected_not_returned_as_data`; `PINNeAPPle/tests/test_rea_harvest_numerics.py::test_etdrk4_burgers_against_cole_hopf_exact_solution`; `PINNeAPPle/tests/test_rea_harvest_numerics.py::test_etdrk4_complex_linear_part_dispersion_closed_form` (+2)
- **Código:** `pinneapple_simulation/numerical_solvers/etdrk4.py`
- **Referências no código:** Cox & Matthews, Exponential time differencing for stiff systems, J. Comput. Phys. 176 (2002) 430-455 · Kassam & Trefethen, Fourth-order time-stepping for stiff PDEs, SIAM J. Sci. Comput. 26(4) (2005) 1214-1233

### S28 — Stable fluids 2D (semi-Lagrangian advection, spectral projection, vorticity confinement)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_rea_harvest_numerics.py::test_stable_time_step_closed_forms`; `PINNeAPPle/tests/test_rea_harvest_numerics.py::test_taylor_green_viscous_decay_converges_to_exact_solution`
- **Código:** `pinneapple_simulation/numerical_solvers/stable_fluids.py`
- **Referências no código:** Stam, Stable fluids, SIGGRAPH 1999, 121-128 · Fedkiw, Stam & Jensen, Visual simulation of smoke, SIGGRAPH 2001, 15-22
- **Referências adicionadas:** Taylor & Green, Mechanism of the production of small eddies from large ones, Proc. R. Soc. A 158 (1937) 499-521

### S29 — 2-D A_z magnetostatics, P1 FEM with Newton (nonlinear B-H, magnets, (anti-)periodic constraints)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_fem3d.py::test_uniform_field_is_exact`; `PINNeAPPle/tests/test_motor_magnetics.py::test_round_wire_matches_amperes_law_and_converges_second_order`
- **Código:** `pinneapple_simulation/electromagnetics/fem.py`, `pinneapple_simulation/electromagnetics/mesh.py`, `pinneapple_simulation/electromagnetics/materials.py`
- **Referências adicionadas:** Jin, The Finite Element Method in Electromagnetics, 3rd ed., Wiley-IEEE Press, 2014 · Brauer, Simple equations for the magnetization and reluctivity curves of steel, IEEE Trans. Magn. 11(1) (1975) 81

### S30 — Time-harmonic 2-D eddy currents (A_z, solid conductors with imposed net currents)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_motor_magnetics.py::test_skin_effect_in_round_wire_matches_bessel_solution`
- **Código:** `pinneapple_simulation/electromagnetics/eddy.py`
- **Referências adicionadas:** Jin, The Finite Element Method in Electromagnetics, 3rd ed., Wiley-IEEE Press, 2014

### S31 — Surface-PM machine model: Maxwell-stress and co-energy torque, cogging, back-EMF, losses
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_motor_magnetics.py::test_slotless_spm_torque_and_gap_field_match_subdomain_solution`
- **Código:** `pinneapple_simulation/electromagnetics/machine.py`, `pinneapple_simulation/electromagnetics/postprocess.py`
- **Referências adicionadas:** Arkkio, Analysis of induction motors based on the numerical solution of the magnetic field and circuit equations, Acta Polytechnica Scandinavica 59 (1987) · Zhu, Howe, Bolte & Ackermann, Instantaneous magnetic field distribution in brushless permanent magnet DC motors, IEEE Trans. Magn. 29(1) (1993) 124-135

### S32 — 2-D electrostatics, P1 FEM (capacitance from field energy)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_coax_capacitance_fem_second_order`; `PINNeAPPle/tests/test_em_core.py::test_parallel_plate_two_dielectrics_exact_on_any_mesh`
- **Código:** `pinneapple_simulation/electromagnetics/electrostatics.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999 · Griffiths, Introduction to Electrodynamics, 4th ed., Cambridge University Press, 2017

### S33 — Biot-Savart integration of straight filament segments, loop and solenoid fields
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_biot_savart_polygon_converges_to_the_loop_at_second_order`; `PINNeAPPle/tests/test_em_core.py::test_finite_solenoid_helix_approaches_current_sheet`; `PINNeAPPle/tests/test_em_core.py::test_long_segment_is_the_infinite_wire_and_helmholtz_pair`
- **Código:** `pinneapple_simulation/electromagnetics/statics.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999 · Griffiths, Introduction to Electrodynamics, 4th ed., Cambridge University Press, 2017

### S34 — Mie series for dielectric and perfectly conducting spheres
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_mie_against_miepython_and_bohren_huffman`; `PINNeAPPle/tests/test_em_core.py::test_mie_limits_and_energy_conservation`
- **Código:** `pinneapple_simulation/electromagnetics/mie.py`
- **Referências no código:** Bohren & Huffman, Absorption and Scattering of Light by Small Particles, Wiley, 1983 · Wiscombe, Improved Mie scattering algorithms, Appl. Opt. 19 (1980) 1505-1509

### S35 — Fresnel coefficients and characteristic matrices of planar multilayers
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_fresnel_energy_brewster_and_tir`; `PINNeAPPle/tests/test_em_core.py::test_multilayer_matches_fresnel_and_quarter_wave_coatings`
- **Código:** `pinneapple_simulation/electromagnetics/waves.py`
- **Referências no código:** Born & Wolf, Principles of Optics, 7th ed., Cambridge University Press, 1999

### S36 — Jiles-Atherton hysteresis model (RK4 along an applied field path)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_jiles_atherton_loop_properties_and_integrator_convergence`
- **Código:** `pinneapple_simulation/electromagnetics/hysteresis.py`
- **Referências no código:** Jiles & Atherton, Theory of ferromagnetic hysteresis, J. Magn. Magn. Mater. 61 (1986) 48-60

### S37 — Dispersive media (Drude, Lorentz, Debye) and their auxiliary-differential-equation coefficients
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_em_core.py::test_dispersive_models_and_ade_coefficients`
- **Código:** `pinneapple_simulation/electromagnetics/media.py`
- **Referências no código:** Taflove & Hagness, Computational Electrodynamics: The Finite-Difference Time-Domain Method, 3rd ed., Artech House, 2005

### S38 — Maxwell physics checks of predicted fields (Gauss, Faraday, Ampere-Maxwell, continuity, Poynting, interfaces, reciprocity, passivity)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_exact_cavity_mode_passes_and_residuals_converge_at_second_order`; `PINNeAPPle/tests/test_maxwell_checks.py::test_network_reciprocity_and_passivity`; `PINNeAPPle/tests/test_maxwell_checks.py::test_phasor_plane_wave_in_a_conductor_balances_dissipation` (+1)
- **Código:** `pinneapple_physics/maxwell_checks.py`
- **Referências no código:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999 · Pozar, Microwave Engineering, 4th ed., Wiley, 2012

### S39 — Density-based topology optimisation (SIMP, filter, projection, OC, MMA; compliance, thermal, Stokes-Brinkman, machine rotor)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_topology_optimization.py::test_mma_matches_slsqp_on_svanberg_cantilever_problem`
- **Código:** `pinneapple_design/topology/`
- **Referências adicionadas:** Svanberg, The method of moving asymptotes, Int. J. Numer. Meth. Eng. 24 (1987) 359-373 · Bendsoe & Sigmund, Topology Optimization, Springer, 2003 · Borrvall & Petersson, Topology optimization of fluids in Stokes flow, Int. J. Numer. Meth. Fluids 41 (2003) 77-107

### S40 — Yee FDTD in 1-D/2-D/3-D (CPML, Courant check, Drude/Lorentz/Debye ADE, PEC/PMC/periodic/Bloch, TF/SF plane waves, DFT monitors, sub-cell averaging)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_fdtd.py::test_fdtd_reflection_matches_the_closed_form_fresnel_coefficient`; `PINNeAPPle/tests/test_fdtd.py::test_near_to_far_field_reproduces_the_dipole_closed_form`; `PINNeAPPle/tests/test_fdtd.py::test_periodic_axis_wraps_a_pulse_around` (+1)
- **Código:** `pinneapple_simulation/electromagnetics/fdtd.py`
- **Referências no código:** Taflove & Hagness, Computational Electrodynamics: The Finite-Difference Time-Domain Method, 3rd ed., Artech House, 2005 · Yee, Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media, IEEE Trans. Antennas Propag. 14(3) (1966) 302-307 · Roden & Gedney, Convolution PML (CPML), Microw. Opt. Technol. Lett. 27(5) (2000) 334-339

### S41 — Near-to-far-field transform on a closed box (FDTD radiation patterns)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_fdtd.py::test_near_to_far_field_reproduces_the_dipole_closed_form`
- **Código:** `pinneapple_simulation/electromagnetics/fdtd.py`
- **Referências no código:** Taflove & Hagness, Computational Electrodynamics: The Finite-Difference Time-Domain Method, 3rd ed., Artech House, 2005 · Balanis, Advanced Engineering Electromagnetics, 2nd ed., Wiley, 2012

### S42 — First-passage times: crossing, Kaplan-Meier, SDE Monte Carlo with Brownian bridge, Fokker-Planck survival from a PDE solution
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_dynamics_first_passage.py::test_sensitivity_to_drift_matches_the_analytic_derivative`; `PINNeAPPle/tests/test_dynamics_integration.py::test_survival_from_density_matches_the_closed_form`
- **Código:** `pinneapple_analysis/dynamics/first_passage.py`
- **Referências no código:** Kaplan & Meier, Nonparametric estimation from incomplete observations, JASA 53 (1958) 457-481 · Redner, A Guide to First-Passage Processes, Cambridge University Press, 2001 · Gardiner, Stochastic Methods, 4th ed., Springer, 2009

### S43 — Dimensional analysis: exact Buckingham pi groups, homogeneity checks, curve collapse
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_dynamics_dimensional.py::test_characteristic_scales_unique_and_ambiguous`; `PINNeAPPle/tests/test_dynamics_dimensional.py::test_cooling_curves_collapse_under_the_dimensional_scaling`; `PINNeAPPle/tests/test_dynamics_dimensional.py::test_degenerate_and_unsupported_collapse` (+15)
- **Código:** `pinneapple_analysis/dynamics/dimensional.py`
- **Referências no código:** Barenblatt, Scaling, Self-similarity, and Intermediate Asymptotics, Cambridge University Press, 1996
- **Referências adicionadas:** Buckingham, On physically similar systems, Phys. Rev. 4 (1914) 345-376

### S44 — Fisher information, Cramer-Rao bounds and optimal experimental design (D/A/E/c, Fedorov exchange)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_dynamics_fisher.py::test_c_optimal_design_for_the_crossing_time_matches_the_delta_method`; `PINNeAPPle/tests/test_dynamics_fisher.py::test_one_parameter_decay_is_best_measured_at_one_over_k`; `PINNeAPPle/tests/test_dynamics_fisher.py::test_torch_score_matches_finite_differences`
- **Código:** `pinneapple_analysis/dynamics/fisher.py`
- **Referências no código:** Fedorov, Theory of Optimal Experiments, Academic Press, 1972 · Box & Lucas, Design of experiments in non-linear situations, Biometrika 46 (1959) 77-90

### S45 — Early-warning indicators of critical slowing down (rolling variance / AC1, surrogate tests)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_dynamics_early_warning.py::test_contract_and_card`; `PINNeAPPle/tests/test_dynamics_early_warning.py::test_critical_slowing_down_bundle_and_recovery_rate`; `PINNeAPPle/tests/test_dynamics_early_warning.py::test_growing_noise_raises_variance_but_not_autocorrelation` (+10)
- **Código:** `pinneapple_analysis/dynamics/early_warning.py`
- **Referências no código:** Scheffer et al., Early-warning signals for critical transitions, Nature 461 (2009) 53-59 · Dakos et al., Methods for detecting early warnings of critical transitions in time series illustrated using simulated ecological data, PLoS ONE 7 (2012) e41010

### S46 — Koopman operator from data: exact / TLS DMD, EDMD, generator EDMD, ResDMD residuals
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_dynamics_koopman.py::test_comparison_with_state_space_regression_and_order_selection`; `PINNeAPPle/tests/test_dynamics_koopman.py::test_edmd_on_the_exact_invariant_subspace`; `PINNeAPPle/tests/test_dynamics_koopman.py::test_generator_edmd_from_derivatives` (+3)
- **Código:** `pinneapple_analysis/dynamics/koopman.py`
- **Referências no código:** Williams, Kevrekidis & Rowley, A data-driven approximation of the Koopman operator, J. Nonlinear Sci. 25 (2015) 1307-1346 · Colbrook & Townsend, Rigorous data-driven computation of spectral properties of Koopman operators for dynamical systems, Comm. Pure Appl. Math. 77 (2024) 221-283 · Gavish & Donoho, The optimal hard threshold for singular values is 4/sqrt(3), IEEE Trans. Inf. Theory 60 (2014) 5040-5053

### S47 — the GPU vendor Newton rigid-body solvers: XPBD, semi-implicit with penalty contacts, Featherstone, MuJoCo-Warp
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_newton_rigid.py::test_constant_wrench_balances_gravity_and_spins_up`; `PINNeAPPle/tests/test_newton_rigid.py::test_exact_mass_rescales_inertia`; `PINNeAPPle/tests/test_newton_rigid.py::test_pendulum_energy_is_conserved` (+4)
- **Código:** `pinneapple_simulation/external_solvers/newton_physics/runner.py`, `pinneapple_simulation/external_solvers/newton_physics/scene.py`
- **Referências adicionadas:** Newton (newton-physics/newton), Apache-2.0, built on the GPU vendor Warp · Macklin, Muller & Chentanez, XPBD: position-based simulation of compliant constrained dynamics, MIG 2016 · Featherstone, Rigid Body Dynamics Algorithms, Springer, 2008

### S48 — Lid-driven cavity by vorticity-streamfunction (local, CPU/GPU-free engine for the PICT bridge)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_pict_bridge.py::test_local_engine_matches_ghia_at_re_100`
- **Código:** `pinneapple_simulation/external_solvers/pict/local_solver.py`
- **Referências adicionadas:** Ghia, Ghia & Shin, High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method, J. Comput. Phys. 48 (1982) 387-411 -- the benchmark it is held to · Peyret & Taylor, Computational Methods for Fluid Flow, Springer, 1983

### S49 — PICT: differentiable multi-block PISO on a structured grid (external, GPU)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_pict_bridge.py::test_availability_is_a_report_not_a_crash`; `PINNeAPPle/tests/test_pict_bridge.py::test_local_engine_refuses_what_it_does_not_implement`; `PINNeAPPle/tests/test_pict_bridge.py::test_run_cavity_auto_picks_an_engine_and_says_which` (+3)
- **Código:** `pinneapple_simulation/external_solvers/pict/runner.py`, `pinneapple_simulation/external_solvers/pict/case.py`
- **Referências adicionadas:** Franz, Wei, Guastoni & Thuerey, A differentiable, GPU-accelerated multi-block PISO solver for simulation-coupled learning tasks in fluid dynamics, J. Comput. Phys. 544 (2026) 114433 · Issa, Solution of the implicitly discretised fluid flow equations by operator-splitting, J. Comput. Phys. 62 (1986) 40-65

### S50 — the GPU vendor Warp kernels: warp.fem weak forms, reverse-mode tape, zero-copy torch buffers
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_warp_backend.py::test_manufactured_solution_satisfies_its_own_laplacian`
- **Código:** `pinneapple_tools/compute_backends/warp_backend.py`
- **Referências adicionadas:** the GPU vendor Warp (the GPU vendor/warp), Apache-2.0


## B. Métodos de treino (T)

### T1 — Base trainer: AMP, gradient accumulation, auto batch size, GPU graphs, profiler
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_core_contracts.py::test_gradient_accumulation_equals_one_large_batch`; `PINNeAPPle/tests/pinneapple_neural/test_trainer_more_core_contracts.py::test_multi_restart_keeps_the_best_score`; `PINNeAPPle/tests/pinneapple_train/test_trainer_minimal.py::test_trainer_runs_one_epoch` (+10)
- **Código:** `pinneapple_neural/trainer/trainer.py`, `pinneapple_neural/trainer/hpc.py`
- **Referências adicionadas:** Micikevicius et al., Mixed Precision Training, ICLR 2018, arXiv:1710.03740 · Kingma & Ba, Adam, ICLR 2015, arXiv:1412.6980

### T2 — Distributed: DDP, FSDP, SLURM, torchrun, PowerSGD
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_hpc_and_utils_core_contracts.py::test_fsdp_and_cuda_graphs_need_an_accelerator`
- **Código:** `pinneapple_neural/trainer/distributed.py`, `pinneapple_neural/trainer/hpc.py`
- **Referências no código:** Vogels, Karimireddy & Jaggi, PowerSGD, NeurIPS 2019, arXiv:1905.13727
- **Referências adicionadas:** Li et al., PyTorch Distributed, VLDB 2020, arXiv:2006.15704 · Zhao et al., PyTorch FSDP, VLDB 2023, arXiv:2304.11277

### T3 — Causal training
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_more_core_contracts.py::test_causal_weights_follow_their_definition`
- **Código:** `pinneapple_neural/trainer/causal.py`
- **Referências no código:** Wang, Sankaran & Perdikaris, Respecting causality is all you need for training PINNs, arXiv:2203.07404

### T4 — Time marching
- **Estado:** ⚪ sem teste
- **Código:** `pinneapple_neural/trainer/time_marching.py`
- **Referências no código:** Wight & Zhao, Solving Allen-Cahn and Cahn-Hilliard equations using adaptive PINNs, arXiv:2007.04542

### T5 — Two phases Adam -> L-BFGS + L-BFGS finetune
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_lbfgs_finetune.py::test_multi_round_converges_a_toy_quadratic`; `PINNeAPPle/tests/pinneapple_neural/test_lbfgs_finetune.py::test_on_round_end_callback_invoked_correctly`; `PINNeAPPle/tests/pinneapple_neural/test_lbfgs_finetune.py::test_post_round_eval_overrides_reported_loss` (+3)
- **Código:** `pinneapple_neural/trainer/two_phase.py`, `pinneapple_neural/trainer/lbfgs_finetune.py`
- **Referências adicionadas:** Raissi, Perdikaris & Karniadakis, Physics-informed neural networks, J. Comput. Phys. 378 (2019) 686-707 · Liu & Nocedal, On the limited memory BFGS method, Math. Program. 45 (1989) 503-528

### T6 — Multi-restart
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_more_core_contracts.py::test_multi_restart_keeps_the_best_score`
- **Código:** `pinneapple_neural/trainer/multistart.py`
- **Referências:** nenhuma fonte encontrada — pendente de paper

### T7 — Adaptive residual-based collocation
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_losses_uq_collocation_core_contracts.py::test_manual_residuals_and_uniform_fallback`; `PINNeAPPle/tests/pinneapple_neural/test_trainer_losses_uq_collocation_core_contracts.py::test_resampling_follows_the_residual`
- **Código:** `pinneapple_neural/trainer/collocation.py`
- **Referências no código:** Lu et al., a reference PINN library, SIAM Rev. 63(1) (2021), arXiv:1907.04502 · Wu et al., non-adaptive and residual-based adaptive sampling for PINNs, CMAME 2023, arXiv:2207.10289

### T8 — Loss balancing: ReLoBRaLo, SoftAdapt, PCGrad, Augmented Lagrangian, Inverse Dirichlet, LR Annealing, AutoBalancer
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_lr_annealing.py::test_one_update_matches_the_closed_form`
- **Código:** `pinneapple_neural/trainer/loss_balancer.py`
- **Referências no código:** Bischof & Kraus, Multi-objective loss balancing for PINNs, arXiv:2110.09813 · Heydari et al., SoftAdapt, arXiv:1912.12355 · van der Meer, Oosterlee & Borovykh, Optimally weighted loss functions for PDEs, 2022
- **Referências adicionadas:** Yu et al., Gradient Surgery for Multi-Task Learning (PCGrad), NeurIPS 2020, arXiv:2001.06782 · Lu et al., PINNs with hard constraints for inverse design (augmented Lagrangian), arXiv:2102.04626 · Maddu et al., Inverse-Dirichlet weighting, arXiv:2107.00940 · Wang, Teng & Perdikaris, Understanding and mitigating gradient flow pathologies in physics-informed neural networks, SIAM J. Sci. Comput. 43(5):A3055 (2021), doi:10.1137/20M1318043 (LR annealing, Algorithm 1)

### T9 — Weight schedulers: SA-PINN, GradNorm, LossRatio, NTK
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_lr_annealing.py::test_unknown_method_message_mentions_lr_annealing`; `PINNeAPPle/tests/pinneapple_neural/test_lr_annealing.py::test_weight_scheduler_dispatches_lr_annealing`
- **Código:** `pinneapple_neural/trainer/weight_scheduler.py`
- **Referências no código:** McClenny & Braga-Neto, Self-Adaptive PINNs, arXiv:2009.04544 · Chen et al., GradNorm, ICML 2018, arXiv:1711.02257 · Wang, Yu & Perdikaris, When and why PINNs fail to train: an NTK perspective, arXiv:2007.14527

### T10 — Domain decomposition: XPINN, domain-decomposition PINN (D3M; not the GPU vendor's DoMINO)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_architecture_recommendation.py::test_scarce_data_no_solver_recommends_pinn`; `PINNeAPPle/tests/pinneapple_neural/test_pinn_architectures_core_contracts.py::test_xpinn_interface_loss_vanishes_for_identical_subnets`; `PINNeAPPle/tests/pinneapple_physics/test_pinn_solver_pieces_core_contracts.py::test_domino_partition_and_blending` (+1)
- **Código:** `pinneapple_neural/architectures/pinns/xpinn.py`, `pinneapple_physics/pinn_solver/domino.py`
- **Referências no código:** Li et al., D3M: a deep domain decomposition method for PDEs, arXiv:1909.12236
- **Referências adicionadas:** Jagtap & Karniadakis, Extended PINNs (XPINNs), Commun. Comput. Phys. 28(5) (2020) 2002-2041

### T11 — Inverse PINN (learnable physical parameters)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_architecture_recommendation.py::test_inverse_problem_adds_inverse_pinn_regardless_of_other_axes`; `PINNeAPPle/tests/pinneapple_neural/test_inverse_pinn_trainer.py::test_adaptive_weighting_is_still_available`; `PINNeAPPle/tests/pinneapple_neural/test_inverse_pinn_trainer.py::test_default_weighting_is_equal_and_fixed` (+7)
- **Código:** `pinneapple_neural/trainer/inverse_pinn.py`
- **Referências adicionadas:** Raissi, Perdikaris & Karniadakis, Physics-informed neural networks, J. Comput. Phys. 378 (2019) 686-707

### T12 — Gray-box + symbolic regression (PySR)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_more_core_contracts.py::test_graybox_recovers_the_hidden_term_of_an_ode`
- **Código:** `pinneapple_neural/trainer/graybox.py`
- **Referências adicionadas:** Cranmer, Interpretable ML for science with PySR and SymbolicRegression.jl, arXiv:2305.01582

### T13 — Uncertainty: heteroscedastic, B-PINN, MC Dropout, deep ensembles
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_uncertainty_inverse.py::test_decompose_populates_both_aleatoric_and_epistemic_when_supported`; `PINNeAPPle/tests/pinneapple_analysis/test_verification_uncertainty_inverse.py::test_mc_dropout_epistemic_uncertainty_is_real_finite_nonnegative`; `PINNeAPPle/tests/pinneapple_neural/test_pinn_architectures_core_contracts.py::test_bayesian_pinn_elbo_and_posterior_predictive` (+22)
- **Código:** `pinneapple_neural/trainer/heteroscedastic.py`, `pinneapple_neural/architectures/pinns/bpinn.py`, `pinneapple_systems/component_modeling/`
- **Referências no código:** Yang, Meng & Karniadakis, B-PINNs, J. Comput. Phys. 425 (2021), arXiv:2003.06097
- **Referências adicionadas:** Gal & Ghahramani, Dropout as a Bayesian approximation, ICML 2016, arXiv:1506.02142 · Lakshminarayanan, Pritzel & Blundell, Deep ensembles, NeurIPS 2017, arXiv:1612.01474 · Kendall & Gal, What uncertainties do we need in Bayesian deep learning, NeurIPS 2017, arXiv:1703.04977

### T14 — SINDy
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_residual_analyzer`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_sindy_identifier`
- **Código:** `pinneapple_neural/architectures/rom/sindy.py`
- **Referências adicionadas:** Brunton, Proctor & Kutz, Discovering governing equations from data (SINDy), PNAS 113(15) (2016), arXiv:1509.03580

### T15 — Adaptive hyperparameter sweep / architecture search (arena NAS)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_neural/test_trainer_more_core_contracts.py::test_adaptive_sweep_finds_the_best_region`
- **Código:** `pinneapple_neural/trainer/adaptive_sweep.py`, `pinneapple_arena/nas.py`
- **Referências:** nenhuma fonte encontrada — pendente de paper

### T16 — the imported operator framework trainer (research only)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_noether_research_only.py::test_dataset_and_trainer_refused`
- **Código:** `pinneapple_neural/trainer/noether_trainer.py`
- **Referências adicionadas:** Alkin et al., AB-UPT, arXiv:2502.09692

### T17 — Post-training advisor / audit
- **Estado:** ⚪ sem teste
- **Código:** `pinneapple_neural/trainer/advisor.py`, `pinneapple_neural/trainer/audit.py`
- **Referências:** nenhuma fonte encontrada — pendente de paper

### T18 — Meta-learning: MAML, Reptile
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_adaptation_and_active_learning.py::test_meta_train_reptile_actually_trains_and_adapts`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_maml_trainer_trains`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_meta_benchmark_pipeline_run` (+4)
- **Código:** `pinneapple_adaptation/meta_learning/`
- **Referências no código:** Finn, Abbeel & Levine, MAML, ICML 2017, arXiv:1703.03400 · Nichol, Achiam & Schulman, On first-order meta-learning algorithms (Reptile), arXiv:1803.02999

### T19 — Transfer learning (freeze, adapters, parametric)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_parametric_family_transfer`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_physics_transfer_adapter`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_transfer_trainer_finetunes`
- **Código:** `pinneapple_adaptation/transfer_learning/`
- **Referências:** nenhuma fonte encontrada — pendente de paper

### T20 — Self-scaled quasi-Newton: BFGS / SSBFGS / SSBroyden (new, 2026-09-24)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_self_scaled_qn.py::test_small_pinn_beats_tolerance_quickly`
- **Código:** `pinneapple_neural/trainer/self_scaled_qn.py`
- **Referências no código:** Urban, Stefanou & Pons, Unveiling the optimization process of PINNs, J. Comput. Phys. 523 (2025) 113656, arXiv:2405.04230 -- eqs. (7)-(23), Appendix B · Jnini, Kiyani, Shukla et al., Curvature-Aware Optimization for High-Accuracy PINNs, arXiv:2604.05230 (benchmarks: Euler/HLLC, Helmholtz, inviscid Burgers, Stokes, PK-PD) · Wang, Teng & Perdikaris, gradient pathologies in PINNs, SIAM J. Sci. Comput. 43(5) (2021), arXiv:2001.04536 -- Helmholtz benchmark

### T21 — Autoresearch loop (fixed-budget trials, keep/revert, random or LLM proposer)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_arena_autoresearch.py::test_loop_keeps_improvements_reverts_the_rest_and_logs`; `PINNeAPPle/tests/test_arena_autoresearch.py::test_real_pinn_template_runs_and_reports_the_metric`
- **Código:** `pinneapple_arena/autoresearch.py`
- **Referências adicionadas:** karpathy/autoresearch (MIT), https://github.com/karpathy/autoresearch

### T22 — Large Physics Model blocks (Fourier encoding, multi-scale neighbourhoods, geometry code, ensemble UQ, OOD score, fine-tuning, query-to-surface attention, batched design-space training)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_lpm.py::test_query_independence_permutation_and_subsets`
- **Código:** `pinneapple_neural/lpm.py`
- **Referências no código:** a commercial physics-AI platform, Vocabulary of Physics AI / How Large Physics Models gain spatial context (2026) · Tancik et al., Fourier features let networks learn high frequency functions, NeurIPS 2020, arXiv:2006.10739 · Zaheer et al., Deep Sets, NeurIPS 2017, arXiv:1703.06114 · Lakshminarayanan, Pritzel & Blundell, Deep ensembles, NeurIPS 2017, arXiv:1612.01474 · Wu, Hao, Liu et al., Transolver: a fast transformer solver for PDEs on general geometries, ICML 2024, arXiv:2402.02366 · Herde et al., GeoTransolver: geometry-aware transformer for PDE solving, 2025, arXiv:2507.13822 · Gao et al., AB-UPT: anchor-based universal physics transformer, 2025, arXiv:2505.18781
- **Referências adicionadas:** Milne-Thomson, Theoretical Hydrodynamics, §9.61 (ellipse potential flow, benchmark reference)

### T23 — MultiAdam: per-loss-term Adam moments for multi-term PINN losses
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_multiadam.py::test_poisson_with_badly_balanced_boundary_term_beats_adam`
- **Código:** `pinneapple_neural/trainer/multiadam.py`
- **Referências no código:** Yao, Su, Hao, Liu, Su & Zhu, MultiAdam: Parameter-wise Scale-invariant Optimizer for Multiscale Training of PINNs, ICML 2023, arXiv:2306.02816

### T24 — FokasNets: Global Relation completion of missing boundary data inside PINN training
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_fokasnets.py::test_lifted_laplacian_follows_the_chain_rule_of_eq_79`; `PINNeAPPle/tests/test_fokasnets.py::test_lifted_normal_derivative_is_the_gated_correction`
- **Código:** `pinneapple_physics/fokasnets/global_relation.py`, `pinneapple_physics/fokasnets/square.py`, `pinneapple_physics/fokasnets/neural.py`
- **Referências no código:** Georgiou, Shukla, Fokas & Karniadakis, FokasNets: Completing missing boundary data in PINNs and Operators via the Global Relation, arXiv:2611.33549 · Fokas, A unified approach to boundary value problems, SIAM 2008 (the Global Relation) · Fokas, Pelloni et al., numerical implementations of the Global Relation for elliptic problems
- **Referências adicionadas:** Urban, Stefanou & Pons, Unveiling the optimization process of PINNs, J. Comput. Phys. 523 (2025) 113656 -- SSBroyden, the optimizer of Sec. 6.1

### T25 — PIELM: physics-informed extreme learning machine (frozen random layer, readout solved in closed form)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_pielm_elm_routing.py::test_elm_is_refused_by_the_gradient_training_path_and_the_error_names_the_fix`; `PINNeAPPle/tests/test_pielm_elm_routing.py::test_pielm_proper_is_the_rows_mode_and_recovers_a_polynomial_exactly`
- **Código:** `pinneapple_neural/architectures/pinns/pielm.py`, `pinneapple_simulation/numerical_solvers/xtfc_general.py`
- **Referências no código:** Dwivedi & Srinivasan, Physics informed extreme learning machine (PIELM), arXiv:1907.03507; Neurocomputing 391 (2020) 96-118
- **Referências adicionadas:** Calabrò, Fabiani & Siettos, Extreme learning machine collocation for elliptic PDEs with sharp gradients, arXiv:2012.05871 (CMAME 387 (2021) 114188) -- the weight sampling PIELM inherits · De Florio, Schiassi, Calabrò & Furfaro, PINNs for 2nd order ODEs with sharp gradients, J. Comput. Appl. Math. 436 (2024) 115396 -- the reproduction in examples/reproductions/deflorio2024

### T26 — Extreme learning machine: random hidden layer, output weights by ridge regression
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_pielm_elm_routing.py::test_elm_has_nothing_for_gradient_descent_to_move`; `PINNeAPPle/tests/test_pielm_elm_routing.py::test_elm_ridge_readout_solves_its_normal_equations`
- **Código:** `pinneapple_neural/architectures/reservoir_computing/elm.py`
- **Referências no código:** Huang, Zhu & Siew, Extreme learning machine: theory and applications, Neurocomputing 70 (2006) 489-501
- **Referências adicionadas:** Huang, Zhou, Ding & Zhang, Extreme learning machine for regression and multiclass classification, IEEE Trans. Syst. Man Cybern. B 42 (2012) 513-529 (the ridge / regularised readout)


## C. Equações físicas (E)

### E1 — Laplace
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_default_grad_method_autograd_unchanged_manufactured_solution`; `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_gradient_backends_agree_laplace_2d` (+6)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Evans, Partial Differential Equations, 2nd ed., AMS, 2010

### E2 — Poisson
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_solvers/test_fdm_robin.py::test_robin_poisson_matches_analytical_linear_profile`; `PINNeAPPle/tests/test_app_experiment_report.py::test_custom_problem_trains_on_real_equation_and_reports_held_out_error`; `PINNeAPPle/tests/test_codegen.py::test_fdm_poisson_2d_matches_manufactured_solution` (+16)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Evans, Partial Differential Equations, 2nd ed., AMS, 2010

### E3 — Helmholtz
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_crossframework_benchmark.py::test_fd_residual_of_exact_solution_is_small`; `PINNeAPPle/tests/test_crossframework_benchmark.py::test_sources_match_the_manufactured_solutions`; `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_helmholtz_eigenfunction` (+1)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Evans, Partial Differential Equations, 2nd ed., AMS, 2010

### E4 — Heat (steady anisotropic / transient)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_codegen.py::test_fdm_heat_1d_matches_closed_form`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_anisotropic_exact_solution_gives_zero_residual`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_exact_solution_gives_zero_residual` (+1)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, 7th ed., Wiley, 2011 · Evans, Partial Differential Equations, 2nd ed., AMS, 2010

### E5 — Wave
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_wave_standing_mode`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Evans, Partial Differential Equations, 2nd ed., AMS, 2010

### E6 — Advection-diffusion / convection
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_advection_diffusion_decaying_travelling_wave`; `PINNeAPPle/tests/test_reduced_order_workflow.py::test_fom_conserves_mass_and_matches_the_linear_closed_form`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** LeVeque, Finite Difference Methods for Ordinary and Partial Differential Equations, SIAM, 2007

### E7 — Burgers (viscous / inviscid)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/pinneapple_core/test_transforms.py::test_nondimensional_burgers_solution_equals_the_original_after_pull_back`; `PINNeAPPle/tests/pinneapple_security/test_scan_policy_attest_integrate.py::test_experiment_attestation_signed` (+11)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Burgers, A mathematical model illustrating the theory of turbulence, Adv. Appl. Mech. 1 (1948) 171-199

### E8 — Reaction-diffusion 1D/2D (Gray-Scott)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_biology_models.py::test_reaction_diffusion_2d_preset_has_the_reaction`; `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_gradient_backends_agree_reaction_diffusion_2d`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_reaction_diffusion_2d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Pearson, Complex patterns in a simple system, Science 261 (1993) 189-192

### E9 — Fisher-KPP
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_pdb_benchmark_catalog.py::test_pdebench_diffusion_reaction_benchmark_matches_ablowitz_zeppetella_front`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Fisher, The wave of advance of advantageous genes, Ann. Eugen. 7(4) (1937) 355-369 · Ablowitz & Zeppetella, Bull. Math. Biol. 41(6) (1979) 835-840 -- exact travelling wave

### E10 — Incompressible Navier-Stokes 2D/3D
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_pict_bridge.py::test_local_engine_matches_ghia_at_re_100`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Batchelor, An Introduction to Fluid Dynamics, Cambridge University Press, 1967 · Ghia, Ghia & Shin, J. Comput. Phys. 48 (1982) 387-411 -- lid-driven cavity benchmark

### E11 — Navier-Stokes in a rotating frame
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_ns_rotating_frame_solid_body_rotation_gives_zero_residual`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_ns_rotating_frame_wrong_solution_gives_nonzero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Batchelor, An Introduction to Fluid Dynamics, Cambridge University Press, 1967

### E12 — Stokes
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_stokes_polynomial_flow`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Batchelor, An Introduction to Fluid Dynamics, Cambridge University Press, 1967

### E13 — Brinkman
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_brinkman_boundary_layer_profile`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Brinkman, A calculation of the viscous force exerted by a flowing fluid on a dense swarm of particles, Appl. Sci. Res. A1 (1949) 27-34

### E14 — Darcy
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/test_app_benchmark_arena.py::test_external_published_results`; `PINNeAPPle/tests/test_crossframework_benchmark.py::test_track_b_runner_smoke` (+12)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Darcy, Les fontaines publiques de la ville de Dijon, 1856 · Takamoto et al., PDEBench, arXiv:2210.07182 (Darcy 2D benchmark)

### E15 — Buckley-Leverett two-phase
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_buckley_leverett_layered_reservoir`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Buckley & Leverett, Mechanism of fluid displacement in sands, Trans. AIME 146 (1942) 107-116

### E16 — Compressible Euler 1D/2D/axisymmetric/rotating 3D
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_nozzle_crosscheck.py::test_analytic_only_is_the_closed_form`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_euler_compressible_1d_smooth_advected_pulse_gives_near_zero_residual`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_compressible_euler_rotating_3d_matches_independent_closed_form` (+1)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer, 2009 · Sod, J. Comput. Phys. 27 (1978) 1-31 -- shock tube

### E17 — Shallow water 1D/2D
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_shallow_water_fv.py::test_ritter_dry_bed_dam_break`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Toro, Shock-Capturing Methods for Free-Surface Shallow Flows, Wiley, 2001

### E18 — Stommel gyre
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_stommel_gyre_2d_exact_solution_gives_zero_residual`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_stommel_gyre_2d_wrong_solution_gives_nonzero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Stommel, The westward intensification of wind-driven ocean currents, Trans. AGU 29(2) (1948) 202-206

### E19 — Plane-stress / plane-strain linear elasticity
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_cartesian_breadth.py::test_cartesian_architecture_preset_trains_meaningfully`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_elasticity_2d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Timoshenko & Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970

### E20 — Axisymmetric elasticity (+ torsion) / Lame
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_axisymmetric_elasticity_torsion_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Timoshenko & Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970

### E21 — Neo-Hookean hyperelasticity
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_neo_hookean_total_lagrangian_manufactured_body_force`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Holzapfel, Nonlinear Solid Mechanics, Wiley, 2000

### E22 — Euler-Bernoulli beam
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_beam_nonlinear_fem.py::test_small_load_cantilever_matches_linear_closed_form_tip_deflection`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`, `pinneapple_systems/process_components/beam_statics.py`
- **Referências adicionadas:** Timoshenko & Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970

### E23 — von Karman beam / plate
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_beam_nonlinear_fem.py::test_small_load_cantilever_matches_linear_closed_form_tip_deflection`; `PINNeAPPle/tests/test_nonlinear_beam_fem_transient.py::test_cantilever_first_natural_frequency_matches_closed_form`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`, `pinneapple_systems/process_components/beam_nonlinear_fem.py`
- **Referências adicionadas:** Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, 2nd ed., McGraw-Hill, 1959

### E24 — Thermoelasticity
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_thermoelasticity_free_thermal_expansion`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Boley & Weiner, Theory of Thermal Stresses, Wiley, 1960

### E25 — Phase-field fracture
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Bourdin, Francfort & Marigo, J. Mech. Phys. Solids 48 (2000) 797-826 · Miehe, Hofacker & Welschinger, Comput. Methods Appl. Mech. Eng. 199 (2010) 2765-2778

### E26 — Biot poroelasticity
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_biot_terzaghi_consolidation_mode`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Biot, General theory of three-dimensional consolidation, J. Appl. Phys. 12 (1941) 155-164

### E27 — Maxwell TE
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_maxwell_te_plane_wave`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999

### E28 — Bekker-Wong terramechanics
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_bekker_wong_terramechanics_satisfying_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Bekker, Introduction to Terrain-Vehicle Systems, University of Michigan Press, 1969 · Wong, Theory of Ground Vehicles, Wiley, 1978 (4th ed. 2008)

### E29 — Compressor meanline 1D
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_compressible_euler_rotating_3d_matches_independent_closed_form`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_compressor_meanline_1d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Dixon & Hall, Fluid Mechanics and Thermodynamics of Turbomachinery, 7th ed., Elsevier, 2014

### E30 — Phonon Boltzmann transport 1D (gray)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_schwarzschild_light_bending_perturbative_solution_near_zero_residual`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_k_omega_sst_3d_matches_independent_closed_form`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_phonon_bte_1d_gray_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Chen, Nanoscale Energy Transport and Conversion, Oxford University Press, 2005

### E31 — Black-Scholes
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_black_scholes_1d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Black & Scholes, The pricing of options and corporate liabilities, J. Polit. Econ. 81(3) (1973) 637-654

### E32 — Heston
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_heston_claim_paying_S_times_v`; `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_heston_claim_paying_v_squared`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Heston, A closed-form solution for options with stochastic volatility, Rev. Financ. Stud. 6(2) (1993) 327-343

### E33 — Opinion dynamics (continuum Hegselmann-Krause)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_opinion_dynamics_stationary_kink`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Hegselmann & Krause, Opinion dynamics and bounded confidence, JASSS 5(3) (2002)

### E34 — Kepler two-body orbit
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_kepler_two_body_orbit_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Vallado, Fundamentals of Astrodynamics and Applications, 4th ed., Microcosm Press, 2013

### E35 — Circular restricted three-body problem (planar, synodic)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_cr3bp_l1_l2_l3_equilibria_exact_gives_near_zero_residual`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_cr3bp_l4_equilibrium_exact_gives_near_zero_residual` (+1)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Szebehely, Theory of Orbits: The Restricted Problem of Three Bodies, Academic Press, 1967

### E36 — J2 perturbation
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_satellite_j2_perturbation_reduces_to_two_body_when_j2_zero`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Vallado, Fundamentals of Astrodynamics and Applications, 4th ed., Microcosm Press, 2013

### E37 — Clohessy-Wiltshire relative motion
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_space_debris_cw_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Clohessy & Wiltshire, Terminal guidance system for satellite rendezvous, J. Aerosp. Sci. 27(9) (1960) 653-658

### E38 — Euler rigid-body attitude
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_spacecraft_attitude_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Markley & Crassidis, Fundamentals of Spacecraft Attitude Determination and Control, Springer, 2014

### E39 — Lane-Emden polytrope
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_explain_lane_emden_polytrope_matches_astrophysics_py_by_hand`; `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_lane_emden_exact_solutions_satisfy_the_equation` (+5)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Chandrasekhar, An Introduction to the Study of Stellar Structure, 1939 · Hansen, Kawaler & Trimble, Stellar Interiors, 2nd ed., Springer, 2004 (Table 4.1)

### E40 — Shakura-Sunyaev accretion disk
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_shakura_sunyaev_exact_flux_gives_near_zero_residual`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_shakura_sunyaev_exact_matches_module_reference_function` (+4)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Shakura & Sunyaev, Black holes in binary systems, Astron. Astrophys. 24 (1973) 337-355

### E41 — Schwarzschild weak-field light bending
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_light_deflection_and_the_first_order_orbit`; `PINNeAPPle/tests/test_astro_ai.py::test_thin_disc_geodesics_match_schwarzschild` (+1)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Misner, Thorne & Wheeler, Gravitation, W. H. Freeman, 1973

### E42 — SIR epidemic
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_sir_logistic_limit`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Kermack & McKendrick, Proc. R. Soc. A 115 (1927) 700-721

### E43 — Pharmacokinetics two-compartment
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_bio_workflow.py::test_pk_auc_closed_form_mass_balance_and_dosing_regimen`; `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_pk_two_compartment_eigen_solution`
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`
- **Referências adicionadas:** Gibaldi & Perrier, Pharmacokinetics, 2nd ed., Marcel Dekker, 1982

### E44 — Reaction network / Arrhenius / mass action
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_app_identifiability_lab.py::test_design_stage_without_values_and_validation`; `PINNeAPPle/tests/test_app_identifiability_lab.py::test_page_meta_and_presets`; `PINNeAPPle/tests/test_biology_models.py::test_reaction_kinetics_problem_spec_from_ode_system` (+10)
- **Código:** `pinneapple_physics/pinn_solver/compiler/compile.py`, `pinneapple_systems/process_components/reaction_kinetics.py`
- **Referências adicionadas:** Fogler, Elements of Chemical Reaction Engineering, 5th ed., Prentice Hall, 2016

### E45 — Hagen-Poiseuille
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_closed_form_core_contracts.py::test_laminar_pipe_loss_is_hagen_poiseuille`; `PINNeAPPle/tests/test_closed_form_flow.py::test_hagen_poiseuille_equals_darcy_with_laminar_f`; `PINNeAPPle/tests/test_non_newtonian_pipe_flow.py::test_laminar_friction_factor_matches_hagen_poiseuille_16_over_Re`
- **Código:** `PINNeAPPle-CFD/pinneapple_cfd/etapas/e02_modelo_matematico/correlacoes.py`
- **Referências adicionadas:** White, Fluid Mechanics, 7th ed., McGraw-Hill, 2011

### E46 — Blasius friction factor
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_pdb_benchmark_catalog.py::test_blasius_benchmark_matches_published_wall_shear_parameter`; `PINNeAPPle/tests/test_pdb_benchmark_catalog.py::test_blasius_benchmark_reference_source_cites_published_value`
- **Código:** `PINNeAPPle-CFD/.../correlacoes.py`
- **Referências adicionadas:** White, Fluid Mechanics, 7th ed., McGraw-Hill, 2011

### E47 — Colebrook-White
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_flow_extensions.py::test_generic_cfd_references_and_online_doi_check`
- **Código:** `PINNeAPPle-CFD/.../correlacoes.py`, `pinneapple_systems/process_components/pipe_network_1d.py`
- **Referências adicionadas:** Colebrook, Turbulent flow in pipes, J. Inst. Civ. Eng. 11 (1939) 133-156

### E48 — Darcy-Weisbach pressure drop
- **Estado:** ⚪ sem teste
- **Código:** `PINNeAPPle-CFD/.../correlacoes.py`
- **Referências adicionadas:** White, Fluid Mechanics, 7th ed., McGraw-Hill, 2011

### E49 — Herschel-Bulkley + Metzner-Reed (non-Newtonian pipe flow)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_non_newtonian_pipe_flow.py::test_herschel_bulkley_reduces_to_newtonian_at_zero_yield_stress_and_n_equal_1`; `PINNeAPPle/tests/test_non_newtonian_pipe_flow.py::test_laminar_friction_factor_matches_hagen_poiseuille_16_over_Re`; `PINNeAPPle/tests/test_non_newtonian_pipe_flow.py::test_turbulent_friction_factor_matches_blasius_correlation` (+1)
- **Código:** `pinneapple_systems/process_components/non_newtonian_pipe_flow.py`
- **Referências adicionadas:** Herschel & Bulkley, Kolloid-Z. 39 (1926) 291-300 · Metzner & Reed, Flow of non-Newtonian fluids, AIChE J. 1(4) (1955) 434-440

### E50 — DNV-RP-O501 erosion (straight pipe and bend)
- **Estado:** ⚪ sem teste
- **Código:** `PINNeAPPle-CFD/pinneapple_cfd/etapas/e02_modelo_matematico/erosao.py`
- **Referências adicionadas:** DNV-RP-O501 rev. 4.2, Managing Sand Production and Erosion, 2007/2011

### E51 — Lame thick-walled cylinder
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/test_physics_knowledge_base.py::test_sourced_presets_actually_build_a_problem_spec`; `PINNeAPPle/tests/test_pipe_stress_mechanics.py::test_lame_hoop_inner_exceeds_outer_for_a_thick_wall_under_internal_pressure` (+1)
- **Código:** `pinneapple_systems/process_components/pipe_stress_mechanics.py`
- **Referências adicionadas:** Timoshenko & Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970

### E52 — von Mises equivalent stress
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/pinneapple_veriphysics/test_mesh_views.py::test_vtu_example_views_match_pc701_and_deform_with_the_displacement`; `PINNeAPPle/tests/test_app_helpers_in_library.py::test_field_scalar_von_mises_matches_principal_stresses` (+14)
- **Código:** `pinneapple_systems/process_components/pipe_stress_mechanics.py`, `pinneapple_systems/process_components/beam_statics.py`
- **Referências adicionadas:** von Mises, Goettinger Nachrichten, Math.-Phys. Kl. (1913) 582-592 · Budynas & Nisbett, Shigley's Mechanical Engineering Design, 10th ed., McGraw-Hill, 2015

### E53 — Euler buckling + constrained rod buckling
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_pipe_stress_mechanics.py::test_euler_buckling_matches_textbook_pinned_pinned_closed_form`
- **Código:** `pinneapple_systems/process_components/pipe_stress_mechanics.py`
- **Referências no código:** Paslay & Dawson 1964; Mitchell 1988 -- constrained rod buckling
- **Referências adicionadas:** Timoshenko & Gere, Theory of Elastic Stability, 2nd ed., McGraw-Hill, 1961

### E54 — Beam-column moment amplification factor
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_pipe_stress_mechanics.py::test_beam_column_amplification_factor_is_one_at_zero_axial_load`; `PINNeAPPle/tests/test_pipe_stress_mechanics.py::test_beam_column_amplification_factor_matches_1_over_1_minus_ratio_below_the_clip`; `PINNeAPPle/tests/test_pipe_stress_mechanics.py::test_beam_column_amplification_factor_stays_finite_at_the_critical_load`
- **Código:** `pinneapple_systems/process_components/pipe_stress_mechanics.py`
- **Referências adicionadas:** Timoshenko & Gere, Theory of Elastic Stability, 2nd ed., McGraw-Hill, 1961

### E55 — S-N curve + Goodman + Miner
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_design_studies.py::test_heatsink_geometry_matches_library_closed_forms`; `PINNeAPPle/tests/test_flow_study_steps_literal.py::test_steps_literal`; `PINNeAPPle/tests/test_nvidia_integrations.py::test_two_link_tree_matches_closed_form_and_energy`
- **Código:** `pinneapple_systems/process_components/fatigue_analysis.py`, `pinneapple_physics/closed_form/cantilever_fatigue.py`
- **Referências adicionadas:** Miner, Cumulative damage in fatigue, J. Appl. Mech. 12 (1945) A159-A164 · Budynas & Nisbett, Shigley's Mechanical Engineering Design, 10th ed., McGraw-Hill, 2015

### E56 — Torsional stick-slip with Stribeck friction
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_torsional_stickslip.py::test_larger_static_kinetic_gap_produces_more_severe_stick_slip_near_breakout_speed`; `PINNeAPPle/tests/test_torsional_stickslip.py::test_n_nodes_below_three_is_rejected`; `PINNeAPPle/tests/test_torsional_stickslip.py::test_result_shapes_are_internally_consistent` (+3)
- **Código:** `pinneapple_systems/process_components/torsional_stickslip.py`
- **Referências adicionadas:** Armstrong-Helouvry, Dupont & Canudas de Wit, A survey of models, analysis tools and compensation methods for the control of machines with friction, Automatica 30(7) (1994) 1083-1138

### E57 — Heat exchanger (effectiveness-NTU)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_presets.py::test_one_two_exchanger_closed_form_equals_direct_integration`
- **Código:** `pinneapple_systems/process_components/heat_exchanger.py`
- **Referências adicionadas:** Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, 7th ed., Wiley, 2011

### E58 — Fin array conduction
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_design/test_surrogate_inverse.py::test_fin_cell_one_dimensional_limit`
- **Código:** `pinneapple_physics/closed_form/fin_array_conduction.py`
- **Referências adicionadas:** Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, 7th ed., Wiley, 2011

### E59 — Control valve (Cv, compressible / incompressible)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_process_components.py::test_installed_cv_monotonic_and_bounded`
- **Código:** `pinneapple_systems/process_components/control_valve.py`
- **Referências adicionadas:** IEC 60534-2-1 / ANSI/ISA-75.01.01 -- flow equations for sizing control valves

### E60 — Polytropic compression path
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_process_components.py::test_expansion_direction_reduces_temperature_and_efficiency_convention_is_bounded`
- **Código:** `pinneapple_systems/process_components/polytropic_path.py`
- **Referências adicionadas:** Schultz, The polytropic analysis of centrifugal compressors, J. Eng. Power 84(1) (1962) 69-82

### E61 — Real gas equation of state (CoolProp)
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_process_component_exceptions`; `PINNeAPPle/tests/test_breadth_six_packages.py::test_breadth_transient_pipe`
- **Código:** `pinneapple_systems/process_components/real_gas_eos.py`
- **Referências adicionadas:** Bell, Wronski, Quoilin & Lemort, CoolProp, Ind. Eng. Chem. Res. 53(6) (2014) 2498-2508

### E62 — Compressor similarity map
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_solver_exact_solutions_batch4.py::test_required_speed_matches_closed_form`; `PINNeAPPle/tests/test_solver_exact_solutions_batch4.py::test_similarity_map_affinity_laws_are_exact_below_reference_mach`
- **Código:** `pinneapple_systems/process_components/similarity_map.py`
- **Referências no código:** PennWell 2003
- **Referências adicionadas:** Dixon & Hall, Fluid Mechanics and Thermodynamics of Turbomachinery, 2014

### E63 — Helmholtz resonator
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/closed_form/test_helmholtz_resonator.py::test_larger_cabinet_lowers_frequency`; `PINNeAPPle/tests/pinneapple_physics/closed_form/test_helmholtz_resonator.py::test_larger_port_volume_raises_frequency`; `PINNeAPPle/tests/pinneapple_physics/closed_form/test_helmholtz_resonator.py::test_matches_soundshape_ai_baseline` (+1)
- **Código:** `pinneapple_physics/closed_form/helmholtz_resonator.py`
- **Referências adicionadas:** Kinsler, Frey, Coppens & Sanders, Fundamentals of Acoustics, 4th ed., Wiley, 2000

### E64 — Membrane diffusion
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/closed_form/test_membrane_diffusion.py::test_concentration_profile_is_linear_and_matches_flux_gradient`; `PINNeAPPle/tests/pinneapple_physics/closed_form/test_membrane_diffusion.py::test_decay_constant_independent_of_area_and_equals_inverse_depletion_time`; `PINNeAPPle/tests/pinneapple_physics/closed_form/test_membrane_diffusion.py::test_depletion_time_independent_of_area` (+3)
- **Código:** `pinneapple_physics/closed_form/membrane_diffusion.py`
- **Referências adicionadas:** Crank, The Mathematics of Diffusion, 2nd ed., Oxford University Press, 1975

### E65 — Cantilever fatigue
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_design_studies.py::test_heatsink_geometry_matches_library_closed_forms`; `PINNeAPPle/tests/test_flow_study_steps_literal.py::test_steps_literal`
- **Código:** `pinneapple_physics/closed_form/cantilever_fatigue.py`
- **Referências adicionadas:** Budynas & Nisbett, Shigley's Mechanical Engineering Design, 10th ed., McGraw-Hill, 2015

### E66 — Electrostatics (Gauss's law with permittivity), differential and integral form
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_integral_gauss_sees_the_dielectric_interface_the_differential_form_misses`
- **Código:** `pinneapple_physics/pinn_solver/compiler/em_kinds.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999 · Griffiths, Introduction to Electrodynamics, 4th ed., Cambridge University Press, 2017

### E67 — Magnetostatics in the vector potential A_z
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_wire_preset_analytic_solves_its_pde`
- **Código:** `pinneapple_physics/pinn_solver/compiler/em_kinds.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999

### E68 — Magneto-quasistatic eddy currents (time-harmonic A_z)
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_eddy_current_and_frequency_kinds`
- **Código:** `pinneapple_physics/pinn_solver/compiler/em_kinds.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999 · Jin, The Finite Element Method in Electromagnetics, 3rd ed., Wiley-IEEE Press, 2014

### E69 — Maxwell TMz time domain, differential and integral (Ampere-Maxwell circulation, Faraday) form
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_maxwell_tm_kinds_zero_on_the_exact_mode`
- **Código:** `pinneapple_physics/pinn_solver/compiler/em_kinds.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999

### E70 — Maxwell's curl equations in 3-D with optional Gauss constraints
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_maxwell_3d_plane_wave_with_gauss_terms`
- **Código:** `pinneapple_physics/pinn_solver/compiler/em_kinds.py`
- **Referências adicionadas:** Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999

### E71 — Frequency-domain TMz wave equation with complex permittivity
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_maxwell_checks.py::test_eddy_current_and_frequency_kinds`
- **Código:** `pinneapple_physics/pinn_solver/compiler/em_kinds.py`
- **Referências adicionadas:** Jin, The Finite Element Method in Electromagnetics, 3rd ed., Wiley-IEEE Press, 2014 · Harrington, Time-Harmonic Electromagnetic Fields, McGraw-Hill, 1961

### E72 — Fredholm integral equation of the second kind in Nystrom form, bounded and logarithmic kernels
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_integral_kinds.py::test_fredholm_bounded_kernel_residual_is_second_order_on_the_closed_form_solution`; `PINNeAPPle/tests/test_integral_kinds.py::test_lambda_one_is_the_eigenvalue_of_the_unit_kernel`; `PINNeAPPle/tests/test_integral_presets.py::test_every_integral_preset_is_registered_and_has_a_closed_form`
- **Código:** `pinneapple_physics/pinn_solver/compiler/integral_kinds.py`
- **Referências adicionadas:** Atkinson, The Numerical Solution of Integral Equations of the Second Kind, Cambridge University Press, 1997

### E73 — Volterra integral equation of the second kind in Nystrom form
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_integral_kinds.py::test_volterra_residual_and_solve_are_second_order`; `PINNeAPPle/tests/test_integral_presets.py::test_every_integral_preset_is_registered_and_has_a_closed_form`
- **Código:** `pinneapple_physics/pinn_solver/compiler/integral_kinds.py`
- **Referências adicionadas:** Atkinson, The Numerical Solution of Integral Equations of the Second Kind, Cambridge University Press, 1997


## D. Problemas físicos (P)

### P1.1 — Academic: burgers_1d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/pinneapple_core/test_transforms.py::test_nondimensional_burgers_solution_equals_the_original_after_pull_back`; `PINNeAPPle/tests/pinneapple_security/test_scan_policy_attest_integrate.py::test_experiment_attestation_signed` (+8)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E7

### P1.2 — Academic: channel_flow_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_academic_cfd_and_em_factories`; `PINNeAPPle/tests/test_physics_guardrail.py::test_conservation_mass_continuity_exact_divergence_free_field_is_near_zero`; `PINNeAPPle/tests/test_physics_guardrail.py::test_conservation_mass_continuity_nondivergence_free_field_is_clearly_flagged` (+2)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P1.3 — Academic: darcy_pressure_only_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E14

### P1.4 — Academic: helmholtz_acoustics_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E3

### P1.5 — Academic: laplace_2d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_default_grad_method_autograd_unchanged_manufactured_solution`; `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_gradient_backends_agree_laplace_2d`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_laplace_2d_exact_solution_gives_zero_residual` (+4)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E1

### P1.6 — Academic: lid_driven_cavity_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_academic_cfd_and_em_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P1.7 — Academic: ns_incompressible_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_academic_cfd_and_em_factories`; `PINNeAPPle/tests/test_codegen.py::test_classify_physics_shape_on_real_presets`; `PINNeAPPle/tests/test_codegen.py::test_fenics_stokes_script_is_valid_and_has_expected_api` (+5)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P1.8 — Academic: pipe_flow_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_academic_cfd_and_em_factories`; `PINNeAPPle/tests/test_onboarding.py::test_tagged_presets_with_their_own_geometry_are_runnable`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P1.9 — Academic: poisson_2d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_codegen.py::test_fdm_poisson_2d_matches_manufactured_solution`; `PINNeAPPle/tests/test_pinn_validation.py::test_converged_pinns_pass`; `PINNeAPPle/tests/test_pinn_validation.py::test_exact_solutions_pass_every_check` (+2)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E2

### P1.10 — Academic: reaction_diffusion_2d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_biology_models.py::test_reaction_diffusion_2d_preset_has_the_reaction`; `PINNeAPPle/tests/test_gradient_backend_consistency.py::test_gradient_backends_agree_reaction_diffusion_2d`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_reaction_diffusion_2d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E8

### P1.11 — Academic: steady_heat_conduction_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_retrieval.py::test_corpus_includes_real_presets`; `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/test_llm_preset_coherence.py::test_regime_and_dimension_are_checked`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P1.12 — Academic: transient_heat_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/test_llm_preset_coherence.py::test_regime_and_dimension_are_checked`; `PINNeAPPle/tests/test_onboarding.py::test_a_preset_knows_which_preset_it_is` (+2)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P1.13 — Academic: wave_ultrasound_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E5

### P2.1 — Solids: axisymmetric_linear_elasticity_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E20

### P2.2 — Solids: linear_elasticity_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/test_codegen.py::test_classify_physics_shape_on_real_presets`; `PINNeAPPle/tests/test_codegen.py::test_fenics_elasticity_contact_script_is_valid_and_has_expected_api` (+3)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19

### P2.3 — Solids: linear_elasticity_3d_industry
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/test_missing_presets_registered.py::test_linear_elasticity_3d_industry_does_not_collide_with_structural_variant`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19

### P2.4 — Solids: material_fracture_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E25

### P2.5 — Solids: plane_strain_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19

### P2.6 — Solids: plane_stress_2d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_cartesian_breadth.py::test_cartesian_architecture_preset_trains_meaningfully`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19

### P2.7 — Solids: rotary_coupling_torsion
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E20

### P2.8 — Solids: thermoelasticity_2d
- **Estado:** 🟡 testado, sem referência
- **Revisão manual:** only the thermoelasticity_2d residual is validated (E24, free thermal expansion); the preset's own geometry/BCs are not compared with a reference
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_thermoelasticity_free_thermal_expansion`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E24

### P2.9 — Solids: thick_walled_cylinder_lame
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`; `PINNeAPPle/tests/test_physics_knowledge_base.py::test_sourced_presets_actually_build_a_problem_spec`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E20

### P2.10 — Solids: threaded_coupling_tc50_box
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E20

### P2.11 — Solids: threaded_coupling_tc50_pin
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E20

### P2.12 — Solids: threaded_coupling_tc50_rotating
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E20

### P2.13 — Solids: von_mises_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19, E52

### P3.1 — Aero / automotive: aircraft_wing_aerodynamics
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P3.2 — Aero / automotive: aircraft_wing_structural
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19

### P3.3 — Aero / automotive: car_brake_thermal
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_transient_axisymmetric_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P3.4 — Aero / automotive: car_external_aero
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P3.5 — Aero / automotive: car_suspension_fatigue
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19, E55

### P3.6 — Aero / automotive: rocket_nozzle_cfd
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E16

### P3.7 — Aero / automotive: rocket_structural
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E19

### P4.1 — Turbomachinery: axial_compressor_cascade_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E16

### P4.2 — Turbomachinery: axial_compressor_meanline
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_compressor_meanline_1d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E29

### P4.3 — Turbomachinery: axial_compressor_stage_3d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_compressible_euler_rotating_3d_matches_independent_closed_form`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E16

### P4.4 — Turbomachinery: fan_cooler_cfd
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`; `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_ns_rotating_frame_solid_body_rotation_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P5.1 — Industrial thermal: cpu_heatsink_thermal
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_exact_solution_gives_zero_residual`; `PINNeAPPle/tests/test_physics_guardrail.py::test_end_to_end_cpu_heatsink_thermal_exact_solution_is_trustworthy`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P5.2 — Industrial thermal: datacenter_airflow_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P5.3 — Industrial thermal: datacenter_cfd_3d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E10

### P5.4 — Industrial thermal: datacenter_server_thermal
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P5.5 — Industrial thermal: furnace_combustion_zone
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_engineering_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E6, E44

### P5.6 — Industrial thermal: industrial_furnace_thermal
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P5.7 — Industrial thermal: pcb_thermal
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_anisotropic_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P5.8 — Industrial thermal: refractory_lining
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_heat_equation_steady_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E4

### P6.1 — Multidisciplinary: black_scholes_1d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_black_scholes_1d_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E31

### P6.2 — Multidisciplinary: climate_atmosphere_2d
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E6

### P6.3 — Multidisciplinary: climate_ocean_gyre
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E18

### P6.4 — Multidisciplinary: crystal_phonon
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_phonon_bte_1d_gray_exact_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E30

### P6.5 — Multidisciplinary: drug_diffusion_tissue
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E6

### P6.6 — Multidisciplinary: heston_pde_2d
- **Estado:** 🟡 testado, sem referência
- **Revisão manual:** only the heston_pde_2d residual is validated (E32, exact claim prices); the preset's own domain/terminal/boundary conditions are not compared with a reference
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_heston_claim_paying_S_times_v`; `PINNeAPPle/tests/test_manufactured_solutions_batch4.py::test_heston_claim_paying_v_squared`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E32

### P6.7 — Multidisciplinary: opinion_dynamics_2d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_opinion_dynamics_stationary_kink`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E33

### P6.8 — Multidisciplinary: pk_two_compartment
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_bio_workflow.py::test_pk_auc_closed_form_mass_balance_and_dosing_regimen`; `PINNeAPPle/tests/test_manufactured_solutions_batch2.py::test_pk_two_compartment_eigen_solution`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E43

### P6.9 — Multidisciplinary: sir_epidemic
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_industry_multidisciplinary_and_mechanics_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E42

### P7.1 — Astro / space: cr3bp_planar_synodic
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_cr3bp_l1_l2_l3_equilibria_exact_gives_near_zero_residual`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_cr3bp_l4_equilibrium_exact_gives_near_zero_residual` (+1)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E35

### P7.2 — Astro / space: kepler_two_body_orbit
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_kepler_two_body_orbit_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E34

### P7.3 — Astro / space: lane_emden_polytrope
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_explain_lane_emden_polytrope_matches_astrophysics_py_by_hand`; `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_lane_emden_n0_exact_gives_near_zero_residual` (+1)
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E39

### P7.4 — Astro / space: nfw_dark_matter_potential
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_nfw_potential_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E2

### P7.5 — Astro / space: satellite_j2_perturbation
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_satellite_j2_perturbation_reduces_to_two_body_when_j2_zero`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E36

### P7.6 — Astro / space: schwarzschild_light_bending_weak_field
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_verified_equations_is_real_nonempty_and_correct_by_inspection`; `PINNeAPPle/tests/test_astrophysics_validation.py::test_schwarzschild_light_bending_perturbative_solution_near_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E41

### P7.7 — Astro / space: shakura_sunyaev_accretion_disk
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_shakura_sunyaev_disk_validation.py::test_shakura_sunyaev_numerical_integration_matches_closed_form`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E40

### P7.8 — Astro / space: sod_shock_tube_astro
- **Estado:** 🟡 testado, sem referência
- **Evidência:** `PINNeAPPle/tests/pinneapple_analysis/test_verification_knowledge_graph.py::test_find_presets_for_phenomenon_astrophysics_matches_real_module`; `PINNeAPPle/tests/pinneapple_physics/test_preset_core_contracts.py::test_academic_cfd_and_em_factories`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E16

### P7.9 — Astro / space: space_debris_cw_relative_motion
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_space_debris_cw_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E37

### P7.10 — Astro / space: spacecraft_attitude_euler_rotation
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_astrophysics_validation.py::test_spacecraft_attitude_exact_gives_near_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E38

### P8.1 — Terramechanics: bekker_wong_surrogate_2d
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_manufactured_solutions.py::test_audit_physics_bekker_wong_terramechanics_satisfying_solution_gives_zero_residual`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E28

### P10.1 — Integral equations: integral_fredholm_separable_exp
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_integral_presets.py::test_every_integral_preset_has_an_exact_solution_that_its_source_reproduces`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E72

### P10.2 — Integral equations: integral_fredholm_unit_exp
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_integral_presets.py::test_every_integral_preset_has_an_exact_solution_that_its_source_reproduces`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E72

### P10.3 — Integral equations: integral_log_kernel_linear
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_integral_presets.py::test_every_integral_preset_has_an_exact_solution_that_its_source_reproduces`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E72

### P10.4 — Integral equations: integral_volterra_unit_exp
- **Estado:** ✅ validado
- **Evidência:** `PINNeAPPle/tests/test_integral_presets.py::test_every_integral_preset_has_an_exact_solution_that_its_source_reproduces`
- **Código:** `pinneapple_physics/pde_environment/presets/`
- **Equações:** E73

### P9 — PINNeAPPle-CFD v1: pipes + particle erosion (CFD-04 pilot)
- **Estado:** ⚪ sem teste
- **Código:** `PINNeAPPle-CFD/pinneapple_cfd/`
- **Equações:** E10, E45, E46, E47, E48, E50
