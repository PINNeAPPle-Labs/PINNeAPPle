# Do the apps duplicate the library?

69 apps measured: {'delegates': 66, 'no code': 3}.

- computing without the library: none
- copying a library function: none
- apps that do numerics of their own: 31

| app | status | files | repository imports | numeric functions |
|---|---|---|---|---|
| aero_optimizer | delegates | 9 | pinneapple_core, pinneapple_design, pinneapple_tools | 15 |
| afpm_designer | delegates | 2 | pinneapple_simulation | 0 |
| ahmed_twin | delegates | 2 | pinneapple_autolab | 0 |
| anomaly_detector | delegates | 2 | pinneapple_core, pinneapple_data, pinneapple_systems | 1 |
| benchmark_arena | delegates | 3 | pinneapple_analysis, pinneapple_arena, pinneapple_core | 0 |
| brakecool_ai | delegates | 2 | pinneapple_design | 1 |
| calibration_lab | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_data | 2 |
| control_lab | delegates | 2 | pinneapple_core, pinneapple_data, pinneapple_systems | 1 |
| data_health | delegates | 2 | pinneapple_core, pinneapple_data | 0 |
| data_standardizer | delegates | 2 | pinneapple_data | 0 |
| deploy | no code | 0 | — | 0 |
| design_optimization | delegates | 2 | pinneapple_design | 0 |
| design_requirements | delegates | 3 | pinneapple_data | 0 |
| engineering_optimizer | delegates | 2 | pinneapple, pinneapple_data, pinneapple_design | 1 |
| evidence_report | delegates | 2 | pinneapple, pinneapple_physics, pinneapple_veriphysics | 1 |
| field_lab | delegates | 2 | pinneapple_arena | 0 |
| flow_studio | delegates | 1 | pinneapple_flow | 0 |
| flowtrace | delegates | 2 | pinneapple_perception | 1 |
| governed_card | delegates | 2 | pinneapple_core, pinneapple_hub, pinneapple_physics | 0 |
| guiagent | delegates | 2 | pinneapple_data, pinneapple_security, pinneapple_tools | 0 |
| heatsink_inverse_ai | delegates | 2 | pinneapple_design | 1 |
| heatsink_sizer | delegates | 2 | pinneapple_design, pinneapple_physics | 0 |
| helio_tfc | delegates | 2 | pinneapple_core, pinneapple_systems | 0 |
| hub | delegates | 2 | pinneapple_flow, pinneapple_hub, pinneapple_lab | 1 |
| hull_studio | delegates | 3 | pinneapple_autolab, pinneapple_simulation | 2 |
| identifiability_lab | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_data | 0 |
| interop_hub | delegates | 2 | pinneapple_data | 0 |
| inverse_heat | delegates | 6 | pinneapple_analysis, pinneapple_physics | 12 |
| inverse_studio | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_data | 0 |
| lpm_campaign | delegates | 2 | benchmarks | 0 |
| mesh_quality | delegates | 2 | pinneapple_data | 0 |
| meshbridge | delegates | 2 | pinneapple_simulation | 1 |
| meshless_lab | delegates | 2 | pinneapple_core, pinneapple_simulation | 0 |
| model_benchmarking | delegates | 2 | pinneapple_arena | 0 |
| model_gateway | delegates | 2 | pinneapple_data, pinneapple_registry, pinneapple_security | 0 |
| model_lineage | delegates | 2 | pinneapple_data | 0 |
| nozzle_screen | delegates | 2 | pinneapple_analysis, pinneapple_core | 0 |
| observatory | delegates | 3 | pinneapple_hub, pinneapple_physics | 24 |
| optics_lab | delegates | 2 | pinneapple_physics, pinneapple_tools | 3 |
| orbitwatch | delegates | 2 | pinneapple_perception | 1 |
| parameter_discovery | delegates | 2 | pinneapple_analysis | 0 |
| patchdose_ai | delegates | 2 | pinneapple_design | 1 |
| pcb_hotspot | delegates | 2 | pinneapple_physics | 0 |
| physics_copilot | delegates | 2 | pinneapple_analysis | 0 |
| physics_design | delegates | 2 | pinneapple_design | 1 |
| pinn_arena | delegates | 21 | pinneapple, pinneapple_arena, pinneapple_core | 8 |
| playground | no code | 1 | — | 0 |
| predictive_twin | delegates | 2 | pinneapple_systems | 0 |
| ridetune_ai | delegates | 2 | pinneapple_design | 1 |
| rom_lab | delegates | 3 | pinneapple_core, pinneapple_data, pinneapple_lab, pinneapple_neural, pinneapple_simulation, pinneapple_tools | 6 |
| rover_mobility | delegates | 2 | pinneapple_core, pinneapple_simulation | 0 |
| satscreen | delegates | 2 | pinneapple_llm, pinneapple_physics | 2 |
| sensitivity_lab | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_data, pinneapple_hub | 3 |
| simulation_campaign | delegates | 2 | pinneapple_data, pinneapple_security, pinneapple_simulation | 0 |
| simulation_comparator | delegates | 2 | pinneapple_data | 0 |
| simulation_metadata | delegates | 2 | pinneapple_data | 0 |
| simulation_preflight | delegates | 2 | pinneapple_data | 0 |
| simulation_runner | delegates | 2 | pinneapple_core, pinneapple_tools | 0 |
| soundshape_ai | delegates | 2 | pinneapple_design | 1 |
| surrogate_speed | delegates | 2 | pinneapple_design | 1 |
| surrogate_studio | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_data, pinneapple_neural, pinneapple_registry, pinneapple_tools | 1 |
| text2part | delegates | 2 | pinneapple_design, pinneapple_llm | 0 |
| twin_ops | delegates | 1 | pinneapple_systems | 2 |
| twin_runtime | delegates | 2 | pinneapple_core, pinneapple_data, pinneapple_systems | 0 |
| uncertainty_lab | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_data, pinneapple_design | 2 |
| validation_lab | delegates | 3 | pinneapple, pinneapple_check, pinneapple_core, pinneapple_data, pinneapple_lab, pinneapple_neural, pinneapple_tools, pinneapple_veriphysics | 1 |
| verification_gap | delegates | 2 | pinneapple_analysis, pinneapple_design | 3 |
| verified_physics | delegates | 2 | pinneapple_analysis, pinneapple_core, pinneapple_design, pinneapple_physics | 2 |
| zoo_space | no code | 0 | — | 0 |
