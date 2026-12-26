"""Model zoo and dataset hub: round trip load -> predict reproduces the stored metrics, checksums, cache, offline and
not-published behaviour, the fine-tune guard, validation and the publish script."""
from __future__ import annotations

import json
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pinneapple as pp  # noqa: E402
from pinneapple_hub import zoo  # noqa: E402
from pinneapple_hub.zoo import _artifacts as art  # noqa: E402

MODELS = ["airfoil_cst_rans_mlp", "heatsink_forced_mlp", "heatsink_natural_mlp", "rover_contact_grc1_viper"]
#: the design-space (LPM) releases: bundled, experimental tier, a field on a body's surface instead of a table row
LPM_MODELS = ["lpm_airfoil", "lpm_car", "lpm_cavity_ghia", "lpm_fin", "lpm_nozzle", "lpm_reservoir_opm",
              "lpm_shift_wing"]
#: the industrial studies of issue #3150: their own input conventions, two measured against external archives
INDUSTRIAL_MODELS = ["coldplate_pod_nn", "windfarm_fno", "zhu_solidification_1d"]
INDUSTRIAL_DATASETS = ["zhu_solidification_1d_reference"]      # the only industrial reference that is bundled
SIM_DATASETS = ["sim_calculix_pipe_param", "sim_su2_naca0012_euler",   # simulation evidence run on this machine
                "sim_openfoam_naca0012_rans_ladder", "sim_openfoam_ahmed_body", "sim_openfoam_cht_heat_exchanger",
                "sim_openfoam_channel_jet", "sim_opm_spe10_model1"]
LPM_DATASETS = [f"{n}_heldout" for n in LPM_MODELS]
BUNDLED_DATASETS = ["airfoil_rans_cst_re4e6", "heatsink_forced_convection", "heatsink_natural_convection",
                    "rover_contact_grc1_viper", "single_wheel_tests"]
HUB_ONLY_DATASETS = ["burgers_1d_li2021", "darcy_2d_li2021", "navier_stokes_2d_li2021_nu1e-3",   # downloaded on first
                     "thermal_channel_cfd", "airfoil_rans_cst_re4e6_fields", "cylinder_wake_lbm"]  # use, never bundled
BLACKHOLE_DATASETS = ["blackhole_riaf_density_256"]                 # Hub-only too, one file per split
CAMPAIGN_MODELS = ["campaign_fredholm_unit_exp", "campaign_volterra_unit_exp", "campaign_academic_lane_emden",
                   "campaign_steel_footbridge_frame", "campaign_iron_reduction_shaft",
                   "campaign_reservoir_history_match_fv", "campaign_civil_water_distribution_eps",
                   "campaign_civil_phasefield_tensile_coupon", "campaign_civil_cavity_openfoam",
                   "campaign_oil_reservoir_smoke", "campaign_oil_reservoir_expanded",
                   "campaign_furnace_wall_smoke", "campaign_furnace_wall_expanded", "campaign_drill_pipe_smoke",
                   "campaign_academic_nfw_radial", "campaign_abstract_two_compartment_transfer", "campaign_civil_plane_strain_hole",
                   "campaign_exchanger_cht_smoke", "campaign_drill_pipe_expanded", "campaign_civil_hull_panel_smoke", "campaign_civil_hull_panel_expanded", "campaign_elastoplastic_coupon_smoke", "campaign_civil_aerospace_ground_storage_smoke", "campaign_civil_aerospace_ground_storage_80epochs", "campaign_drill_tool_joint",
                   "campaign_metal_rolling_bite", "campaign_steel_continuous_casting", "campaign_binary_phase_heat_treatment", "campaign_refractory_recession_life", "campaign_metal_layerwise_additive", "campaign_machining_tool_wear", "campaign_binary_compositional_displacement", "campaign_transient_gas_liquid_flowline", "campaign_layered_biot_consolidation", "campaign_integrated_pipe_integrity", "campaign_civil_plane_stress_tapered_coupon", "campaign_academic_poisson_mixed", "campaign_fredholm_separable_exp", "campaign_log_fredholm_product_integration", "campaign_academic_harmonic_rectangle",
                   "campaign_abstract_three_body_equilibrium", "campaign_heterogeneous_darcy3d", "campaign_civil_round_ac_conductor", "campaign_abstract_weak_integral_elliptic", "campaign_classroom_dielectric_differential", "campaign_civil_rack_ventilation", "campaign_abstract_two_body_hamiltonian", "campaign_classroom_static_wire", "campaign_low_voltage_layered_dielectric", "campaign_abstract_rectangular_eigenvalues", "campaign_civil_stationary_building_box", "campaign_civil_stationary_air_utility", "campaign_plate_fin_heatsink_conjugate", "campaign_civil_stationary_duct_coupon", "campaign_civil_porous_screen_bank", "campaign_civil_stationary_flow_distributor", "campaign_civil_agricultural_soil_bin", "campaign_civil_shelf_bracket", "campaign_civil_lining_thermal_bridges", "campaign_academic_annular_harmonic", "campaign_exchanger_cht_expanded", "campaign_automotive_impact_smoke", "campaign_automotive_impact_expanded", "campaign_elastoplastic_coupon_expanded", "campaign_civil_full_ship_smoke", "campaign_civil_full_ship_80epochs", "campaign_automotive_full_car_impact", "campaign_sheet_punch_springback", "campaign_civil_virtual_pulse_echo", "campaign_multipass_welding_section", "campaign_shell_tube_cooler_baffled", "campaign_civil_water_main_transient", "campaign_abstract_bounded_weak_parameter_integral", "campaign_academic_disk_radial", "campaign_abstract_three_state_bilinear_exchange",
                   "campaign_iron_reduction_axisymmetric", "campaign_metal_rolling_bite_refined", "campaign_steel_casting_graded", "campaign_refractory_recession_rz", "campaign_multipass_welding_deposited", "campaign_binary_phase_heat_treatment_refined", "campaign_sheet_three_tool_bending_frictionless", "campaign_machining_tool_holder_3d", "campaign_civil_virtual_pulse_echo_3d", "campaign_reservoir_layered_history_match", "campaign_thermal_gas_liquid_flowline", "campaign_layered_biot_2d", "campaign_axisymmetric_pipe_integrity", "campaign_metal_hatch_additive", "campaign_layered_compositional_2d"]
CAMPAIGN_MODELS += ['campaign_abstract_bistable_diffusion', 'campaign_abstract_linear_reaction_diffusion', 'campaign_academic_heston_pde', 'campaign_academic_periodic_taylor_green', 'campaign_academic_riemann_conservation', 'campaign_burgers_fixed_wall_conservative', 'campaign_civil_axisymmetric_compression_coupon', 'campaign_civil_car_scale_tunnel', 'campaign_civil_circular_pipe_openfoam', 'campaign_civil_control_arm_cyclic_lab', 'campaign_civil_curved_particle_bend', 'campaign_civil_electric_furnace_shell', 'campaign_civil_enclosure_exchange', 'campaign_civil_finite_eddy_coupon', 'campaign_civil_formed_head_vessel', 'campaign_civil_furnace_thermal_load', 'campaign_civil_ipm_period_loss', 'campaign_civil_pcb_transient_sheet', 'campaign_civil_pump_meridional_npsh', 'campaign_civil_rack_room_openfoam', 'campaign_civil_resolved_pcb_junction', 'campaign_civil_room_acoustic_pressure', 'campaign_civil_solid_bolted_joint', 'campaign_civil_solid_heat_opening', 'campaign_civil_solid_rotor_pad_thermal', 'campaign_civil_spm_servo_magnetic', 'campaign_civil_static_annular_torsion', 'campaign_civil_static_elasticity_coupon', 'campaign_civil_stationary_s809_low_re', 'campaign_civil_thermoelastic_coupon', 'campaign_civil_water_pipe_elastic_ring', 'campaign_cpu_package_cooldown', 'campaign_european_log_price_call_put', 'campaign_gray_angular_phonon_slab', 'campaign_local_atmospheric_shallow_water', 'campaign_server_multi_thermal', 'campaign_steam_pipe_insulation_multilayer', 'campaign_synthetic_passive_tracer_sheet', 'campaign_transient_beta_plane_gyre', 'campaign_transient_rectangular_duct', 'campaign_visible_glass_microrod']
CAMPAIGN_MODELS += ['campaign_civil_grooved_annular_coupon', 'campaign_civil_solid_necked_coupon', 'campaign_civil_stepped_transient_solid', 'campaign_civil_biaxial_stress_invariant', 'campaign_academic_wave_calibration_box']
CAMPAIGN_MODELS += ["campaign_civil_warm_water_storage"]
CAMPAIGN_MODELS += ["campaign_civil_full_ship_axial_refined"]
CAMPAIGN_MODELS += ["campaign_civil_drill_joint_static"]
CAMPAIGN_MODELS += ["campaign_civil_profiled_plasticity"]
CAMPAIGN_MODELS += ["campaign_countercurrent_axisymmetric_cht"]
CAMPAIGN_MODELS += ["campaign_civil_profiled_lining_thermal"]
CAMPAIGN_MODELS += ["campaign_cornerpoint_waterflood_balance"]
CAMPAIGN_DATASETS = [n + "_data" for n in CAMPAIGN_MODELS]
CAMPAIGN_MODELS += ["campaign_automotive_full_car_impact_repeat80"]
EXTERNAL_MODELS = ["external_torch_poisson_pinn", "external_jax_poisson_pinn", "external_torch_poisson_deeponet"]
EXTERNAL_MODELS += ["cad_channel_archived_pinn", "cad_channel_archived_operator"]
EXTERNAL_MODELS += ["campaign_double_well_forecast"]
EXTERNAL_MODELS += ["campaign_lorenz63_forecast", "campaign_lorenz96_forecast"]
EXTERNAL_MODELS += ["campaign_mackey_glass_forecast", "campaign_ou_forecast", "campaign_random_walk_forecast"]
EXTERNAL_MODELS += ["campaign_stochastic_oscillator_forecast", "campaign_sunspots_historical_forecast", "campaign_fx_historical_forecast"]
EXTERNAL_MODELS += ["campaign_white_noise_forecast", "campaign_aggregate_count_historical_forecast"]
EXTERNAL_MODELS += ["campaign_historical_log_views_forecast"]
EXTERNAL_MODELS += ["campaign_symbolic_heat_grouped"]
EXTERNAL_MODELS += ["campaign_civil_converter_lining_pointwise"]
EXTERNAL_MODELS += ["campaign_civil_ladle_lining_coupled", "campaign_civil_rh_lining_pointwise"]
EXTERNAL_MODELS += ["campaign_civil_stepped_shaft_lining", "campaign_civil_steel_ladle_lining_pointwise"]
EXTERNAL_MODELS += ["campaign_abstract_unilateral_variation", "campaign_civil_planar_coupon_contact"]
EXTERNAL_MODELS += ["campaign_civil_double_interface_contact", "campaign_civil_static_inclined_coupon_contact", "campaign_civil_passive_dye_reference"]
EXTERNAL_MODELS += ["campaign_civil_laminar_elbow"]
EXTERNAL_MODELS += ["campaign_civil_3d_elastic_plate_coupon"]
EXTERNAL_MODELS += ["campaign_civil_bonded_thermal_coupon"]
EXTERNAL_MODELS += ["campaign_civil_conjugate_channel_reference"]
EXTERNAL_DATASETS = [n + "_data" for n in EXTERNAL_MODELS]
NATIVE_DEMOS = ["campaign_native_particle_methods_data", "campaign_native_pic_flip_tank_data",
                "campaign_native_geometry_variants_data",  "campaign_native_five_engine_cad_geometry_data",
                "campaign_native_cad_engineering_geometry_data", "campaign_native_cad_cht_geometry_data", "campaign_native_cad_transfer_geometry_data"]
NATIVE_DEMOS += ["campaign_native_profiled_coupon_partial_data"]
NATIVE_DEMOS += ["campaign_native_industrial_visual_derivatives_data"]
NATIVE_DEMOS += ["campaign_native_car_mesh_time_sensitivity_data"]
NATIVE_DEMOS += ["campaign_abstract_exponential_inference_data"]
NATIVE_DEMOS += ["campaign_cooling_ratio_inference_data", "campaign_civil_fin_inverse_data"]
NATIVE_DEMOS += ["campaign_civil_plate_inverse_data", "campaign_civil_rod_inverse_data"]
NATIVE_DEMOS += ["campaign_abstract_ellipse_quadrature_data", "campaign_abstract_box_divergence_data"]
NATIVE_DEMOS += ["campaign_abstract_endpoint_weight_quadrature_data"]
NATIVE_DEMOS += ["campaign_civil_legacy_laminar_pipe_reference_data"]
NATIVE_DEMOS += ["campaign_civil_fillet_shelf_native_reference_data", "campaign_civil_column_eigen_reference_data", "campaign_civil_legacy_fin_heat_reference_data"]
NATIVE_DEMOS += ["campaign_inverse_heat_spectral_data"]
NATIVE_DEMOS += ["campaign_civil_paired_beam_reference_data", "campaign_civil_simply_supported_reference_data"]
NATIVE_DEMOS += ["campaign_civil_square_bar_reference_data"]
NATIVE_DEMOS += ["campaign_civil_beam_pod_archive_data"]
NATIVE_DEMOS += ["campaign_civil_wake_rom_archive_data"]
NATIVE_DEMOS += ["campaign_civil_roadcar_lbm_reference_data"]
NATIVE_DEMOS += ["campaign_analytical_kovasznay_reference_data"]
NATIVE_DEMOS += ["campaign_abstract_allen_cahn_contract_data"]
NATIVE_DEMOS += ["campaign_abstract_tgv_arena_contract_data", "campaign_abstract_duffing_contract_data", "campaign_uci_wine_quality_grouped_audit_data"]
NATIVE_DEMOS += ['campaign_nc50_civil_static_research_data', 'campaign_julia_waterlily_periodic_shear_data', 'campaign_julia_networkdynamics_thermal_data', 'campaign_jax_phiflow_numerical_data', 'campaign_jax_exponax_numerical_data', 'campaign_jax_fluxfem_numerical_data', 'campaign_julia_gridap_heat_numerical_data']
NATIVE_DEMOS += ["campaign_jax_md_native_reference_data", "campaign_jax_sph_native_reference_data", "campaign_jax_diffrax_optimistix_numerical_data"]
NATIVE_DEMOS += ["campaign_jax_dips_interface_reference_data", "campaign_jaxsso_civil_beam_reference_data"]
DATASETS = (CAMPAIGN_DATASETS + EXTERNAL_DATASETS + NATIVE_DEMOS + BUNDLED_DATASETS + HUB_ONLY_DATASETS + BLACKHOLE_DATASETS + LPM_DATASETS + INDUSTRIAL_DATASETS
            + SIM_DATASETS)


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PINNEAPPLE_ZOO_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("PINNEAPPLE_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return tmp_path / "cache"


# ------------------------------------------------------------------ catalogue
def test_lazy_shortcuts_and_listing():
    assert pp.zoo is zoo and pp.datasets is zoo.datasets
    assert zoo.list() == sorted(MODELS + LPM_MODELS + INDUSTRIAL_MODELS + CAMPAIGN_MODELS + EXTERNAL_MODELS)
    assert zoo.list(tier="verified") == sorted(MODELS + ["zhu_solidification_1d"])
    assert zoo.list(tier="experimental") == sorted(LPM_MODELS + CAMPAIGN_MODELS + EXTERNAL_MODELS + ["coldplate_pod_nn", "windfarm_fno"])
    assert "aerodynamics" in zoo.groups() and "heat transfer" in zoo.groups()
    assert pp.datasets.list() == sorted(DATASETS)
    assert zoo.list(task="terramechanics") == ["rover_contact_grc1_viper"]


def test_manifest_is_small_hashed_and_versioned():
    man = art.manifest()
    for kind in ("models", "datasets"):
        for name, e in man[kind].items():
            # the tag of the version, or a republication of the same files (v1.0.0.post1: new card, Parquet copies)
            assert e["hf_repo"].startswith("PINNeAPPle-Labs/") and re.fullmatch(
                rf"v{re.escape(e['version'])}(\.post\d+)?", e["revision"])
            for fn, spec in e["files"].items():
                assert len(spec["sha256"]) == 64 and spec["size"] > 0, (name, fn)
                if name in HUB_ONLY_DATASETS + BLACKHOLE_DATASETS:     # downloaded on first use, never bundled
                    assert "bundled" not in spec, (name, fn)
                    continue
                if "source_parts" in spec and not spec.get("bundled"):
                    assert sum(part["size"] for part in spec["source_parts"]) == spec["size"]
                    for part in spec["source_parts"]:
                        art._checked_raw_url(part["url"])
                        assert len(part["sha256"]) == 64
                    continue
                p = art.ASSETS / spec["bundled"]
                # the tabular surrogates are a few hundred kB; a design-space model carries the weights of an
                # ensemble plus the surface points of its held-out sample, which is an order of magnitude more
                limit = 12_000_000 if name in LPM_MODELS + LPM_DATASETS else 2_000_000
                assert p.stat().st_size == spec["size"] < limit, (name, fn)
                assert art.sha256_file(p) == spec["sha256"], (name, fn)


@pytest.mark.parametrize("name", MODELS)
def test_model_card_is_complete(name):
    card = zoo.info(name)
    assert card.validate() == []
    assert card.task and card.version and card.license and card.citation and card.reference_source
    assert all(d.get("unit") for d in card.inputs + card.outputs)
    assert card.validity_range and card.data_lineage.get("dataset") in DATASETS
    assert card.trust_decision == "APPROVED"
    md = card.to_markdown()
    assert "Validity range" in md and "Inputs" in md and "Training data" in md


@pytest.mark.parametrize("name", BUNDLED_DATASETS + SIM_DATASETS + LPM_DATASETS + INDUSTRIAL_DATASETS + [n for n in CAMPAIGN_DATASETS if zoo.datasets.info(n).storage != "github-raw"]
                         + EXTERNAL_DATASETS + [n for n in NATIVE_DEMOS if zoo.datasets.info(n).storage != "github-raw"])
def test_dataset_schema_and_splits(name):
    info = pp.datasets.info(name)
    splits = pp.datasets.load(name)
    assert set(splits) == set(info.splits)
    for s, d in splits.items():
        assert d.n_rows == info.splits[s]["n"] > 0
        assert set(d.columns) <= set(info.columns)
    assert info.license and info.source and info.verification
    assert "## Splits" in info.to_markdown()


# ------------------------------------------------------------------ round trip
@pytest.mark.parametrize("name", MODELS)
def test_load_predict_reproduces_card_metrics(name):
    res = zoo.evaluate(name)
    assert res["matches_card"], res                     # within the card tolerance (float32 differs across CPUs)
    assert res["max_rel_diff_vs_card"] <= res["tolerance"] <= 1e-3


def test_airfoil_predicts_known_case_and_compares_with_xfoil():
    m = zoo.load("airfoil_cst_rans_mlp")
    xf = pp.datasets.load("airfoil_rans_cst_re4e6", split="xfoil_naca2412")
    out = m.predict({k: xf[k] for k in m.input_names})
    assert np.all(np.abs(out["Cl"] - xf["Cl"]) < 0.03)                 # independent solver, ~2 % of Cl
    assert np.all(np.abs(out["Cd"] / xf["Cd"] - 1) < 0.10)
    assert set(out) >= {"Cl", "Cd", "Cm", "Cl_std"}


def test_named_inputs_and_out_of_range_warning():
    m = zoo.load("rover_contact_grc1_viper")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = m.predict(slip=0.2, sinkage_m=0.02)
    with pytest.warns(zoo.OutOfRangeWarning):
        b = m.predict(np.array([[0.2, 0.02], [1.5, 0.02]]))
    assert np.allclose(a["Fx_N"], b["Fx_N"][0])
    assert m.in_range([[0.2, 0.02], [1.5, 0.02]]).tolist() == [True, False]
    with pytest.raises(KeyError):
        m.predict(slip=0.2)


def test_evaluate_on_given_cases_reports_out_of_range_fraction():
    m = zoo.load("heatsink_forced_mlp")
    d = pp.datasets.load("heatsink_forced_convection", split="test")
    r = zoo.evaluate(m, d)
    assert r["fraction_out_of_range"] == 0.0
    assert r["metrics"]["R_mean_abs_pct"] == pytest.approx(zoo.info("heatsink_forced_mlp")
                                                            .validation_metrics["test/R_mean_abs_pct"], rel=1e-4)


# ------------------------------------------------------------------ validation
def test_validate_approves_and_flags_out_of_range_queries():
    rep = zoo.validate("rover_contact_grc1_viper")
    assert rep.decisao == "APPROVED"
    with pytest.warns(zoo.OutOfRangeWarning):
        rep2 = zoo.validate("rover_contact_grc1_viper", inputs=[[0.1, 0.01], [0.1, 0.5]])
    assert rep2.details["fraction_out_of_range"] == 0.5
    assert rep2.decisao == "REVIEW"


# ------------------------------------------------------------------ checksums, cache, offline, not published
def _copy_assets(tmp_path, monkeypatch):
    dst = tmp_path / "assets"
    shutil.copytree(art.ASSETS, dst)
    monkeypatch.setattr(art, "ASSETS", dst)
    return dst


def test_bundled_checksum_mismatch_is_detected(tmp_path, monkeypatch, isolated_cache):
    dst = _copy_assets(tmp_path, monkeypatch)
    p = dst / "models" / "rover_contact_grc1_viper" / "weights.pt"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p.write_bytes(bytes(b))
    with pytest.raises(zoo.ChecksumMismatchError):
        zoo.load("rover_contact_grc1_viper")


def test_offline_without_bundle_or_cache_says_so(monkeypatch, isolated_cache):
    monkeypatch.setenv("PINNEAPPLE_ZOO_IGNORE_BUNDLED", "1")
    monkeypatch.setenv("PINNEAPPLE_OFFLINE", "1")
    with pytest.raises(zoo.ArtifactUnavailableError, match="offline"):
        pp.datasets.load("single_wheel_tests", split="all")


def _fake_hub(monkeypatch, behaviour):
    """Replace huggingface_hub.hf_hub_download: 'serve' copies the bundled file, 'corrupt' serves a damaged copy,
    'missing' raises RepositoryNotFoundError."""
    hub = pytest.importorskip("huggingface_hub")
    calls = []

    def fake(repo_id, filename, *, revision, repo_type, local_dir):
        calls.append((repo_id, filename, revision, repo_type))
        if behaviour == "missing":
            err = RuntimeError("404 Client Error: Repository Not Found")
            err.response = _Resp()
            raise err
        kind = "datasets" if repo_type == "dataset" else "models"
        name = next(n for n, e in art.manifest()[kind].items() if e["hf_repo"] == repo_id)
        src = Path(__file__).resolve().parents[1] / "src/pinneapple_hub/zoo/assets" / art.manifest()[kind][name][
            "files"][filename]["bundled"]
        out = Path(local_dir) / filename
        data = bytearray(src.read_bytes())
        if behaviour == "corrupt":
            data[-1] ^= 0xFF
        out.write_bytes(bytes(data))
        return str(out)

    monkeypatch.setattr(hub, "hf_hub_download", fake)
    return calls


class _Resp:
    status_code = 404


def test_not_published_via_huggingface_hub(monkeypatch, isolated_cache):
    monkeypatch.setenv("PINNEAPPLE_ZOO_IGNORE_BUNDLED", "1")
    _fake_hub(monkeypatch, "missing")
    with pytest.raises(zoo.ArtifactNotPublishedError, match="publish_to_hub"):
        zoo.load("airfoil_cst_rans_mlp")


def test_lazy_download_then_cache_then_offline(monkeypatch, isolated_cache):
    monkeypatch.setenv("PINNEAPPLE_ZOO_IGNORE_BUNDLED", "1")
    calls = _fake_hub(monkeypatch, "serve")
    assert pp.datasets.status("single_wheel_tests") == {"data.npz": "remote"}
    d = pp.datasets.load("single_wheel_tests", split="all")
    assert d.n_rows > 20 and len(calls) == 1
    assert calls[0] == ("PINNeAPPle-Labs/single-wheel-tests", "data.npz",
                        art.entry("datasets", "single_wheel_tests")["revision"], "dataset")
    assert pp.datasets.status("single_wheel_tests") == {"data.npz": "cached"}
    monkeypatch.setenv("PINNEAPPLE_OFFLINE", "1")
    pp.datasets.load("single_wheel_tests", split="all")                     # served from the cache
    assert len(calls) == 1


def test_downloaded_checksum_mismatch_is_rejected_and_not_cached(monkeypatch, isolated_cache):
    monkeypatch.setenv("PINNEAPPLE_ZOO_IGNORE_BUNDLED", "1")
    _fake_hub(monkeypatch, "corrupt")
    with pytest.raises(zoo.ChecksumMismatchError):
        pp.datasets.load("single_wheel_tests", split="all")
    assert not list(isolated_cache.rglob("data.npz"))


def test_corrupt_cache_entry_offline_is_an_error(monkeypatch, isolated_cache):
    monkeypatch.setenv("PINNEAPPLE_ZOO_IGNORE_BUNDLED", "1")
    _fake_hub(monkeypatch, "serve")
    pp.datasets.load("single_wheel_tests", split="all")
    cached = next(isolated_cache.rglob("data.npz"))
    cached.write_bytes(cached.read_bytes()[:-10])
    monkeypatch.setenv("PINNEAPPLE_OFFLINE", "1")
    with pytest.raises(zoo.ChecksumMismatchError):
        pp.datasets.load("single_wheel_tests", split="all")
    monkeypatch.delenv("PINNEAPPLE_OFFLINE")
    assert pp.datasets.load("single_wheel_tests", split="all").n_rows > 20     # re-fetched


def test_not_yet_published_gives_a_clear_message(monkeypatch, isolated_cache):
    monkeypatch.setenv("PINNEAPPLE_ZOO_IGNORE_BUNDLED", "1")
    import urllib.error
    import urllib.request

    def no_hub(*a, **k):
        raise urllib.error.HTTPError(a[0] if a else "", 404, "Not Found", {}, None)

    import builtins
    real_import = builtins.__import__

    def without_hf(name, *args, **kwargs):                       # exercise the plain-HTTPS fallback as well
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_hf)
    monkeypatch.setattr(urllib.request, "urlopen", no_hub)
    with pytest.raises(zoo.ArtifactNotPublishedError, match="not published on the Hugging Face Hub yet"):
        pp.datasets.load("single_wheel_tests", split="all")


@pytest.mark.parametrize("name", HUB_ONLY_DATASETS)
def test_hub_only_dataset_is_documented(name):
    info = pp.datasets.info(name)
    assert info.license == "cc-by-4.0" and "10.5281/zenodo.23343062" in info.citation
    if name.endswith(("li2021", "li2021_nu1e-3")):
        assert set(info.splits) == {"train", "test"} and info.splits["train"]["n"] == 1000
        assert info.splits["test"]["n"] == 200
        assert "Li" in info.citation and "rel. L2" in info.verification
    elif name == "thermal_channel_cfd":                            # heated channel: solver verification and GCI
        assert sum(v["n"] for v in info.splits.values()) == 82 and info.splits["train"]["n"] == 48
        assert "Nusselt" in info.verification and "GCI" in info.verification
    elif name == "cylinder_wake_lbm":                              # cylinder wake: resolution study
        assert {s: v["n"] for s, v in info.splits.items()} == {"train": 480, "test": 240}
        assert "Poiseuille" in info.verification and "D = 40" in info.verification
    else:                                                          # airfoil fields: the 436-run campaign
        assert {s: v["n"] for s, v in info.splits.items()} == {"train": 340, "test": 60, "naca_reference": 36}
        assert "reproduce" in info.verification and "GCI" in info.verification
    assert {f for s in info.splits for f in pp.datasets.split_files(name, s)} == set(info.files)
    assert all(d["dtype"] and d["description"] for d in info.columns.values())
    assert all(not f.get("bundled") for f in info.files.values())


def test_blackhole_dataset_is_documented_with_its_convergence_study():
    info = pp.datasets.info("blackhole_riaf_density_256")
    assert {"train", "val", "test", "ood_alpha0.3", "convergence"} <= set(info.splits)
    assert info.splits["test"]["n"] == info.splits["val"]["n"] == 401 and info.splits["train"]["n"] == 4 * 401
    assert "Resolution study" in info.verification and "Not converged" in info.verification
    assert "trajectory" in info.split_rule
    assert {f for s in info.splits for f in pp.datasets.split_files("blackhole_riaf_density_256", s)} == set(info.files)
    assert all(not f.get("bundled") and f["size"] < 100_000_000 for f in info.files.values())


def test_hub_only_sharded_dataset_downloads_only_the_split(tmp_path, monkeypatch, isolated_cache):
    """A Hub-only dataset stored as <split>.npz / <split>-NN.npz: loading a split fetches only its files, shards are
    concatenated in order, and every file is checked against the manifest."""
    hub = pytest.importorskip("huggingface_hub")
    served = tmp_path / "hub"
    rows = {"train": [np.arange(0, 3), np.arange(3, 5)], "test": [np.arange(5, 7)]}
    files = {}
    for split, parts in rows.items():
        for j, r in enumerate(parts):
            fn = f"{split}-{j:02d}.npz" if len(parts) > 1 else f"{split}.npz"
            served.mkdir(exist_ok=True)
            np.savez(served / fn, **{f"{split}__index": r, f"{split}__u": np.ones((len(r), 4, 4)) * r[:, None, None]})
            files[fn] = {"sha256": art.sha256_file(served / fn), "size": (served / fn).stat().st_size}
    man = json.loads(art.MANIFEST.read_text())
    man["datasets"]["toy_sharded"] = {
        "version": "1.0.0", "revision": "v1.0.0", "hf_repo": "PINNeAPPle-Labs/toy-sharded", "repo_type": "dataset",
        "title": "toy", "description": "toy", "license": "cc-by-4.0", "source": "test", "verification": "test",
        "citation": "", "tags": [], "splits": {"train": {"n": 5, "description": ""}, "test": {"n": 2, "description": ""}},
        "columns": {"index": {"unit": "-", "description": "row", "dtype": "int64"},
                    "u": {"unit": "-", "description": "field", "dtype": "float64[4, 4]"}},
        "files": files}
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(man))
    monkeypatch.setattr(art, "MANIFEST", mpath)
    calls = []

    def fake(repo_id, filename, *, revision, repo_type, local_dir):
        calls.append(filename)
        out = Path(local_dir) / filename
        out.write_bytes((served / filename).read_bytes())
        return str(out)

    monkeypatch.setattr(hub, "hf_hub_download", fake)
    test = pp.datasets.load("toy_sharded", split="test")
    assert calls == ["test.npz"] and list(test["index"]) == [5, 6]
    train = pp.datasets.load("toy_sharded", split="train")
    assert calls[1:] == ["train-00.npz", "train-01.npz"] and list(train["index"]) == [0, 1, 2, 3, 4]
    assert train["u"].shape == (5, 4, 4) and train["u"][4, 0, 0] == 4
    assert pp.datasets.status("toy_sharded") == dict.fromkeys(files, "cached")
    with pytest.raises(KeyError, match="no split"):
        pp.datasets.load("toy_sharded", split="val")
    (served / "test.npz").write_bytes((served / "train-01.npz").read_bytes())    # tampered upload
    shutil.rmtree(isolated_cache)
    with pytest.raises(zoo.ChecksumMismatchError):
        pp.datasets.load("toy_sharded", split="test")


# ------------------------------------------------------------------ fine-tuning guard
def test_finetune_guard_refuses_a_worse_model(tmp_path):
    d = pp.datasets.load("rover_contact_grc1_viper", split="test")
    X, Y = d.xy(["slip", "sinkage_m"], ["Fx_N", "Fz_N", "My_Nm"])
    res = zoo.finetune("rover_contact_grc1_viper", (X[:300], 1.3 * Y[:300]), epochs=10, lr=1e-3, replay=False)
    assert not res.accepted and res.after["test/Fx_rmse_N"] > res.before["test/Fx_rmse_N"]
    with pytest.raises(zoo.FinetuneRejectedError):
        res.save(tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    with pytest.raises(zoo.FinetuneRejectedError):
        zoo.finetune("rover_contact_grc1_viper", (X[:300], 1.3 * Y[:300]), epochs=10, lr=1e-3, replay=False,
                     save_to=tmp_path / "refused2")
    assert not (tmp_path / "refused2").exists()
    p = res.save(tmp_path / "forced", force=True)
    card = json.loads((p / "model_card.json").read_text())
    assert card["data_lineage"]["guard"]["accepted"] is False
    # the original is untouched
    assert zoo.evaluate("rover_contact_grc1_viper")["matches_card"]


def test_finetune_accepted_round_trip_and_registry(tmp_path):
    from pinneapple_registry import ArtifactRegistry
    d = pp.datasets.load("heatsink_forced_convection", split="val")
    res = zoo.finetune("heatsink_forced_mlp", d, epochs=1, lr=0.0, save_to=tmp_path / "ft",
                       registry=ArtifactRegistry(str(tmp_path / "reg")))
    assert res.accepted and res.saved_to
    m2 = zoo.load_dir(tmp_path / "ft")
    assert m2.card.version.startswith("1.0.0+ft.")
    assert zoo.evaluate(m2, "heatsink_forced_convection")["metrics"]["R_mean_abs_pct"] == pytest.approx(
        res.before["test/R_mean_abs_pct"], rel=1e-6)
    reg = ArtifactRegistry(str(tmp_path / "reg"))
    assert reg.models.latest("heatsink_forced_mlp-finetuned")


def test_finetune_replay_masks_nan_targets():
    d = pp.datasets.load("airfoil_rans_cst_re4e6", split="naca_reference")
    res = zoo.finetune("airfoil_cst_rans_mlp", d, epochs=1, lr=0.0, batch=64)
    assert res.accepted and np.isfinite(res.history).all()


# ------------------------------------------------------------------ benchmark and publishing
def test_benchmark_via_pp_benchmark(tmp_path):
    pytest.importorskip("pinneapple_analysis.benchmark")
    res = zoo.benchmark("rover_contact_grc1_viper", budget_s=2, out_dir=tmp_path / "b", log=lambda *a: None)
    md = res.to_markdown()
    assert "Zoo model (pre-trained)" in md and "trained from scratch" in md


def test_benchmark_without_pp_benchmark_is_explicit(monkeypatch):
    import importlib.util
    if importlib.util.find_spec("pinneapple_analysis.benchmark") is not None:
        pytest.skip("pp.benchmark is installed")
    with pytest.raises(ImportError, match="pp.benchmark"):
        zoo.benchmark("rover_contact_grc1_viper", budget_s=1)


def test_publish_script_dry_run_and_no_token(monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("publish_to_hub", Path(__file__).resolve().parents[1] /
                                                  "scripts/zoo/publish_to_hub.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for name in HUB_ONLY_DATASETS:                                  # no staging directory: skipped, not an error
        assert f"skip dataset {name}" in out
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert mod.main([]) == 0
    assert "HF_TOKEN is not set" in capsys.readouterr().out
    items = {it["name"]: it for it in mod.plan()}
    assert "10.5281/zenodo.23343062" in items["single_wheel_tests"]["readme"]


def test_publish_script_uses_the_staging_directory(tmp_path, monkeypatch, capsys):
    """A Hub-only item is uploaded only from the staging directory, whose files must match the manifest."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("publish_to_hub", Path(__file__).resolve().parents[1] /
                                                  "scripts/zoo/publish_to_hub.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    staged = tmp_path / "staging" / "toy_hub_only"
    staged.mkdir(parents=True)
    np.savez(staged / "test.npz", test__x=np.arange(3))
    man = json.loads(art.MANIFEST.read_text())
    man["datasets"]["toy_hub_only"] = {
        **man["datasets"]["single_wheel_tests"], "hf_repo": "PINNeAPPle-Labs/toy-hub-only",
        "splits": {"test": {"n": 3, "description": ""}}, "columns": {},
        "files": {"test.npz": {"sha256": art.sha256_file(staged / "test.npz"), "size": 1}}}
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(man))
    monkeypatch.setattr(art, "MANIFEST", mpath)
    assert "toy_hub_only" not in {it["name"] for it in mod.plan()}            # no staging: skipped
    assert "skip dataset toy_hub_only" in capsys.readouterr().out
    items = {it["name"]: it for it in mod.plan(tmp_path / "staging")}
    assert items["toy_hub_only"]["hub_only"] and items["toy_hub_only"]["files"]["test.npz"] == staged / "test.npz"
    (staged / "test.npz").write_bytes(b"not the data")
    with pytest.raises(SystemExit, match="SHA-256"):                # a staged file must match the manifest
        mod.plan(tmp_path / "staging")


def test_publish_keeps_the_files_of_a_dataset_named_like_a_model(tmp_path, monkeypatch):
    """rover_contact_grc1_viper is a model and a dataset: publishing the model first must not delete the dataset's
    Parquet copies before they are committed (one working directory per kind)."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")
    import huggingface_hub

    from pinneapple_hub.zoo import publish
    committed = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, *a, **k):
            pass

        def list_repo_files(self, *a, **k):
            return []

        def create_commit(self, repo, operations, **k):
            for op in operations:
                src = op.path_or_fileobj
                if isinstance(src, str):
                    assert Path(src).is_file(), (repo, op.path_in_repo)
                committed.append((repo, op.path_in_repo))

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    items = publish.plan(work=tmp_path, only=["rover_contact_grc1_viper"])
    assert [it["kind"] for it in items] == ["models", "datasets"]
    assert publish.publish(items, "token", work=tmp_path, tags=False) == []
    assert any(p.endswith(".parquet") for _, p in committed)


def test_catalogue_page_is_up_to_date():
    """docs/guides/zoo_catalogue.md is generated by pp.zoo.catalogue(); regenerate it when the zoo changes:
    python -c "import pinneapple as pp; print(pp.zoo.catalogue())" > docs/guides/zoo_catalogue.md"""
    page = (Path(__file__).resolve().parents[1] / "docs/guides/zoo_catalogue.md").read_text()
    md = pp.zoo.catalogue()
    assert page.strip() == md.strip()
    for name in MODELS + DATASETS + LPM_MODELS + LPM_DATASETS + INDUSTRIAL_MODELS:
        assert f"`{name}`" in md


def test_the_report_page_covers_every_item_with_its_command():
    """docs/MODELS_AND_DATASETS.md is generated by scripts/zoo/build_report.py (regenerate it, and the PDF, when the
    zoo changes). The page is the only place a reader finds the command that calls a model, so a release that forgot
    to regenerate it leaves a model undocumented."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = (docs / "MODELS_AND_DATASETS.md").read_text()
    assert "## How to use this, step by step" in page
    assert page.count("**Call it**") == len(pp.zoo.list())
    assert page.count("**Load it**") == len(pp.datasets.list())
    assert page.count("**Fine-tune it**") == len(pp.zoo.list())
    for name in MODELS + DATASETS + LPM_MODELS + LPM_DATASETS + INDUSTRIAL_MODELS:
        assert name in page
    assert (docs / "MODELS_AND_DATASETS.pdf").read_bytes()[:5] == b"%PDF-"

