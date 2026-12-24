"""Real explicit CalculiX guided automotive elastic impact (not quasistatic crash proxy)."""

import hashlib
import json

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.calculix.automotive_impact import (
    GuidedImpact,
    build_guided_impact,
    read_impact_energy,
    run_guided_impact,
)
from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable

REAL = pytest.mark.skipif(ccx_executable() is None, reason="native CalculiX executable required")


def test_deck_is_explicit_dynamic_contact_with_initial_velocity_no_static_proxy():
    cfg = GuidedImpact()
    built = build_guided_impact(cfg)
    deck = built.case.files()["job.inp"].decode("ascii")
    assert "*DYNAMIC, EXPLICIT=2" in deck
    assert "*INITIAL CONDITIONS, TYPE=VELOCITY\nMOVING, 1, 2" in deck
    assert "TYPE=SURFACE TO SURFACE" in deck
    assert "*STATIC" not in deck and "*CLOAD" not in deck
    assert "ELKE, ELSE" in deck and "*CONTACT FILE" in deck
    assert len(built.coupon.cells) == cfg.nx * cfg.ny * cfg.nz
    assert set(built.coupon.nodes).isdisjoint(built.barrier.nodes)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed": 10.0},
        {"speed": 0.0},
        {"young_modulus": float("nan")},
        {"nx": 20.5},
        {"nx": 0},
        {"gap": 0.1},
        {"max_time_increment": 0.01},
        {"contact_penalty_scale": -1.0},
        {"end_time": 1e-5},
        {"output_every": 10000},
    ],
)
def test_invalid_or_out_of_scope_config_rejected(kwargs):
    with pytest.raises(ValueError):
        GuidedImpact(**kwargs)


def _energy_block(t, kinetic=0.05):
    return f"""
 actual total time={t}
 initial energy (at start of step) = 0.08
 netto work = 0.0
 internal energy = 0.03
 kinetic energy = {kinetic}
 elastic contact energy = 0.0
 energy lost due to friction = 0.0
 total energy  = 0.08
"""


def test_native_energy_parser_requires_complete_finite_ordered_frames():
    a = _energy_block(0.1) + _energy_block(0.2, kinetic=0.04)
    e = read_impact_energy(a)
    np.testing.assert_array_equal(e.time, [0.1, 0.2])
    np.testing.assert_array_equal(e.kinetic, [0.05, 0.04])
    for bad in (
        "",
        _energy_block(0.1),
        a.replace("kinetic energy = 0.04", "kinetic energy = nan"),
        a.replace("internal energy = 0.03", "absent"),
        _energy_block(0.1) + _energy_block(0.1),
    ):
        with pytest.raises(ValueError):
            read_impact_energy(bad)


@REAL
@pytest.mark.parametrize("config", [GuidedImpact(), GuidedImpact(speed=1, young_modulus=2e8)])
def test_native_impact_impulse_rebound_energy_and_fields(tmp_path, config):
    run = run_guided_impact(config, tmp_path / "crash")
    m = run.metrics
    assert m["native_completed"] and m["native_version"]
    assert m["numerical_screen"] == "PASS" and all(m["checks"].values())
    assert m["rebound_observed"] and m["native_output_frames"] >= 50
    assert m["max_energy_residual_relative_initial"] < 0.015
    assert m["momentum_residual_relative_initial"] < 0.03
    assert m["wall_impulse_Ns"] == pytest.approx(-2 * config.mass * config.speed, rel=0.03)
    assert m["final_mean_coupon_velocity_m_s"] == pytest.approx(-config.speed, rel=0.05)
    # Dynamic contact force is oscillatory and not the ideal wave plateau;
    # independently check average force over a mid-contact time window.
    start = config.gap / config.speed
    t_ref = config.length / config.wave_speed
    mask = (run.time > start + 0.4 * t_ref) & (run.time < start + 1.4 * t_ref)
    assert np.mean(-run.wall_force[mask]) == pytest.approx(config.reference_force, rel=0.10)
    assert m["max_internal_energy_J"] > 0.85 * config.initial_kinetic_energy
    assert m["final_kinetic_energy_J"] > 0.9 * config.initial_kinetic_energy
    assert 0 < m["max_penetration_m"] < 0.001 * config.length
    assert json.loads((run.native.workdir / "impact_metrics.json").read_text()) == m
    data = run.native.workdir / "impact_fields.npz"
    assert hashlib.sha256(data.read_bytes()).hexdigest() == m["field_artifact_sha256"]
    with np.load(data) as a:
        assert a["displacement_m"].shape == (len(run.time), len(run.native.frd.node_ids), 3)
        assert a["stress_Pa"].shape[-1] == 6
        np.testing.assert_array_equal(a["node_ids"], run.native.frd.node_ids)
        np.testing.assert_array_equal(a["time_s"], run.time)
        np.testing.assert_array_equal(a["wall_force_N"], run.wall_force)


@REAL
def test_native_mesh_and_time_refinement(tmp_path):
    coarse = run_guided_impact(GuidedImpact(), tmp_path / "coarse").metrics
    fine = run_guided_impact(
        GuidedImpact(nx=40, max_time_increment=5e-7, output_every=20), tmp_path / "fine"
    ).metrics
    assert fine["numerical_screen"] == "PASS"
    assert fine["max_penetration_m"] < 0.7 * coarse["max_penetration_m"]
    assert (
        fine["max_energy_residual_relative_initial"]
        < coarse["max_energy_residual_relative_initial"]
    )
    assert fine["wall_impulse_Ns"] == pytest.approx(coarse["wall_impulse_Ns"], rel=0.02)
    assert fine["peak_compressive_support_force_N"] == pytest.approx(
        coarse["peak_compressive_support_force_N"], rel=0.05
    )


@REAL
def test_native_irregular_duration_matches_ascii_frame_precision(tmp_path):
    # A deterministic previously failing sampled geometry/operating tuple.
    # FRD's six-significant-digit time and energy log's seven-digit time
    # describe the same strictly ordered frames but can differ by >2 ppm.
    L, width, depth = 0.10547846749285816, 0.01961872028258322, 0.018245841143617166
    E, rho, speed = 80661105.42114116, 1062.6540478400545, 2.412755577277722
    wave = np.sqrt(E / rho)
    end = 0.0002 / speed + 0.75 * L / wave
    dt = min(end / 500, 0.05 * min(L / 20, width, depth) / wave)
    cfg = GuidedImpact(
        length=L,
        width=width,
        depth=depth,
        young_modulus=E,
        density=rho,
        speed=speed,
        end_time=end,
        max_time_increment=dt,
        output_every=5,
    )
    run = run_guided_impact(cfg, tmp_path / "irregular")
    ftime = np.array([f.abscissa for f in run.native.frd.fields if f.name == "DISP"])
    assert len(ftime) == len(run.time) and np.all(np.diff(ftime) > 0)
    assert np.allclose(ftime, run.time, rtol=6e-6, atol=1e-12)
    assert not np.allclose(ftime, run.time, rtol=2e-6, atol=1e-12)
    assert run.metrics["numerical_screen"] == "PASS"
    assert run.time[-1] == pytest.approx(end, rel=2e-6)
