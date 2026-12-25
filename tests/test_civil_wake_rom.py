"""Deterministic whole-trajectory splits and native short LBM smoke."""

import importlib.util
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_wake_rom/run.py"
SPEC = importlib.util.spec_from_file_location("civil_wake_rom", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_disjoint_groups_and_macro_balance():
    assert study.plans() == study.plans()
    assert sorted(i for ids in study.SPLIT.values() for i in ids) == list(range(10))
    assert len({p["perturb_seed"] for p in study.plans()}) == 10
    rho = np.ones((3, 5, 4))
    ux = np.ones_like(rho) * 0.1
    mask = np.zeros((5, 4), dtype=bool)
    assert study.macro_balance(rho, ux, mask, 1) == 0.0
    rho[1, 2, 2] += 1
    assert study.macro_balance(rho, ux, mask, 1) > 0.0


def test_rollout_starts_with_projected_observation():
    x = np.array([1.0, 2.0])
    mean = np.zeros(2)
    basis = np.eye(2)
    pred = study.model_rollout(x, mean, basis, np.eye(2), np.zeros(2), 3)
    assert np.array_equal(pred, np.broadcast_to(x, (4, 2)))


def test_native_lbm_smoke(tmp_path):
    m = study.native(
        {"Re": 80.0, "perturb_seed": study.SEED}, 12, tmp_path / "native", steps=120, save=30
    )
    assert m["finite"]
    d = np.load(tmp_path / "native" / "snapshots.npz")
    assert d["rho"].shape == (4, 144, 60)
    assert d["final_populations"].shape == (9, 144, 60)
    assert np.isfinite(d["ux"]).all()
