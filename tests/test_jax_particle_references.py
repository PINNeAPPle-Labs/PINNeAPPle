"""Regression tests for the isolated upstream JAX particle references."""

import os
from pathlib import Path

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.jax_particles import (
    JAXParticleUnavailable,
    run_jax_md_reference,
    run_jax_sph_reference,
)


def test_missing_runtime_fails_closed(tmp_path):
    out = tmp_path / "unavailable"
    with pytest.raises(JAXParticleUnavailable, match="runtime unavailable"):
        run_jax_md_reference(out, python=tmp_path / "nonexistent-python")
    assert (out / "worker.log").is_file()
    assert not (out / "report.json").exists()


def test_existing_output_preserved(tmp_path):
    sentinel = tmp_path / "important"
    sentinel.write_text("existing user data")
    with pytest.raises(FileExistsError):
        run_jax_md_reference(tmp_path)
    assert sentinel.read_text() == "existing user data"


def test_sph_requires_checkout(tmp_path):
    with pytest.raises(ValueError, match="checkout"):
        run_jax_sph_reference(tmp_path / "missing", checkout=None)


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_JAX_MD_PYTHON"),
    reason="isolated native JAX-MD runtime not configured",
)
def test_native_jax_md(tmp_path):
    out = tmp_path / "md"
    report = run_jax_md_reference(out, python=os.environ["PINNEAPPLE_JAX_MD_PYTHON"])
    assert report["backend"] == "JAX-MD"
    assert report["native"]
    assert report["verification"]["status"] == "REVIEW"
    assert len(report["levels"]) == 3
    with np.load(out / "md_400.npz", allow_pickle=False) as a:
        assert a["coordinates"].shape == (401, 2, 2)
        assert a["force"].shape == (401, 2, 2)
        assert np.max(abs(a["coordinates"] - a["exact_coordinates"])) < 1e-5


@pytest.mark.skipif(
    not (
        os.environ.get("PINNEAPPLE_JAX_SPH_PYTHON")
        and os.environ.get("PINNEAPPLE_JAX_SPH_CHECKOUT")
    ),
    reason="isolated native JAX-SPH runtime not configured",
)
def test_native_jax_sph(tmp_path):
    out = tmp_path / "sph"
    report = run_jax_sph_reference(
        out,
        python=os.environ["PINNEAPPLE_JAX_SPH_PYTHON"],
        checkout=Path(os.environ["PINNEAPPLE_JAX_SPH_CHECKOUT"]),
    )
    assert report["backend"] == "JAX-SPH"
    assert report["native"]
    assert report["verification"]["status"] == "REVIEW"
    assert len(report["levels"]) == 3
    with np.load(out / "sph_40" / "fields.npz", allow_pickle=False) as a:
        assert a["coordinates"].shape == (5, 1600, 2)
        assert a["velocity"].shape == a["coordinates"].shape
        assert np.all(a["density"] > 0)
        assert np.allclose(a["mass"].sum(axis=1), a["mass"][0].sum())
        assert a["time"][0] > 0
