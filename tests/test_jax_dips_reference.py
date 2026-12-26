"""Optional JAX-DIPS native reference and fail-closed host regressions."""

import os

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.jax_dips import (
    JAXDIPSUnavailable,
    run_jax_dips_reference,
)


def test_missing_runtime(tmp_path):
    out = tmp_path / "missing"
    with pytest.raises(JAXDIPSUnavailable, match="runtime unavailable"):
        run_jax_dips_reference(out, checkout=tmp_path, python=tmp_path / "no-python")
    assert (out / "worker.log").is_file()
    assert not (out / "report.json").exists()


def test_existing_output(tmp_path):
    p = tmp_path / "sentinel.txt"
    p.write_text("keep")
    with pytest.raises(FileExistsError):
        run_jax_dips_reference(tmp_path, checkout=tmp_path)
    assert p.read_text() == "keep"


@pytest.mark.skipif(
    not (
        os.environ.get("PINNEAPPLE_JAX_DIPS_PYTHON")
        and os.environ.get("PINNEAPPLE_JAX_DIPS_CHECKOUT")
    ),
    reason="optional isolated native JAX-DIPS runtime not configured",
)
def test_native_interface(tmp_path):
    out = tmp_path / "native"
    report = run_jax_dips_reference(
        out,
        python=os.environ["PINNEAPPLE_JAX_DIPS_PYTHON"],
        checkout=os.environ["PINNEAPPLE_JAX_DIPS_CHECKOUT"],
    )
    assert report["native"] is True
    assert report["verification"]["status"] == "REVIEW"
    assert report["installed_source_hashes"]
    assert len(report["levels"]) == 3
    fine = report["levels"][-1]
    assert fine["relative_volume_drift"] < 0.05
    assert fine["max_relative_area_error"] < 0.05
    with np.load(out / "interface_33.npz", allow_pickle=False) as a:
        assert a["coordinates"].shape == (33**3, 3)
        assert a["phi"].shape == (3, 33**3)
        assert np.allclose(a["cell_volume"].sum(axis=1), fine["volume"])
