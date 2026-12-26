"""Public ROM report serialization for a mass-only or nondegenerate POD basis."""

import json
from pathlib import Path

import numpy as np
import pytest

from pinneapple_analysis.reduced_order import reduced_order_workflow
from pinneapple_analysis.reduced_order.workflow import write_snapshots
from pinneapple_flow import run
from pinneapple_flow.nodes_ext.reduced_order import build_flow


@pytest.mark.parametrize("mass_only", [True, False], ids=["mass-only", "nondegenerate"])
def test_pod_stability_survives_public_report_serialization(tmp_path, mass_only):
    times = np.arange(9, dtype=float)
    params = np.arange(3, dtype=float)
    snapshots = np.full((3, 9, 5), 0.1)
    if not mass_only:
        # One constant component and one zero-mean geometric sequence; DMD's
        # discrete eigenvalue is 0.9, with eight steps of growth.
        amplitude = (1 + params)[:, None, None] * (0.9**times)[None, :, None]
        snapshots = (
            np.ones((3, 9, 5)) + amplitude * np.array([1.0, -1.0, 0.0, 0.0, 0.0])[None, None, :]
        )
    source = write_snapshots(str(tmp_path / "snapshots.npz"), snapshots, times, params)
    options = {"snapshots_file": source, "methods": ["dmd", "opinf"], "repeats": 1}

    result = reduced_order_workflow(**options)
    assert result["basis"]["rank"] == (1 if mass_only else 2)
    # The public method payload must contain JSON null, not a fake zero or a
    # numeric formatting error, when no fluctuation spectrum exists.
    methods = json.loads(json.dumps(result["methods"], allow_nan=False))

    flow = build_flow(**options).flow()
    executed = run(flow, workdir=tmp_path / "run", only=["rom"], cache=False)
    assert executed.status == "done", executed.nodes
    assert executed.nodes["rom"]["status"] == "done"
    report_file = Path(executed.nodes["rom"]["workdir"]) / "report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report == executed.report("rom")
    tables = {table["title"]: table for table in report["tables"]}
    growth_index = tables["roms"]["columns"].index("growth")
    rows = {row[0]: row for row in tables["roms"]["rows"]}
    checks = {row[0]: row[1:] for row in tables["checks"]["rows"]}

    for method in ("dmd", "opinf"):
        row = methods[method]
        assert row["passed"]
        assert rows[method][-1] == "pass"
        if mass_only:
            assert row["max_eigenvalue"] is None
            assert row["growth_factor"] is None
            assert rows[method][growth_index] is None
            assert checks[method + ".stability"] == [
                "skip",
                "not applicable: the basis has no fluctuation modes",
            ]
        else:
            expected_eigenvalue = 0.9 if method == "dmd" else np.log(0.9)
            assert row["max_eigenvalue"] == pytest.approx(expected_eigenvalue, rel=1e-3)
            assert row["growth_factor"] == pytest.approx(0.9**8, rel=1e-3)
            assert rows[method][growth_index] == pytest.approx(row["growth_factor"])
            state, detail = checks[method + ".stability"]
            assert state == "pass"
            assert f"= {row['max_eigenvalue']:.4g};" in detail
            assert f"horizon {row['growth_factor']:.4g}" in detail
