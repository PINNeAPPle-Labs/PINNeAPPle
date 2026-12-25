"""The dataset record says how many cases the splits use, not only how many the dataset holds."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pinneapple_arena.fieldbench import ExperimentSettings, run_experiment  # noqa: E402
from pinneapple_arena.fieldbench.protocol import FieldDataset, FieldSample  # noqa: E402


def test_a_case_in_no_split_is_not_counted_as_scored(tmp_path):
    rng = np.random.default_rng(0)
    samples = [FieldSample(id=f"c{i}", points=rng.uniform(0, 1, (16, 3)).astype(np.float32),
                           values=rng.uniform(0, 1, (16, 1)).astype(np.float32), meta={"geometry_id": f"g{i}"})
               for i in range(4)]
    dataset = FieldDataset(name="toy", samples=samples, splits={"train": ["c0"], "val": ["c1"], "test": ["c2"]})

    result = run_experiment(dataset, architectures=["pointnet"], out_dir=tmp_path,
                            settings=ExperimentSettings(epochs=1, seeds=(0,), n_boot=10))

    assert result["dataset"]["n_cases"] == 4
    assert result["dataset"]["n_scored_cases"] == 3
    assert "cases: 4 (3 in a split)" in Path(result["paths"]["report"]).read_text(encoding="utf-8")
