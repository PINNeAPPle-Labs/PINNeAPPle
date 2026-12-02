"""Chunked (Zarr) datasets for the lab (#443).

The npz writer already holds one shard in memory while writing; what a cluster-scale run needs is for the *reader*
to do the same, and for the store to be addressable without loading it. These tests check the round trip, and then
check the property that matters: a pass over the dataset decompresses one chunk per field and nothing else, which is
measured by watching every slice zarr is asked for rather than by trusting the code.

    python -m pytest tests/test_lab_dataset_zarr.py -q
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from pinneapple_lab.dataset import DatasetWriter, read_dataset

zarr = pytest.importorskip("zarr")


def _write(folder: str, n: int = 10, shard_size: int = 4, **kw) -> dict:
    w = DatasetWriter(folder, name="curves", description="a decaying curve", units={"y": "m"},
                      shard_size=shard_size, **kw)
    for i in range(n):
        w.add(t=float(i), label="up" if i % 2 else "down", y=np.array([i + 0.5, i + 1.5]))
    return w.close()


def test_a_chunked_dataset_round_trips(tmp_path):
    folder = str(tmp_path)
    card = _write(folder, format="zarr")
    samples = list(read_dataset(folder))
    assert len(samples) == 10
    assert card["format"] == "zarr" and card["n_samples"] == 10 and card["shards"] == 3
    for i, s in enumerate(samples):
        assert s["t"] == float(i) and s["label"] == ("up" if i % 2 else "down")
        assert np.allclose(s["y"], [i + 0.5, i + 1.5]), "the shard is addressed by its own row index"


def test_the_store_is_chunked_by_shard(tmp_path):
    _write(str(tmp_path), format="zarr", shard_size=4)
    group = zarr.open_group(os.path.join(str(tmp_path), "samples.zarr"), mode="r")
    assert group["y"].chunks[0] == 4, "one chunk per shard is the whole point: a reader loads one shard at a time"
    assert group["y"].shape == (10, 2)


def test_a_pass_reads_one_chunk_per_field_per_shard(tmp_path, monkeypatch):
    """The streaming claim, measured: every slice zarr is asked for stays inside a single chunk."""
    folder = str(tmp_path)
    _write(folder, format="zarr", shard_size=4)
    reads: list[tuple[str, int, int]] = []
    original = zarr.Array.__getitem__

    def spy(self, key):
        if isinstance(key, slice):
            reads.append((self.path, int(key.start or 0), int(key.stop)))
        return original(self, key)

    monkeypatch.setattr(zarr.Array, "__getitem__", spy)
    samples = list(read_dataset(folder))
    assert len(samples) == 10
    for path, start, stop in reads:
        assert stop - start <= 4, f"{path} was read in one go over {stop - start} rows, more than one chunk"
    # one array field, three shards: the third shard holds two samples, so the read is clamped to the stored extent
    assert reads == [("y", 0, 4), ("y", 4, 8), ("y", 8, 10)]


def test_a_ragged_field_is_refused_by_the_chunked_writer(tmp_path):
    w = DatasetWriter(str(tmp_path), name="ragged", shard_size=2, format="zarr")
    w.add(y=np.zeros(3))
    with pytest.raises(ValueError, match="ragged"):
        w.add(y=np.zeros(4))          # the shard is flushed on the second sample, where the shapes disagree


def test_a_field_that_appears_only_in_a_later_shard_is_refused(tmp_path):
    """Its earlier rows would read back as fill values: a silent wrong answer rather than a missing one."""
    w = DatasetWriter(str(tmp_path), name="late", shard_size=2, format="zarr")
    w.add(y=np.zeros(2))
    w.add(y=np.zeros(2))
    w.add(y=np.zeros(2), z=np.zeros(2))
    with pytest.raises(ValueError, match="same array fields"):
        w.add(y=np.zeros(2), z=np.zeros(2))


def test_a_ragged_field_still_works_with_npz(tmp_path):
    w = DatasetWriter(str(tmp_path), name="ragged", shard_size=2)
    w.add(y=np.zeros(3))
    w.add(y=np.zeros(4))
    w.close()
    assert [len(s["y"]) for s in read_dataset(str(tmp_path))] == [3, 4]

def test_zarr_two_is_refused_with_the_reason(tmp_path, monkeypatch):
    """Growing an array shard by shard is a zarr 3 behaviour; saying so beats writing a corrupt store."""
    monkeypatch.setattr(zarr, "__version__", "2.18.7")
    with pytest.raises(ValueError, match="needs zarr>=3"):
        DatasetWriter(str(tmp_path), name="old", format="zarr")


def test_an_unknown_format_is_refused(tmp_path):
    with pytest.raises(ValueError, match="'npz' or 'zarr'"):
        DatasetWriter(str(tmp_path), name="x", format="parquet")


def test_the_card_describes_the_store(tmp_path):
    folder = str(tmp_path)
    _write(folder, format="zarr", shard_size=4)
    card = json.load(open(os.path.join(folder, "card.json")))
    assert card["format"] == "zarr" and card["shard_size"] == 4
    assert card["schema"]["y"]["shape"] == [2] and card["schema"]["t"]["kind"] == "scalar"
    assert len(card["sha1"]) == 40, "the content hash covers the written store, as it does for npz"


def test_the_writer_never_buffers_more_than_a_shard(tmp_path):
    w = DatasetWriter(str(tmp_path), name="big", shard_size=3, format="zarr")
    seen = []
    for i in range(10):
        w.add(y=np.array([i]))
        seen.append(len(w._buf))
    w.close()
    assert max(seen) <= 3


def test_the_experiment_context_can_ask_for_a_chunked_dataset(tmp_path):
    """An experiment that produces millions of samples asks the run for a store it can stream."""
    from pinneapple_lab.context import RunContext

    run_dir = os.path.join(str(tmp_path), "run")
    ctx = RunContext(run_dir, {}, "chunked", "r1")
    ds = ctx.dataset("fields", format="zarr", shard_size=2)
    for i in range(3):
        ds.add(field=np.array([i, 2 * i]))
    ctx.close()
    assert os.path.isdir(os.path.join(run_dir, "datasets", "fields", "samples.zarr"))
    assert [s["field"][1] for s in read_dataset(os.path.join(run_dir, "datasets", "fields"))] == [0, 2, 4]
