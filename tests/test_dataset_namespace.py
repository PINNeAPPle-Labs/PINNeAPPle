"""The dataset namespace, and a format table that is a measurement rather than a promise.

The format test is the one that matters: a table claiming HDF5 support while ``h5py`` is absent is a
promise the first user discovers is false, so ``formats()`` reports what ``importlib`` finds on this
machine. The rest pins that the namespace is a door onto the container the library already has.
"""
from __future__ import annotations

import pytest

import pinneapple as pp

# --------------------------------------------------------------------------- the format table


def test_the_table_names_the_formats_the_program_asks_for():
    assert set(pp.dataset.formats()) == {
        "numpy", "csv", "torch", "hdf5", "zarr", "netcdf", "parquet", "xlsx", "vtk", "vtu", "openfoam",
    }


def test_availability_is_measured_by_looking_for_the_reader():
    import importlib.util

    for name, info in pp.dataset.formats().items():
        if info["reader"] in ("core", "pinneapple"):
            assert info["available"] is True, name
            continue
        assert info["available"] == (importlib.util.find_spec(info["reader"]) is not None), name


def test_numpy_and_csv_need_nothing_beyond_the_core():
    found = pp.dataset.formats()
    assert found["numpy"]["available"] and found["csv"]["available"]


def test_readable_and_unavailable_partition_the_table():
    found = pp.dataset.formats()
    assert sorted(pp.dataset.readable() + pp.dataset.unavailable()) == sorted(found)
    assert not set(pp.dataset.readable()) & set(pp.dataset.unavailable())


def test_a_missing_reader_is_reported_as_unavailable_not_hidden(monkeypatch):
    """The table must follow the probe: with the module made unfindable, the format is unavailable."""
    import importlib.util

    real = importlib.util.find_spec

    def fake(name, *args, **kwargs):
        if name == "h5py":
            return None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake)
    assert pp.dataset.formats()["hdf5"]["available"] is False
    assert "hdf5" in pp.dataset.unavailable()


# --------------------------------------------------------------------------- the container


def test_the_container_is_the_library_one():
    from pinneapple_data.schema import PhysicsDataBundle

    assert pp.dataset.PhysicsDataBundle is PhysicsDataBundle


def test_the_gates_are_the_library_ones():
    from pinneapple_data.schema import run_gates

    assert pp.dataset.run_gates is run_gates


def test_the_gate_names_are_the_ones_the_schema_defines():
    """The gates a bundle is checked against are the seven the program lists, in one place."""
    import inspect

    signature = inspect.signature(pp.dataset.run_gates)
    default = signature.parameters["gates"].default
    assert set(default) == {"integrity", "units", "location", "frame", "provenance", "conservation",
                            "reference"}


def test_the_registry_and_sample_are_reachable():
    assert pp.dataset.DatasetRegistry is not None
    assert pp.dataset.PhysicalSample is not None


# --------------------------------------------------------------------------- the namespace


def test_an_unknown_attribute_raises_rather_than_resolving():
    with pytest.raises(AttributeError):
        _ = pp.dataset.this_does_not_exist


def test_the_namespace_advertises_everything_it_exports():
    for name in pp.dataset.__all__:
        assert getattr(pp.dataset, name) is not None, name
