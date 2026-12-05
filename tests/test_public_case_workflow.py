from types import SimpleNamespace
import pinneapple as pp
from pinneapple.case_dataset import CaseDataset


def test_public_fit_dispatch():
    data = CaseDataset((), {})
    runner = SimpleNamespace(fit=lambda dataset, **kwargs: (dataset, kwargs))
    result, settings = pp.surrogate.fit(data, architecture="gnn", workflow=runner, seed=42)
    assert result is data
    assert settings["architecture"] == "gnn"
    assert settings["seed"] == 42


def test_public_benchmark_dispatch():
    data = CaseDataset((), {})
    runner = SimpleNamespace(benchmark=lambda dataset, **kwargs: kwargs)
    result = pp.surrogate.benchmark(data, architectures=["fno", "gnn"], workflow=runner)
    assert result["architectures"] == ("fno", "gnn")


def test_data_namespace_compatibility():
    assert callable(pp.data.load)
    assert callable(pp.data.load_dataset)
