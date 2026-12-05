"""High-level workflow entry points; existing backends remain authoritative."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path


def pipeline(config):
    """Construct the existing surrogate pipeline without running a solver."""
    from pinneapple_pipeline import SurrogatePipeline
    if isinstance(config, Mapping):
        return SurrogatePipeline.from_config(dict(config))
    if isinstance(config, (str, Path)):
        return SurrogatePipeline.from_yaml(config)
    return SurrogatePipeline.from_config(config)


def fit(config, *, architecture=None):
    """Run a configured surrogate workflow, optionally overriding its family.

    External datasets must already satisfy the existing pipeline file contract.
    Verification and rejection policy are owned by SurrogatePipeline.
    """
    if architecture is not None:
        if not isinstance(config, Mapping):
            raise TypeError("Architecture overrides require a mapping configuration")
        config = dict(config)
        config["architecture"] = {
            **dict(config.get("architecture", {})), "family": architecture
        }
    return pipeline(config).run()


def benchmark(config, *, architectures):
    """Run the existing candidate selection backend with explicit candidates."""
    if isinstance(architectures, str):
        raise TypeError("Pass a sequence of architecture names")
    candidates = tuple(architectures)
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Provide distinct architecture names")
    if not isinstance(config, Mapping):
        raise TypeError("Benchmark requires a mapping configuration")
    config = dict(config)
    config["architecture"] = {
        **dict(config.get("architecture", {})),
        "family": "auto", "candidates": candidates,
    }
    return pipeline(config).run()
