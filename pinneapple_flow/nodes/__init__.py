"""Built-in node types (imported by :data:`pinneapple_flow.registry.REGISTRY` on first use)."""
from ..libcalls import auto_specs, library_specs
from ..registry import REGISTRY
from . import (  # noqa: F401
    analysis,
    analysis_cards,
    autolab,
    body_study,
    cfd_pipeline,
    condense,
    data,
    futures,
    immersed,
    lpm,
    methods,
    physics_learning,
    presets,
    problem,
    query,
    reason,
    science,
    solvers,
    surrogates,
    systems,
    twin_nodes,
    vehicle,
    viz,
)

for _spec in library_specs() + auto_specs():
    REGISTRY.register(_spec)

from .. import nodes_ext  # noqa: E402,F401 - the example-domain nodes (pinneapple_flow/nodes_ext)
