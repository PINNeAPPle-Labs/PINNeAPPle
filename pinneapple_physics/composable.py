"""Public opt-in foundation facade; existing pp.physics APIs remain unchanged."""
from .foundation_library import build_library
from .mathematical_library import register_operators
from .physical_laws_library import register_laws
from .foundation import equation, edit_equation, physical_law, physical_model, material
from .equation_tools import add_term, compile_residual, symbolic_residual
from .differential_equations import compile_differential
from .foundation_verification import verify_equation
from .entity_storage import save_registry, load_registry

def library(*, catalog=True):
    registry=build_library(catalog=catalog)
    register_operators(registry)
    register_laws(registry)
    return registry
