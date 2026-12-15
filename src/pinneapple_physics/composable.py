"""Public opt-in foundation facade; existing pp.physics APIs remain unchanged."""
from .foundation_library import build_library
from .mathematical_library import register_operators
from .physical_laws_library import register_laws
from .foundation import equation, edit_equation, physical_law, physical_model, material
from .equation_tools import add_term, compile_residual, symbolic_residual
from .differential_equations import compile_differential
from .foundation_verification import verify_equation
from .entity_storage import save_registry, load_registry

from .engineering_equations import register_engineering, catalog_variants

from .coupled_foundation import register_coupled, compile_model

def library(*, catalog=True):
    registry=build_library(catalog=catalog)
    register_operators(registry)
    register_laws(registry)
    register_engineering(registry)
    register_coupled(registry)
    return registry

from .equation_editor import substitute, remove_term, simplify, differentiate

def restore_library(path):
    """Restore only handlers from identical trusted builtin definitions."""
    restored=load_registry(path)
    trusted=library(catalog=False)
    for e in trusted.search():
        try:
            actual=restored.load(e.id,e.version)
        except KeyError:
            continue
        if actual.ref()!=e.ref():
            continue
        for op in trusted.capabilities(e.ref()):
            def handler(_ref=e.ref(), _op=op, **kwargs):
                return trusted.execute(_ref,_op,**kwargs)
            restored.bind(actual.ref(),op,handler)
    return restored
