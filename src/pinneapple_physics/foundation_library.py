"""Canonical discovery plus a small explicit executable equation collection."""
from .dimensional_checks import check_dimensions
from .entities import PhysicsRegistry
from .equation_tools import compile_residual
from .foundation import equation, from_catalog, physical_law, physical_model


def build_library(*, catalog=True):
    registry = PhysicsRegistry()
    if catalog:
        from .library import inventory
        for entry in inventory("equation"):
            registry.register(from_catalog(entry, version="catalog-v1"))
    definitions = [
        equation("mechanics.newton", "1", lhs="m*a", rhs="F",
                 variables={"a":"m/s^2","F":"N"}, parameters={"m":"kg"}),
        equation("mechanics.mass_spring_damper", "1", lhs="m*a+c*v+k*x", rhs="F",
                 variables={"a":"m/s^2","v":"m/s","x":"m","F":"N"},
                 parameters={"m":"kg","c":"N*s/m","k":"N/m"}),
        equation("thermal.fourier_1d", "1", lhs="q", rhs="-k*dT_dx",
                 variables={"q":"W/m^2","dT_dx":"K/m"}, parameters={"k":"W/(m*K)"}),
        equation("electrical.ohm", "1", lhs="V", rhs="R*I",
                 variables={"V":"V","I":"A"}, parameters={"R":"ohm"}),
        equation("thermal.heat_1d", "1", lhs="dT_dt", rhs="alpha*d2T_dx2",
                 variables={"x":"m","t":"s","T":"K","dT_dt":"K/s","d2T_dx2":"K/m^2"},
                 parameters={"alpha":"m^2/s"}, source=("catalog:E4",)),
    ]
    for e in definitions:
        registry.register(e)
        registry.bind(e.ref(), "residual", compile_residual(e))
        registry.bind(e.ref(), "dimensions", lambda e=e: check_dimensions(e))
    newton, oscillator, fourier, ohm, heat = definitions
    law = registry.register(physical_law("law.newton", "1", equations=[newton]))
    registry.register(physical_model("model.oscillator", "1", entities=[law, oscillator]))
    registry.register(physical_model("model.heat_1d", "1", entities=[fourier, heat]))
    return registry
