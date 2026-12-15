"""Local scalar forms of conservation and constitutive laws in consistent SI units."""
from .dimensional_checks import check_dimensions
from .equation_tools import compile_residual
from .foundation import equation, material, physical_law, physical_model


def register_laws(registry):
    specs = [
        ("mass", "drho_dt+div_mass_flux", "0", {"drho_dt":"kg/(m^3*s)","div_mass_flux":"kg/(m^3*s)"}, {}, ["No mass sources"]),
        ("momentum_1d", "dmomentum_dt+div_momentum_flux", "body_force", {"dmomentum_dt":"N/m^3","div_momentum_flux":"N/m^3","body_force":"N/m^3"}, {}, ["Cartesian momentum component; flux includes stress"]),
        ("energy", "denergy_dt+div_energy_flux", "source", {"denergy_dt":"W/m^3","div_energy_flux":"W/m^3","source":"W/m^3"}, {}, ["Total energy density; flux and sources must be defined consistently"]),
        ("species", "dc_dt+div_species_flux", "source", {"dc_dt":"mol/(m^3*s)","div_species_flux":"mol/(m^3*s)","source":"mol/(m^3*s)"}, {}, ["Molar concentration balance"]),
        ("hooke_1d", "stress", "E*strain", {"stress":"Pa","strain":"1"}, {"E":"Pa"}, ["Uniaxial linear elasticity; small strain"]),
        ("newtonian_shear", "stress", "mu*shear_rate", {"stress":"Pa","shear_rate":"1/s"}, {"mu":"Pa*s"}, ["Newtonian simple shear"]),
        ("fick_1d", "flux", "-D*dc_dx", {"flux":"mol/(m^2*s)","dc_dx":"mol/m^4"}, {"D":"m^2/s"}, ["Scalar diffusivity"]),
        ("ideal_gas", "p", "rho*R*T", {"p":"Pa","rho":"kg/m^3","T":"K"}, {"R":"J/(kg*K)"}, ["Ideal gas; absolute temperature and pressure"]),
    ]
    for name,lhs,rhs,variables,parameters,assumptions in specs:
        # A dimensioned zero is explicit, rather than silently assigning units to a literal.
        if rhs == "0":
            rhs = "zero"
            parameters = {**parameters,"zero":{"unit":next(iter(variables.values())),"value":0}}
        e=registry.register(equation("physics."+name,"1",lhs=lhs,rhs=rhs,variables=variables,parameters=parameters,assumptions=assumptions))
        registry.bind(e.ref(),"residual",compile_residual(e))
        registry.bind(e.ref(),"dimensions",lambda e=e:check_dimensions(e))
        registry.register(physical_law("law."+name,"1",equations=[e],assumptions=assumptions))
    m=registry.register(material("material.ideal_gas_generic","1",properties={"R":{"unit":"J/(kg*K)","value":None}},validity_domain={"assumptions":["Ideal gas approximation"],"numerical_bounds":None}))
    registry.register(physical_model("model.ideal_gas","1",entities=[m,registry.load("law.ideal_gas","1")]))
    return registry
