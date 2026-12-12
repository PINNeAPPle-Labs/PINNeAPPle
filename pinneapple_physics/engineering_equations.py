"""Explicit engineering variants, not replacements for full catalog PDE families."""
from .foundation import equation, physical_model
from .equation_tools import compile_residual
from .dimensional_checks import check_dimensions

def register_engineering(registry):
    specs=[
      ("laplace_2d","E1","uxx+uyy","zero",{"uxx":"K/m^2","uyy":"K/m^2"},{"zero":"K/m^2"},"Scalar harmonic temperature"),
      ("poisson_2d","E2","uxx+uyy","s",{"uxx":"K/m^2","uyy":"K/m^2","s":"K/m^2"},{},"Laplacian equals prescribed source"),
      ("wave_1d","E5","utt","c**2*uxx",{"utt":"m/s^2","uxx":"1/m"},{"c":"m/s"},"Linear homogeneous wave"),
      ("advection_diffusion_1d","E6","ut+v*ux","D*uxx",{"ut":"K/s","ux":"K/m","uxx":"K/m^2"},{"v":"m/s","D":"m^2/s"},"Constant coefficients"),
      ("burgers_1d","E7","ut+u*ux","nu*uxx",{"ut":"m/s^2","u":"m/s","ux":"1/s","uxx":"1/(m*s)"},{"nu":"m^2/s"},"Constant viscosity"),
      ("darcy_1d","E14","u","-K*px/mu",{"u":"m/s","px":"Pa/m"},{"K":"m^2","mu":"Pa*s"},"Single phase; no gravity"),
      ("beam_static","E22","E*I*wxxxx","q",{"wxxxx":"1/m^3","q":"N/m"},{"E":"Pa","I":"m^4"},"Constant EI; small deflection"),
      ("thermal_strain","E24","strain","alpha*dT",{"strain":"1","dT":"K"},{"alpha":"1/K"},"Free thermal expansion"),
      ("pipe_pressure_drop","E48","dp","f*L*rho*u**2/(2*D)",{"dp":"Pa","u":"m/s"},{"f":"1","L":"m","rho":"kg/m^3","D":"m"},"Darcy friction factor; straight constant diameter pipe"),
      ("euler_buckling","E53","P","pi**2*E*I/Le**2",{"P":"N"},{"pi":"1","E":"Pa","I":"m^4","Le":"m"},"Ideal elastic column; effective length"),
      ("exchanger_duty","E57","Q","eff*Cmin*dT",{"Q":"W","dT":"K"},{"eff":"1","Cmin":"W/K"},"Effectiveness supplied independently"),
      ("membrane_flux","E64","J","D*dc/L",{"J":"mol/(m^2*s)","dc":"mol/m^3"},{"D":"m^2/s","L":"m"},"Steady linear concentration profile"),
      ("gauss_electric","E66","divD","rhoq",{"divD":"coulomb/m^3","rhoq":"coulomb/m^3"},{},"Differential electric displacement form"),
    ]
    for name,catalog,lhs,rhs,v,p,assumption in specs:
        e=registry.register(equation("engineering."+name,"1",lhs=lhs,rhs=rhs,variables=v,parameters=p,assumptions=[assumption],source=("catalog:"+catalog,)))
        registry.bind(e.ref(),"residual",compile_residual(e))
        registry.bind(e.ref(),"dimensions",lambda e=e:check_dimensions(e))
    return registry

def catalog_variants(registry,catalog_id):
    return tuple(e for e in registry.search(kind="equation") if "catalog:"+catalog_id in e.source)
