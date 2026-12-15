"""Local coupled residuals; derivative values and boundary conditions are external."""
from .dimensional_checks import check_dimensions
from .equation_tools import compile_residual
from .foundation import equation, physical_model


def compile_model(registry, model):
    equations={}
    def visit(e):
        if e.kind=="equation":
            equations[e.ref()]=e
        elif e.kind in ("model","law"):
            for ref in e.dependencies:
                child=registry.load(ref.id,ref.version)
                if child.ref()!=ref:
                    raise ValueError("Dependency mismatch")
                visit(child)
        elif e.kind!="material":
            raise ValueError("Unsupported dependency")
    if model.kind!="model":
        raise TypeError("Expected model")
    visit(model)
    if not equations:
        raise ValueError("No equations")
    if len({e.id for e in equations.values()})!=len(equations):
        raise ValueError("Multiple versions of same equation")
    compiled=[(e.id,compile_residual(e)) for e in equations.values()]
    def residuals(**values):
        return {name:fn(**values) for name,fn in compiled}
    return residuals

def register_coupled(registry):
    groups=[
      ("ns2d","E10","Constant density and viscosity; Cartesian incompressible flow",[
        ("continuity","ux+vy","zero",{"ux":"1/s","vy":"1/s"},{"zero":"1/s"}),
        ("momentum_x","rho*(ut+u*ux+v*uy)","-px+mu*(uxx+uyy)+fx",{"ut":"m/s^2","u":"m/s","v":"m/s","ux":"1/s","uy":"1/s","px":"Pa/m","uxx":"1/(m*s)","uyy":"1/(m*s)","fx":"N/m^3"},{"rho":"kg/m^3","mu":"Pa*s"}),
        ("momentum_y","rho*(vt+u*vx+v*vy)","-py+mu*(vxx+vyy)+fy",{"vt":"m/s^2","u":"m/s","v":"m/s","vx":"1/s","vy":"1/s","py":"Pa/m","vxx":"1/(m*s)","vyy":"1/(m*s)","fy":"N/m^3"},{"rho":"kg/m^3","mu":"Pa*s"})]),
      ("elasticity_plane_strain","E19","Isotropic small strain; plane strain; static equilibrium",[
        ("stress_x","sxx","lam*(exx+eyy)+2*mu*exx",{"sxx":"Pa","exx":"1","eyy":"1"},{"lam":"Pa","mu":"Pa"}),
        ("stress_y","syy","lam*(exx+eyy)+2*mu*eyy",{"syy":"Pa","exx":"1","eyy":"1"},{"lam":"Pa","mu":"Pa"}),
        ("shear","sxy","2*mu*exy",{"sxy":"Pa","exy":"1"},{"mu":"Pa"}),
        ("balance_x","sxx_x+sxy_y+fx","zero",{"sxx_x":"Pa/m","sxy_y":"Pa/m","fx":"N/m^3"},{"zero":"Pa/m"}),
        ("balance_y","sxy_x+syy_y+fy","zero",{"sxy_x":"Pa/m","syy_y":"Pa/m","fy":"N/m^3"},{"zero":"Pa/m"})]),
      ("maxwell_tmz","E69","Cartesian TMz; linear homogeneous isotropic medium",[
        ("faraday_x","mu*Hxt","-Ezy",{"Hxt":"A/(m*s)","Ezy":"V/m^2"},{"mu":"henry/m"}),
        ("faraday_y","mu*Hyt","Ezx",{"Hyt":"A/(m*s)","Ezx":"V/m^2"},{"mu":"henry/m"}),
        ("ampere","eps*Ezt+sigma*Ez+Jz","Hyx-Hxy",{"Ezt":"V/(m*s)","Ez":"V/m","Jz":"A/m^2","Hyx":"A/m^2","Hxy":"A/m^2"},{"eps":"farad/m","sigma":"siemens/m"})])]
    for group,catalog,assumption,specs in groups:
        entities=[]
        for name,lhs,rhs,v,p in specs:
            e=registry.register(equation(group+"."+name,"1",lhs=lhs,rhs=rhs,variables=v,parameters=p,assumptions=[assumption],source=("catalog:"+catalog,)))
            registry.bind(e.ref(),"residual",compile_residual(e))
            registry.bind(e.ref(),"dimensions",lambda e=e:check_dimensions(e))
            entities.append(e)
        m=registry.register(physical_model("model."+group,"1",entities=entities,assumptions=[assumption],source=("catalog:"+catalog,)))
        registry.bind(m.ref(),"residuals",compile_model(registry,m))
    return registry
