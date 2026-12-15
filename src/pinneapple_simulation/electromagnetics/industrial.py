"""Explicit formulation routing; SI inputs and independent evidence."""
from dataclasses import dataclass
import math
from . import solve_electrostatic, solve_magnetostatic, solve_time_harmonic, statics, waves, MU0


@dataclass(frozen=True)
class EMProblem:
    regime: str
    material_source: str
    frequency: float = 0.
    nonlinear_bh: bool = False
    radiation: bool = False

    def formulation(self):
        if not self.material_source.strip() or not math.isfinite(self.frequency) or self.frequency<0:
            raise ValueError("material source and valid frequency required")
        if self.regime in ("electrostatic","magnetostatic") and (self.frequency or self.radiation):
            raise ValueError("static formulation incompatible with dynamic excitation")
        if self.regime=="electrostatic":
            return "potential","static electric field"
        if self.regime=="magnetostatic":
            return "A","nonlinear B-H" if self.nonlinear_bh else "static magnetic field"
        if self.frequency<=0:
            raise ValueError("dynamic formulation requires positive frequency")
        if self.regime=="eddy" and not self.radiation and not self.nonlinear_bh:
            return "A-phi","time-harmonic conducting medium; quasistatic assumption"
        if self.regime=="full_wave" and not self.nonlinear_bh:
            return "FDTD","wave propagation and radiation"
        raise ValueError("unsupported formulation; explicit model required")


def solve(problem, *, inputs, full_wave_runner=None):
    formulation,reason=problem.formulation()
    kwargs=dict(inputs)
    if formulation=="FDTD":
        if full_wave_runner is None and not kwargs:
            return {"status":"not_run","formulation":formulation,"reason":"FDTD setup required"}
        result=(full_wave_runner or run_fdtd)(**kwargs)
    elif formulation=="potential":
        result=solve_electrostatic(**kwargs)
    elif formulation=="A":
        if problem.nonlinear_bh and not kwargs.get("nonlinear"):
            raise ValueError("nonlinear material law required")
        result=solve_magnetostatic(**kwargs)
    else:
        kwargs["omega"]=2*math.pi*problem.frequency
        result=solve_time_harmonic(**kwargs)
    return {"status":"returned","formulation":formulation,"reason":reason,
            "material_source":problem.material_source,"result":result,"validation":"UNCHECKED"}


def reference(kind, **p):
    if kind=="coax":
        return statics.coax_capacitance(**p)
    if kind=="skin_depth":
        return waves.skin_depth(**p)
    if kind=="dipole":
        return waves.hertzian_dipole_radiation_resistance(**p)
    if kind=="long_solenoid":
        n,area,length,mu_r=(p[k] for k in ("turns","area","length","mu_r"))
        if min(n,area,length,mu_r)<=0:
            raise ValueError("positive solenoid parameters required")
        return MU0*mu_r*n*n*area/length
    raise ValueError("unknown reference")


def compare(measured, expected, *, tolerance=.05):
    if measured is None or expected is None:
        return {"status":"NOT_RUN"}
    if not all(math.isfinite(v) for v in (measured,expected,tolerance)) or expected==0 or tolerance<0:
        raise ValueError("invalid comparison")
    error=abs(measured-expected)/abs(expected)
    return {"status":"PASS" if error<=tolerance else "FAIL","error":error,"reference":expected}


def verify_fields(grid,fields,**kwargs):
    from pinneapple_physics.maxwell_checks import maxwell_checks
    return [c.to_dict() for c in maxwell_checks(grid,fields,**kwargs)]


def postprocess(kind, **kwargs):
    from . import capacitance
    from .postprocess import torque_maxwell_stress, torque_coenergy, flux_linkage
    operations={"capacitance":capacitance,"torque":torque_maxwell_stress,
                "coenergy_torque":torque_coenergy,"flux_linkage":flux_linkage,
                "dipole_pattern":waves.dipole_pattern}
    if kind not in operations:
        raise ValueError("unsupported postprocessing operation")
    return operations[kind](**kwargs)


def mesh_convergence(sizes, evaluate, *, tolerance=.02):
    sizes=list(sizes)
    if len(sizes)<3 or any(not math.isfinite(h) or h<=0 for h in sizes) or any(a<=b for a,b in zip(sizes,sizes[1:])):
        raise ValueError("three decreasing positive mesh sizes required")
    values=[float(evaluate(h)) for h in sizes]
    result=compare(values[-2],values[-1],tolerance=tolerance) if values[-1] else {"status":"INCONCLUSIVE"}
    return {**result,"sizes":sizes,"values":values}


def verify_design(candidate, *, independent_solver, reference_value, tolerance=.05):
    """Candidate may originate from a surrogate; verification must use an independent solver."""
    measured=independent_solver(candidate)
    return {"candidate":candidate,"measured":measured,
            "verification":compare(measured,reference_value,tolerance=tolerance)}


def run_fdtd(*, grid, steps, materials, sources, boundaries, npml=10, monitors=()):
    from .fdtd import FDTD
    if type(steps)!=int or steps<=0 or type(npml)!=int or npml<=0:
        raise ValueError("positive step and PML counts required")
    sim=FDTD(grid,boundaries=boundaries,npml=npml)
    for mask,medium in materials:
        sim.set_material(mask,medium)
    for source in sources:
        sim.add_source(**source)
    for monitor in monitors:
        sim.add_dft(**monitor)
    sim.run(steps)
    return sim


def scattering_parameters(incident, outgoing):
    """Complex power-normalized port amplitudes, columns are independent excitations."""
    import numpy as np
    a,b=np.asarray(incident,complex),np.asarray(outgoing,complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or b.shape!=a.shape:
        raise ValueError("square port excitation and response matrices required")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.linalg.cond(a)>1e10:
        raise ValueError("invalid or ill-conditioned port excitation")
    return np.linalg.solve(a.T,b.T).T


def energy_coenergy_check(energy, coenergy, *, linear_material, tolerance=.05):
    if not linear_material:
        return {"status":"NOT_RUN","reason":"nonlinear energy and coenergy need not be equal"}
    return compare(energy,coenergy,tolerance=tolerance)


def grade_em(checks, *, required, policy="pinneapple-default"):
    from dataclasses import replace
    from pinneapple_veriphysics.policy import load_policy, decide
    if not required:
        raise ValueError("required checks must be declared")
    p=load_policy(policy)
    required=set(required)|set(p.required)
    p=replace(p,required=tuple(sorted(required)),critical=tuple(sorted(set(p.critical)|required)))
    statuses={"PASS":"pass","FAIL":"fail","NOT_RUN":"inconclusive","INCONCLUSIVE":"inconclusive"}
    rows=[{"code":k,"status":statuses[checks.get(k,"NOT_RUN")]} for k in sorted(required|set(checks))]
    decision,reasons=decide(rows,p)
    return {"decision":decision,"reasons":reasons,"checks":rows}


def magnetic_inductance(flux_linkage, current):
    if not math.isfinite(current) or current==0 or not math.isfinite(flux_linkage):
        raise ValueError("finite nonzero current and finite linkage required")
    return flux_linkage/current


def maxwell_force(B, normals, areas, *, permeability=MU0):
    """Integrate magnetostatic stress on a closed surface in a homogeneous medium."""
    import numpy as np
    B,n,A=map(lambda x:np.asarray(x,float),(B,normals,areas))
    if B.ndim!=2 or B.shape[1]!=3 or n.shape!=B.shape or A.shape!=(len(B),):
        raise ValueError("expected surface vectors and quadrature areas")
    if not all(np.isfinite(x).all() for x in (B,n,A)) or np.any(A<=0) or not np.allclose(np.linalg.norm(n,axis=1),1) or not math.isfinite(permeability) or permeability<=0:
        raise ValueError("invalid surface quadrature")
    return np.sum(A[:,None]*(B*np.sum(B*n,axis=1)[:,None]-.5*np.sum(B*B,axis=1)[:,None]*n),axis=0)/permeability


def run_and_verify(problem, *, inputs, measurements, references, required, policy="pinneapple-default"):
    """Measurements are trusted local extractors; references are independently supplied."""
    result=solve(problem,inputs=inputs)
    checks={}
    metrics={}
    if result["status"]=="returned":
        for name,extract in measurements.items():
            value=extract(result["result"])
            metrics[name]=value
            checks[name]=compare(value,references.get(name))["status"]
    result.update(metrics=metrics,grade=grade_em(checks,required=required,policy=policy))
    result["validation"]=result["grade"]["decision"]
    return result
