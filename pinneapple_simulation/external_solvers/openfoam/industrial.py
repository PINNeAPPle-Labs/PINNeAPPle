"""Run prepared OpenFOAM cases without substituting geometry or solver results."""
from pathlib import Path
import math
import shutil
import subprocess
import zipfile
from dataclasses import dataclass

SOLVERS = {
    ("incompressible", "steady"): "simpleFoam",
    ("incompressible", "transient"): "pimpleFoam",
    ("compressible", "steady"): "rhoSimpleFoam",
    ("compressible", "transient"): "rhoPimpleFoam",
}

@dataclass(frozen=True)
class CFDConfig:
    fluid: str = "incompressible"
    time: str = "steady"
    turbulence: str = "laminar"
    snappy: bool = False
    timeout: int = 3600

    def solver(self):
        if self.turbulence not in ("laminar","SST","DES","DDES","LES"):
            raise ValueError("unsupported turbulence regime")
        if self.time == "steady" and self.turbulence in ("DES","DDES","LES"):
            raise ValueError("scale resolving models require transient execution")
        return SOLVERS[(self.fluid,self.time)]


def run_case(case, config=CFDConfig()):
    case = Path(case).resolve()
    solver = config.solver()
    required = ["system/controlDict","system/fvSchemes","system/fvSolution","system/blockMeshDict"]
    if config.snappy:
        required.append("system/snappyHexMeshDict")
    for name in required:
        if not (case/name).is_file():
            raise ValueError("missing case file: "+name)
    commands = [["blockMesh"]]
    if config.snappy:
        commands.append(["snappyHexMesh","-overwrite"])
    commands += [["checkMesh"],[solver]]
    missing = [c[0] for c in commands if not shutil.which(c[0])]
    if missing:
        return {"status":"not_run","missing":missing,"validation":"UNCHECKED"}
    for cmd in commands:
        with (case/("log."+cmd[0])).open("w") as log:
            try:
                result = subprocess.run(cmd,cwd=case,stdout=log,stderr=subprocess.STDOUT,timeout=config.timeout)
            except subprocess.TimeoutExpired:
                return {"status":"failed","stage":cmd[0],"reason":"timeout","validation":"UNCHECKED"}
        if result.returncode:
            return {"status":"failed","stage":cmd[0],"validation":"UNCHECKED"}
    return {"status":"completed","validation":"UNCHECKED"}


def evidence(*, residual=None, mass_imbalance=None, cd=None, cd_reference=None,
             residual_limit=1e-5, mass_limit=1e-3, cd_rtol=.05):
    def check(value,limit):
        return "NOT_RUN" if value is None else ("PASS" if math.isfinite(value) and 0<=value<=limit else "FAIL")
    return {"residual":check(residual,residual_limit),
            "mass":check(mass_imbalance,mass_limit),
            "drag":check(None if cd is None or cd_reference is None else abs(cd-cd_reference)/abs(cd_reference),cd_rtol)}


def gci_three(values, sizes):
    """Fine-to-coarse, constant refinement ratio, monotone convergence only."""
    f1,f2,f3=values
    h1,h2,h3=sizes
    if not 0<h1<h2<h3 or not math.isclose(h2/h1,h3/h2,rel_tol=.01):
        raise ValueError("three uniformly refined meshes required")
    if (f3-f2)*(f2-f1)<=0 or f1==0:
        raise ValueError("nonmonotone or degenerate convergence")
    r=h2/h1
    p=math.log(abs((f3-f2)/(f2-f1)))/math.log(r)
    if p<=0:
        raise ValueError("nonconvergent sequence")
    return {"order":p,"gci":1.25*abs((f2-f1)/f1)/(r**p-1)}


def export_case(case, target):
    case,target=Path(case).resolve(),Path(target).resolve()
    if case in target.parents:
        raise ValueError("archive must be outside case")
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(case.rglob("*")):
            if p.is_symlink():
                raise ValueError("symlinks not supported")
            if p.is_file():
                z.write(p,p.relative_to(case))
    return target


def prepare_surface(source, case, *, length_scale):
    """Convert STEP or STL to a checked triangulated surface in SI units."""
    import trimesh
    source=Path(source).resolve(strict=True)
    if not math.isfinite(length_scale) or length_scale<=0:
        raise ValueError("positive length scale required")
    if source.suffix.lower() in (".step",".stp"):
        import gmsh
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"surface.stl"
            gmsh.initialize()
            try:
                gmsh.model.occ.importShapes(str(source))
                gmsh.model.occ.synchronize()
                gmsh.model.mesh.generate(2)
                gmsh.write(str(out))
                mesh=trimesh.load_mesh(out)
            finally:
                gmsh.finalize()
    elif source.suffix.lower()==".stl":
        mesh=trimesh.load_mesh(source)
    else:
        raise ValueError("STEP or STL required")
    mesh.apply_scale(length_scale)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:
        raise ValueError("closed consistently oriented positive-volume surface required")
    target=Path(case)/"constant"/"triSurface"/"body.stl"
    target.parent.mkdir(parents=True,exist_ok=True)
    mesh.export(target)
    return target


def parse_solver_log(path):
    import re
    residuals={}
    continuity=[]
    for line in Path(path).read_text(errors="replace").splitlines():
        m=re.search(r"Solving for (\w+), Initial residual = ([^,]+), Final residual = ([^,]+)",line)
        if m:
            residuals[m[1]]=float(m[2])
        m=re.search(r"continuity errors.*?global = ([^,]+)",line)
        if m:
            continuity.append(float(m[1]))
    return {"initial_residuals":residuals,"continuity_global":continuity[-1] if continuity else None}


def cylinder_reference_check(cd, *, reference, relative_tolerance=.05):
    """Reference must be supplied for the matching Re=40 domain and blockage."""
    if not math.isfinite(reference) or reference<=0:
        raise ValueError("positive documented drag reference required")
    return evidence(cd=cd,cd_reference=reference,cd_rtol=relative_tolerance)["drag"]


def write_turbulence(case, config):
    """OpenFOAM classic turbulenceProperties syntax; fields remain case-specific."""
    config.solver()
    models={"SST":("RAS","kOmegaSST"),"DES":("LES","kOmegaSSTDES"),
            "DDES":("LES","kOmegaSSTDDES"),"LES":("LES","WALE")}
    if config.turbulence=="laminar":
        body="simulationType laminar;\n"
    else:
        family,model=models[config.turbulence]
        body=f"simulationType {family};\n{family}\n{{\n {family}Model {model};\n turbulence on;\n printCoeffs on;\n"
        if family=="LES":
            body+=" delta cubeRootVol;\n"
        body+="}\n"
    path=Path(case)/"constant"/"turbulenceProperties"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\n"+body)
    return path


def read_postprocessing_table(path):
    """Read scalar/vector OpenFOAM function-object rows without assuming column order."""
    import re
    rows=[]
    for line in Path(path).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"):
            continue
        values=[float(x) for x in re.sub(r"[()]"," ",line).split()]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite postprocessing value")
        rows.append(values)
    if not rows or len({len(row) for row in rows})!=1:
        raise ValueError("missing or inconsistent postprocessing rows")
    return rows


def check_records(checks, *, evidence_path):
    from pinneapple_data.contracts.models import CheckRecord
    if not Path(evidence_path).is_file():
        raise ValueError("evidence file required")
    return [CheckRecord(name=name,status=status,evidence=str(evidence_path))
            for name,status in checks.items()]


def postprocessing_metric(path, column):
    rows=read_postprocessing_table(path)
    if not isinstance(column,int) or not 0<=column<len(rows[-1]):
        raise ValueError("explicit valid column index required")
    return rows[-1][column]


def cylinder_benchmark(case, *, diameter, velocity, viscosity, reference_cd,
                       drag_table, drag_column, timeout=3600):
    """Execute a prepared Re=40 case; never fabricate missing drag output."""
    if not all(math.isfinite(v) and v>0 for v in (diameter,velocity,viscosity,reference_cd)):
        raise ValueError("positive physical inputs required")
    reynolds=velocity*diameter/viscosity
    if not math.isclose(reynolds,40,rel_tol=1e-6):
        raise ValueError("benchmark requires Re=40")
    result=run_case(case,CFDConfig(snappy=True,timeout=timeout))
    result["reynolds"]=reynolds
    if result["status"]!="completed":
        return result
    table=Path(case)/drag_table
    if not table.is_file():
        result["drag_check"]="NOT_RUN"
        return result
    result["cd"]=postprocessing_metric(table,drag_column)
    result["drag_check"]=cylinder_reference_check(result["cd"],reference=reference_cd)
    return result


def grade_evidence(checks, *, policy=None):
    from pinneapple_veriphysics.policy import load_policy, decide
    from dataclasses import replace
    required=["residual","mass","drag"]
    policy=load_policy(policy)
    policy=replace(policy,required=tuple(sorted(set(policy.required)|set(required))),
                   critical=tuple(sorted(set(policy.critical)|set(required))))
    statuses={"PASS":"pass","FAIL":"fail","NOT_RUN":"inconclusive","INCONCLUSIVE":"inconclusive"}
    records=[{"code":name,"status":statuses[checks.get(name,"NOT_RUN")]}
             for name in sorted(set(policy.required)|set(checks))]
    decision,reasons=decide(records,policy)
    return {"decision":decision,"reasons":reasons,"checks":records,"policy":policy.to_dict()}


def build_laminar_case(case, source, *, bounds, cells, location, velocity, viscosity,
                       length_scale, area, diameter, density=1., end_time=1000):
    """Classic simpleFoam external flow around a closed STL/STEP body."""
    case=Path(case)
    if case.exists() and any(case.iterdir()):
        raise ValueError("fresh case directory required")
    if not all(math.isfinite(v) and v>0 for v in (velocity,viscosity,area,diameter,density,end_time)):
        raise ValueError("positive physical parameters required")
    (x,y,z),(X,Y,Z)=bounds
    if not all(math.isfinite(a) and math.isfinite(b) and a<b for a,b in zip(bounds[0],bounds[1])):
        raise ValueError("invalid domain")
    if len(cells)!=3 or any(type(n)!=int or n<1 for n in cells):
        raise ValueError("positive integer mesh counts required")
    if len(location)!=3 or not all(a<v<b for a,v,b in zip(bounds[0],location,bounds[1])):
        raise ValueError("locationInMesh must be inside domain")
    def put(name,body,cls="dictionary"):
        p=case/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(f"FoamFile {{ version 2.0; format ascii; class {cls}; object {p.name}; }}\n"+body)
    def vec(v):
        return "("+" ".join(str(n) for n in v)+")"
    prepare_surface(source,case,length_scale=length_scale)
    vertices=[(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
    put("system/blockMeshDict","convertToMeters 1;\nvertices ("+" ".join(map(vec,vertices))+");\nblocks (hex (0 1 2 3 4 5 6 7) "+vec(cells)+" simpleGrading (1 1 1));\nedges ();\nboundary (inlet {type patch; faces ((0 4 7 3));} outlet {type patch; faces ((1 2 6 5));} farfield {type patch; faces ((0 1 5 4)(3 7 6 2)(0 3 2 1)(4 5 6 7));});\nmergePatchPairs ();")
    put("system/snappyHexMeshDict","""castellatedMesh true; snap true; addLayers false;
geometry { body.stl { type triSurfaceMesh; name body; } }
castellatedMeshControls { maxLocalCells 1000000; maxGlobalCells 2000000; minRefinementCells 0; nCellsBetweenLevels 3; features (); refinementSurfaces { body { level (2 3); patchInfo { type wall; } } } resolveFeatureAngle 30; refinementRegions {} locationInMesh """+vec(location)+"""; allowFreeStandingZoneFaces true; }
snapControls { nSmoothPatch 3; tolerance 2; nSolveIter 30; nRelaxIter 5; }
addLayersControls {}
meshQualityControls { maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.02; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; }
mergeTolerance 1e-6;""")
    put("0/U",f"dimensions [0 1 -1 0 0 0 0]; internalField uniform ({velocity} 0 0); boundaryField {{ inlet {{type fixedValue; value uniform ({velocity} 0 0);}} outlet {{type zeroGradient;}} farfield {{type slip;}} body {{type noSlip;}} }}","volVectorField")
    put("0/p","dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField { inlet {type zeroGradient;} outlet {type fixedValue; value uniform 0;} farfield {type zeroGradient;} body {type zeroGradient;} }","volScalarField")
    put("constant/transportProperties",f"transportModel Newtonian; nu [0 2 -1 0 0 0 0] {viscosity};")
    write_turbulence(case,CFDConfig())
    put("system/fvSchemes","ddtSchemes {default steadyState;} gradSchemes {default Gauss linear;} divSchemes {default none; div(phi,U) Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear;} laplacianSchemes {default Gauss linear corrected;} interpolationSchemes {default linear;} snGradSchemes {default corrected;}")
    put("system/fvSolution","solvers {p {solver GAMG; tolerance 1e-8; relTol 0.01; smoother GaussSeidel;} U {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1;}} SIMPLE {nNonOrthogonalCorrectors 1; residualControl {p 1e-6; U 1e-6;}} relaxationFactors {fields {p 0.3;} equations {U 0.7;}}")
    put("system/controlDict",f"""application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {end_time}; deltaT 1; writeControl timeStep; writeInterval 100; runTimeModifiable true;
functions {{
drag {{type forceCoeffs; libs ("libforces.so"); patches (body); rho rhoInf; rhoInf {density}; CofR (0 0 0); liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); magUInf {velocity}; lRef {diameter}; Aref {area}; writeControl timeStep; writeInterval 1;}}
wallYPlus {{type yPlus; libs ("libfieldFunctionObjects.so"); writeControl writeTime;}}
inletFlux {{type surfaceFieldValue; libs ("libfieldFunctionObjects.so"); regionType patch; name inlet; operation sum; fields (phi); writeControl timeStep; writeInterval 1;}}
outletFlux {{type surfaceFieldValue; libs ("libfieldFunctionObjects.so"); regionType patch; name outlet; operation sum; fields (phi); writeControl timeStep; writeInterval 1;}}
}}""")
    return case


def configure_incompressible(case, config, *, velocity, intensity=.05, mixing_length=.01, dt=.001):
    """Extend the generated external-flow case using classic OpenFOAM syntax."""
    case=Path(case)
    if config.fluid!="incompressible":
        raise ValueError("compressible cases require a thermophysical template")
    if not all(math.isfinite(v) and v>0 for v in (velocity,intensity,mixing_length,dt)):
        raise ValueError("positive flow parameters required")
    solver=config.solver()
    write_turbulence(case,config)
    def edit(name,old,new):
        p=case/name
        content=p.read_text()
        if old not in content:
            raise ValueError("expected generated template: "+name)
        p.write_text(content.replace(old,new))
    if config.time=="transient":
        edit("system/controlDict","application simpleFoam;",f"application {solver};")
        edit("system/controlDict","deltaT 1;",f"deltaT {dt};")
        edit("system/fvSchemes","default steadyState;","default Euler;")
        edit("system/fvSolution","SIMPLE {","PIMPLE { nOuterCorrectors 2; nCorrectors 2;")
    if config.turbulence=="laminar":
        return case
    k=1.5*(velocity*intensity)**2
    omega=math.sqrt(k)/(.09**.25*mixing_length)
    def field(name,dimensions,value,wall):
        (case/"0"/name).write_text(f"""FoamFile {{version 2.0; format ascii; class volScalarField; object {name};}}
dimensions {dimensions}; internalField uniform {value};
boundaryField {{inlet {{type fixedValue; value uniform {value};}} outlet {{type zeroGradient;}} farfield {{type zeroGradient;}} body {{type {wall}; value uniform {value};}}}}""")
    field("nut","[0 2 -1 0 0 0 0]",0,"nutkWallFunction" if config.turbulence!="LES" else "nutUSpaldingWallFunction")
    if config.turbulence!="LES":
        field("k","[0 2 -2 0 0 0 0]",k,"kqRWallFunction")
        field("omega","[0 0 -1 0 0 0 0]",omega,"omegaWallFunction")
        edit("system/fvSchemes","div(phi,U) Gauss upwind;","div(phi,U) Gauss upwind; div(phi,k) Gauss upwind; div(phi,omega) Gauss upwind;")
        edit("system/fvSolution","solvers {","solvers { \"(k|omega)\" {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1;}")
    return case


def collect_metrics(case, *, solver, drag_table, drag_column, inlet_table, outlet_table, flux_column, yplus_table=None, yplus_column=None):
    """Collect explicit columns from the actual function-object outputs."""
    case=Path(case)
    def metric(table,column):
        return postprocessing_metric(case/table,column) if table and (case/table).is_file() else None
    log=case/("log."+solver)
    residuals=parse_solver_log(log)["initial_residuals"] if log.is_file() else {}
    inlet,outlet=metric(inlet_table,flux_column),metric(outlet_table,flux_column)
    imbalance=None if inlet is None or outlet is None or abs(inlet)==0 else abs(inlet+outlet)/abs(inlet)
    return {"residual":max(residuals.values()) if residuals else None,
            "mass_imbalance":imbalance,"cd":metric(drag_table,drag_column),
            "yplus":metric(yplus_table,yplus_column)}


def stage_compressible_case(template, case, source, *, config, length_scale):
    """Stage a user-supplied thermophysical case without guessing gas properties."""
    if config.fluid!="compressible":
        raise ValueError("compressible configuration required")
    solver=config.solver()
    template,case=Path(template).resolve(),Path(case).resolve()
    if case.exists() or template in case.parents:
        raise ValueError("fresh case outside template required")
    required=("0/U","0/p","0/T","constant/thermophysicalProperties",
              "system/controlDict","system/fvSchemes","system/fvSolution","system/blockMeshDict")
    if config.snappy:
        required+=("system/snappyHexMeshDict",)
    for name in required:
        if not (template/name).is_file():
            raise ValueError("missing thermophysical case file: "+name)
    import re
    if not re.search(r"\bapplication\s+"+re.escape(solver)+r"\s*;",(template/"system/controlDict").read_text()):
        raise ValueError("template solver does not match requested regime")
    if any(p.is_symlink() for p in template.rglob("*")):
        raise ValueError("symlinks not supported")
    shutil.copytree(template,case)
    prepare_surface(source,case,length_scale=length_scale)
    return case


def run_and_grade(case, config, *, metric_paths, cd_reference=None, policy=None):
    """Run and grade; missing execution or evidence never earns approval."""
    result=run_case(case,config)
    if result["status"]!="completed":
        result["grade"]=grade_evidence({},policy=policy)
        return result
    metrics=collect_metrics(case,solver=config.solver(),**metric_paths)
    checks=evidence(residual=metrics["residual"],mass_imbalance=metrics["mass_imbalance"],
                    cd=metrics["cd"],cd_reference=cd_reference)
    result.update(metrics=metrics,grade=grade_evidence(checks,policy=policy))
    return result
