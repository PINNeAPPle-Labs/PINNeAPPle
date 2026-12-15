"""Python mode interprets a literal recipe assignment, never executes arbitrary Python."""
import ast
import math


def parse_python(source):
    if len(source)>100000:
        raise ValueError("source too large")
    tree=ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.Assign):
        raise ValueError("expected one recipe assignment")
    node=tree.body[0]
    if len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name) or node.targets[0].id!="recipe":
        raise ValueError("expected recipe assignment")
    return ast.literal_eval(node.value)

def build_step(recipe,path):
    import cadquery as cq
    count=0
    def num(x):
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or abs(x)>1e6:
            raise ValueError("invalid dimension")
        return float(x)
    def build(r,depth=0):
        nonlocal count
        count+=1
        if depth>20 or count>200:
            raise ValueError("recipe too complex")
        op=r["op"]
        if op in ("union","cut","intersect"):
            a,b=build(r["base"],depth+1),build(r["tool"],depth+1)
            s=getattr(a,op)(b)
        else:
            w=cq.Workplane("XY")
            if op=="box":
                s=w.box(*[num(x) for x in r["size"]])
            elif op=="cylinder":
                s=w.circle(num(r["radius"])).extrude(num(r["height"]))
            elif op=="sphere":
                s=w.sphere(num(r["radius"]))
            elif op=="extrude":
                s=w.polyline([tuple(map(num,p)) for p in r["points"]]).close().extrude(num(r["height"]))
            else:
                raise ValueError("unsupported operation")
        if "translate" in r:
            s=s.translate(tuple(map(num,r["translate"])))
        return s
    solid=build(recipe)
    solids=solid.solids().vals()
    if not solids or any(not s.isValid() or not math.isfinite(s.Volume()) or s.Volume()<=0 for s in solids):
        raise ValueError("invalid B-rep")
    volume=sum(s.Volume() for s in solids)
    cq.exporters.export(solid,str(path))
    reread=cq.importers.importStep(str(path)).solids().vals()
    error=abs(sum(s.Volume() for s in reread)-volume)/volume
    if len(reread)!=len(solids) or any(not s.isValid() or s.Volume()<=0 for s in reread) or error>1e-6:
        raise ValueError("STEP roundtrip failed")
    from pinneapple_veriphysics.check_record import CheckReport, CheckResult
    checks=[CheckResult("solid_validity","pass",len(solids),1),
            CheckResult("step_volume_roundtrip","pass",error,1e-6)]
    for name in ("drawing_fidelity","engineering_constraints","meshability"):
        checks.append(CheckResult(name,"not run",message="3D independent validation pending"))
    report=CheckReport.of("STEP evidence",checks,subject=str(path)).to_dict()
    report["decision"]="INCOMPLETE"
    return report
