"""Planar solid-profile checks. Curves are approximated at declared chord tolerance."""
from pathlib import Path
import math

def profile(path, chord=0.01):
    import ezdxf
    from ezdxf.path import make_path
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize_full, unary_union
    lines = []
    for e in ezdxf.readfile(path).modelspace():
        p = make_path(e)
        pts = [(v.x,v.y) for v in p.flattening(chord)]
        if len(pts)<2: raise ValueError("empty path")
        lines.append(LineString(pts))
    simple = all(l.is_simple for l in lines)
    # Node intersections only after checking that intersections are shared endpoints.
    for i,a in enumerate(lines):
        for b in lines[i+1:]:
            if not a.intersects(b): continue
            hit = a.intersection(b)
            if hit.geom_type != "Point" or tuple(hit.coords[0]) not in (a.coords[0],a.coords[-1]) or tuple(hit.coords[0]) not in (b.coords[0],b.coords[-1]):
                simple = False
    polys,cuts,dangles,invalid = polygonize_full(lines)
    closed = bool(len(polys.geoms)) and all(g.is_empty for g in (cuts,dangles,invalid))
    # Polygonize yields faces including holes as separate faces; parity restores holes.
    rings = {}
    for p in polys.geoms:
        for ring in [p.exterior,*p.interiors]:
            poly = Polygon(ring)
            rings[poly.normalize().wkb] = poly
    shape = Polygon()
    for p in rings.values(): shape = shape.symmetric_difference(p)
    return shape,closed,simple

def gates(path, *, reference=None, constraints=None, chord=0.01, tolerance=0.1, mesh_path=None):
    from pinneapple_veriphysics.check_record import CheckResult
    def check(name, value, limit, ok, unit=""):
        return CheckResult(name,"pass" if ok else "fail",float(value),float(limit),unit)
    def missing(name, reason):
        return CheckResult(name,"not run",message=reason)
    names=("closed_contours","self_intersections","drawing_fidelity","engineering_constraints","meshability")
    try:
        shape,closed,simple=profile(path,chord)
    except ImportError:
        return [missing(n,"install shapely>=2") for n in names]
    except Exception:
        return [check(names[0],0,1,False)]+[missing(n,"profile construction failed") for n in names[1:]]
    out=[check(names[0],closed,1,closed),check(names[1],simple,1,simple)]
    if not closed or not simple or not shape.is_valid or shape.area<=0:
        return out+[missing(n,"invalid solid profile") for n in names[2:]]
    if reference:
        ref,rc,rs=profile(reference,chord)
        if not rc or not rs or not ref.is_valid or ref.area<=0:
            out.append(missing(names[2],"invalid independent reference"))
        else:
            err=shape.boundary.hausdorff_distance(ref.boundary)
            out.append(check(names[2],err,tolerance,err<=tolerance,"mm"))
            iou=shape.intersection(ref).area/shape.union(ref).area
            out.append(check("reference_iou",iou,0.99,iou>=0.99))
    else: out.append(missing(names[2],"requires independently digitized, registered reference DXF"))
    metrics={"area":shape.area,"perimeter":shape.length,"width":shape.bounds[2]-shape.bounds[0],
             "height":shape.bounds[3]-shape.bounds[1],"components":len(shape.geoms) if shape.geom_type=="MultiPolygon" else 1}
    metrics["holes"]=sum(len(p.interiors) for p in (shape.geoms if shape.geom_type=="MultiPolygon" else [shape]))
    if constraints:
        for name,(lo,hi) in constraints.items():
            if name not in metrics: out.append(missing("constraint_"+name,"unsupported metric")); continue
            v=metrics[name]
            out.append(check("constraint_"+name,max(lo-v,v-hi,0),0,lo<=v<=hi))
    else: out.append(missing(names[3],"no independent engineering limits"))
    try:
        import shapely
        triangles=shapely.constrained_delaunay_triangles(shape)
        ts=list(triangles.geoms)
        error=abs(sum(t.area for t in ts)-shape.area)/shape.area
        valid=bool(ts) and all(t.area>0 and shape.covers(t) for t in ts) and error<=1e-6
        if valid and mesh_path:
            import json
            Path(mesh_path).write_text(json.dumps([list(t.exterior.coords)[:-1] for t in ts]))
        out.append(check(names[4],error,1e-6,valid))
    except (ImportError,AttributeError):
        out.append(missing(names[4],"requires shapely>=2.1 and GEOS>=3.10"))
    except Exception:
        out.append(check(names[4],1,1e-6,False))
    return out
