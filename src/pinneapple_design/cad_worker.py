"""Isolated CAD kernels. Input is a numeric primitive list, never executable text."""

import json
import sys
from pathlib import Path


def cq_body(p):
    import cadquery as cq

    if isinstance(p, list):
        x, y, z, h, r, *width = p
        base = cq.Vector(x, y, z)
        return (
            cq.Solid.makeBox(r, width[0], h, base) if width else cq.Solid.makeCylinder(r, h, base)
        )
    if "loft" in p:
        wires = []
        for section in p["loft"]:
            edge = cq.Edge.makeSpline([cq.Vector(*pt) for pt in section], periodic=True)
            wires.append(cq.Wire.assembleEdges([edge]))
        shape = cq.Solid.makeLoft(wires, ruled=False)
    else:
        shape = cq_body(p["primitive"])
    for axis, degrees in zip([(1, 0, 0), (0, 1, 0), (0, 0, 1)], p["rotate"], strict=True):
        if degrees:
            shape = shape.rotate((0, 0, 0), axis, degrees)
    return shape.translate(tuple(p["translate"]))


def build(engine, parts):
    if engine == "freecad":
        import FreeCAD as fc
        import Part

        doc = fc.newDocument("Assembly")

        def primitive(x, y, z, h, r, width=0):
            v = fc.Vector(x, y, z)
            return Part.makeBox(r, width, h, v) if width else Part.makeCylinder(r, h, v)
    elif engine == "cadquery":
        import cadquery as cq

        def primitive(x, y, z, h, r, width=0):
            v = cq.Vector(x, y, z)
            return cq.Solid.makeBox(r, width, h, v) if width else cq.Solid.makeCylinder(r, h, v)
    else:
        import build123d as bd

        def primitive(x, y, z, h, r, width=0):
            plane = bd.Plane(origin=(x, y, z))
            return (
                bd.Solid.make_box(r, width, h, plane)
                if width
                else bd.Solid.make_cylinder(r, h, plane)
            )

    solids = []
    for name, body, holes in parts:
        if engine == "cadquery":
            shape = cq_body(body)
            tools = [cq_body(hole) for hole in holes]
        else:
            shape = primitive(*body)
            tools = [primitive(*hole) for hole in holes]
        if tools:
            shape = shape.cut(tuple(tools)) if engine == "freecad" else shape.cut(*tools)
        if engine == "freecad":
            obj = doc.addObject("Part::Feature", name)
            obj.Shape = shape
        solids.append(shape)
    if engine == "freecad":
        doc.recompute()
        doc.saveAs(str(Path("model.FCStd").resolve()))
        Part.export(doc.Objects, "model.step")
    elif engine == "cadquery":
        cq.exporters.export(cq.Compound.makeCompound(solids), "model.step")
    else:
        bd.export_step(bd.Compound(children=solids), "model.step")


def check(count):
    import cadquery as cq

    s = cq.importers.importStep("model.step").val()
    n = len(s.Solids())
    if n != count or not s.isValid():
        raise ValueError(f"STEP failed validity or solid count: {n}/{count}")
    s.exportStl("model.stl", tolerance=0.06, angularTolerance=0.12)
    Path("check.json").write_text(json.dumps({"solids": n, "volume_mm3": s.Volume()}))


def inspect_parts(parts):

    shapes = []
    for name, body, cuts in parts:
        shape = cq_body(body)
        for i, cut in enumerate(cuts):
            updated = shape.cut(cq_body(cut))
            if shape.Volume() - updated.Volume() < 1e-7:
                raise ValueError(f"{name}: cut {i} removes no material")
            shape = updated
        if len(shape.Solids()) != 1 or not shape.isValid() or shape.Volume() < 1e-7:
            raise ValueError(f"{name}: empty, split or invalid solid")
        for prev, other in shapes:
            a, b = shape.BoundingBox(), other.BoundingBox()
            if all(
                min(getattr(a, k + "max"), getattr(b, k + "max"))
                > max(getattr(a, k + "min"), getattr(b, k + "min"))
                for k in "xyz"
            ):
                if shape.intersect(other).Volume() > 1e-6:
                    raise ValueError(f"Interference {prev} / {name}")
        shapes.append((name, shape))
    return sum(shape.Volume() for _, shape in shapes)


if __name__ == "__main__":
    data = json.loads(Path("parts.json").read_text())
    if sys.argv[1] == "inspect":
        Path("inspection.json").write_text(json.dumps({"volume": inspect_parts(data)}))
    elif sys.argv[1] == "check":
        check(len(data))
    else:
        build(sys.argv[1], data)
