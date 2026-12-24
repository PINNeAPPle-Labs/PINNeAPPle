"""Isolated CAD kernels. Input is a numeric primitive list, never executable text."""

import json
import sys
from pathlib import Path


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


if __name__ == "__main__":
    data = json.loads(Path("parts.json").read_text())
    if sys.argv[1] == "check":
        check(len(data))
    else:
        build(sys.argv[1], data)
