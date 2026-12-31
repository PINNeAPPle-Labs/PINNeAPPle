"""Conceptual HX-101 B-rep in mm. Optional CadQuery. No pressure design."""
import math
from pathlib import Path


def layout(count, diameter):
    """Hexagonal bundle, 1.4 OD pitch."""
    n = {7: 1, 19: 2, 37: 3}[count]
    pitch = 1.4 * diameter
    return [(pitch * (i + j / 2), pitch * math.sqrt(3) * j / 2)
            for i in range(-n, n + 1) for j in range(-n, n + 1)
            if abs(i + j) <= n]


def build(study):
    import cadquery as cq

    p = study["inputs"]
    d, length = p["diameter_mm"], p["length_m"] * 1000
    centers = layout(p["tubes"], d)
    radius = max(math.hypot(*pt) for pt in centers) + 1.3 * d
    parts = []

    def tube(x, span, r, bore, y=0, z=0):
        return cq.Workplane("YZ", origin=(x, y, z)).circle(r).circle(bore).extrude(span)

    def add(name, body, color, shift=0, shell=False):
        solid = body.val()
        if not solid.isValid() or solid.Volume() <= 0:
            raise ValueError(name)
        parts.append((name, solid, color, shift, shell))

    blue, steel, brass = (33, 112, 142), (159, 188, 205), (218, 136, 64)
    tube_color = {"inox": steel, "titanio": (119, 137, 153)}.get(p["material"], brass)
    shell = tube(-length / 2, length, radius + 6, radius)
    for i, (y, z) in enumerate(centers):
        add(f"Tube-{i+1:02}", tube(-length/2-18, length+36, d/2, d/2-1.5, y, z), tube_color)
    for side, label in [(-1, "Left"), (1, "Right")]:
        x = side * length / 2
        port_x = x - side * 92
        def port(r, h):
            return cq.Workplane("XY", origin=(port_x, 0, 0)).circle(r).extrude(side*h)
        shell = shell.cut(port(21, radius+12))
        nozzle = port(21, radius+75).cut(port(16, radius+80))
        nozzle = nozzle.cut(cq.Workplane("YZ", origin=(-length/2, 0, 0))
                            .circle(radius+6).extrude(length))
        add("Nozzle-"+label, nozzle, blue)
        add("Collar-"+label, cq.Workplane("XY", origin=(port_x,0,side*(radius+75)))
            .circle(35).circle(16).extrude(side*10), steel)
        sheet = cq.Workplane("YZ", origin=(x,0,0)).circle(radius+15).extrude(side*18)
        holes = cq.Workplane("YZ", origin=(x,0,0)).pushPoints(centers).circle(d/2).extrude(side*18)
        add("Sheet-"+label, sheet.cut(holes), steel, side*.45)
        head = tube(x+side*18, side*95, radius+6, radius)
        head = head.union(tube(x+side*113,side*12,radius+6,24))
        head = head.union(tube(x+side*125,side*64,30,24))
        add("Header-"+label, head, blue, side)
        add("Flange-"+label, tube(x+side*189,side*14,47,24), steel, side*1.15)
    add("Shell", shell, blue, 0, True)
    return parts


def export_step(study, path):
    import cadquery as cq

    assembly = cq.Assembly(name="HX101")
    for name, solid, rgb, _, _ in build(study):
        assembly.add(solid, name=name, color=cq.Color(*(c/255 for c in rgb)))
    assembly.export(str(Path(path)), exportType="STEP")


def mesh(study):
    """Triangulate the same solids used by the STEP exporter."""
    result = []
    for name, solid, rgb, shift, shell in build(study):
        points, triangles = solid.tessellate(.2, .28)
        result.append(dict(name=name, color=rgb, shift=shift, shell=shell,
                           points=[[round(v, 3) for v in point.toTuple()] for point in points],
                           triangles=triangles))
        if name.startswith("Tube-"):
            result[-1]["bore_mm"] = 2 * min(edge.radius() for edge in solid.Edges()
                                             if edge.geomType() == "CIRCLE")
    return result
