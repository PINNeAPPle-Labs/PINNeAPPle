"""Bounded water transfer assemblies. All geometry in mm."""

import math

DEFAULTS = dict(
    span=4000,
    bore=50,
    wall=4,
    flow_l_min=60,
    inlet_c=60,
    ambient_c=20,
    pressure_bar=3,
    clearance=50,
    obstacles=[],
)
LIMITS = dict(
    span=(2000, 20000),
    bore=(15, 200),
    wall=(2, 15),
    flow_l_min=(1, 5000),
    inlet_c=(5, 90),
    ambient_c=(5, 90),
    pressure_bar=(0.1, 20),
    clearance=(0, 300),
)


def validate(values):
    if not isinstance(values, dict) or set(values) - DEFAULTS.keys():
        raise ValueError("Unknown transfer fields")
    p = {**DEFAULTS, **values}

    def within(v, a, b):
        return type(v) in (int, float) and a <= v <= b

    for k, (a, b) in LIMITS.items():
        if not within(p[k], a, b):
            raise ValueError(f"{k} outside [{a},{b}]")
    obstacles = p["obstacles"]
    if not isinstance(obstacles, list) or len(obstacles) > 12:
        raise ValueError("At most twelve obstacles")
    for box in obstacles:
        if (
            not isinstance(box, list)
            or len(box) != 6
            or not all(within(v, -20000, 20000) for v in box)
        ):
            raise ValueError("Expected obstacle bounds in mm")
        if any(box[i] >= box[i + 3] for i in range(3)) or box[2] < 0:
            raise ValueError("Invalid obstacle extent")
    return p


def route(p):
    length = p["span"]
    r = p["bore"] / 2 + p["wall"]
    gap = r + p["clearance"] + 1
    boxes = [[v + (-gap if i < 3 else gap) for i, v in enumerate(b)] for b in p["obstacles"]]

    def free(a, b):
        return not any(
            all(min(a[i], b[i]) <= box[i + 3] and max(a[i], b[i]) >= box[i] for i in range(3))
            for box in boxes
        )

    start, end = (0, 0, 1000), (length, 0, 1000)
    if free(start, end):
        return [start, end]
    choices = []
    for axis, origin in [(1, 0), (2, 1000)]:
        for box in boxes:
            for side in [-1, 1]:
                offset = side * max(
                    2 * r + 10, side * (box[axis if side < 0 else axis + 3] - origin) + 5
                )
                if abs(offset) > 5000 or (axis == 2 and origin + offset < gap):
                    continue
                for lead in [2 * r + 30, length / 4]:
                    a, b = (lead, 0, 1000), (length - lead, 0, 1000)

                    def move(pt, axis=axis, offset=offset):
                        return tuple(v + (offset if i == axis else 0) for i, v in enumerate(pt))

                    pts = [start, a, move(a), move(b), b, end]
                    if all(free(x, y) for x, y in zip(pts, pts[1:], strict=False)):
                        choices.append((abs(offset), pts))
    if not choices:
        raise ValueError("No clear orthogonal route within the search envelope")
    return min(choices)[1]


def physics(p, path):
    """SI steady smooth-pipe estimate. Constant water properties and idealized miter losses."""
    d = p["bore"] * 0.001
    outer = d + 2 * p["wall"] * 0.001
    length = sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False)) * 0.001
    q = p["flow_l_min"] / 60000
    v = 4 * q / (math.pi * d * d)
    re = 1000 * v * d / 0.001
    f = 64 / re if re < 2300 else 0.3164 / re**0.25
    dp = (f * length / d + 1.1 * (len(path) - 2)) * 500 * v * v
    nu = 3.66 if re < 2300 else 0.023 * re**0.8 * 7**0.33
    resistance = (
        1 / (nu * 0.6 * math.pi)
        + math.log(outer / d) / (2 * math.pi * 16)
        + 1 / (10 * math.pi * outer)
    )
    t = p["ambient_c"] + (p["inlet_c"] - p["ambient_c"]) * math.exp(
        -length / (resistance * 1000 * q * 4180)
    )
    return dict(
        length_m=length,
        velocity_m_s=v,
        reynolds=re,
        pressure_loss_pa=dp,
        hydraulic_w=dp * q,
        outlet_c=t,
        heat_loss_w=1000 * q * 4180 * (p["inlet_c"] - t),
        hoop_mpa=0.1 * p["pressure_bar"] * (outer**2 + d**2) / (outer**2 - d**2),
        pipe_mass_kg=math.pi / 4 * (outer**2 - d**2) * length * 8000,
        correlation_warning=not 10000 <= re <= 100000,
    )


def select(p, optimize=False, locked=False):
    candidates = []
    for d in sorted(
        {p["bore"], 25, 32, 40, 50, 65, 80, 100} if optimize and not locked else {p["bore"]}
    ):
        trial = dict(p, bore=d)
        try:
            path = route(trial)
        except ValueError:
            continue
        m = physics(trial, path)
        feasible = m["velocity_m_s"] <= 3 and m["pressure_loss_pa"] < p["pressure_bar"] * 1e5
        score = m["hydraulic_w"] * 8 + m["pipe_mass_kg"]
        candidates.append(dict(bore=d, path=path, metrics=m, feasible=feasible, score=score))
    usable = [c for c in candidates if c["feasible"] or not optimize]
    if not usable:
        raise ValueError("No feasible route or diameter for the requested constraints")
    return min(usable, key=lambda c: c["score"]), candidates


def component(kind, p):
    """Conceptual component catalog at a local origin."""
    import cadquery as cq

    r = p["bore"] / 2
    ro = r + p["wall"]

    def ring(x, width, inner, outer):
        return cq.Workplane("YZ", origin=(x, 0, 1000)).circle(outer).circle(inner).extrude(width)

    if kind == "vessel":
        shell = cq.Workplane("XY", origin=(-500, 0, 0)).circle(500).extrude(2000)
        cavity = cq.Workplane("XY", origin=(-500, 0, 10)).circle(490).extrude(1980)
        return (
            shell.cut(cavity)
            .union(ring(-50, 50, r, ro + 20))
            .cut(cq.Workplane("YZ", origin=(-100, 0, 1000)).circle(r).extrude(110))
            .val()
        )
    if kind == "flange":
        collar = ring(0, 24, ro, ro + 45)
        for a in range(0, 360, 45):
            y = (ro + 25) * math.cos(math.radians(a))
            z = 1000 + (ro + 25) * math.sin(math.radians(a))
            collar = collar.cut(cq.Workplane("YZ", origin=(0, y, z)).circle(6).extrude(24))
        return collar.val()
    if kind == "plate":
        return (
            cq.Workplane("XY", origin=(-500, 0, -20))
            .box(1200, 1200, 40)
            .edges("|Z")
            .fillet(60)
            .val()
        )
    if kind == "reducer":

        def loft(radius):
            return (
                cq.Workplane("YZ").circle(radius).workplane(offset=200).circle(radius * 0.7).loft()
            )

        return loft(ro).cut(loft(r)).val()
    if kind == "gasket":
        return ring(0, 3, r, ro + 10).val()
    if kind == "pipe":
        return ring(0, 1000, r, ro).val()
    raise ValueError("Unsupported component")


def assemble(p, path):
    import cadquery as cq

    parts = {}
    for kind, shift in [("vessel", 1000), ("plate", 1000), ("flange", -24)]:
        part = component(kind, p)
        parts[kind + "A"] = part
        parts[kind + "B"] = (
            part.translate((p["span"] + shift, 0, 0))
            if kind != "vessel"
            else part.mirror("YZ").translate((p["span"], 0, 0))
        )
    wire = cq.Wire.makePolygon([cq.Vector(*pt) for pt in path])
    r = p["bore"] / 2
    parts["line"] = (
        cq.Workplane("YZ", origin=path[0])
        .circle(r + p["wall"])
        .circle(r)
        .sweep(wire, transition="right")
        .val()
    )
    for i, b in enumerate(p["obstacles"]):
        parts[f"obstacle{i}"] = cq.Solid.makeBox(
            *(b[j + 3] - b[j] for j in range(3)), cq.Vector(*b[:3])
        )
    return parts
