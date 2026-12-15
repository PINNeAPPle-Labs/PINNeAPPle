"""Initial field templates targeting OpenFOAM OpenCFD v2312 chtMultiRegionFoam.

Interface patch names must be confirmed after splitMeshRegions.
Thermophysical dictionaries and solver controls are separate.
"""

import re
from math import isfinite


def initial_fields(plan, interface_names, pressure_pa=101325.0):
    if not isfinite(pressure_pa) or pressure_pa <= 0:
        raise ValueError("Positive absolute reference pressure required")
    required = {"hot_to_wall", "wall_to_hot", "cold_to_wall", "wall_to_cold"}
    if set(interface_names) != required or any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", v) for v in interface_names.values()
    ):
        raise ValueError("Explicit safe interface patch names required")
    if len(set(interface_names.values())) != 4 or set(interface_names.values()) & {
        "hotInlet",
        "hotOutlet",
        "coldInlet",
        "coldOutlet",
        "solidEnds",
        "outerWall",
    }:
        raise ValueError("Interface names must be distinct from external patches")
    regions = {r["name"]: r for r in plan["regions"]}
    files = {}

    def field(region, name, cls, dimensions, internal, patches):
        body = "\n".join(f"    {p} {{ {bc} }}" for p, bc in patches.items())
        files[f"0/{region}/{name}"] = (
            f'FoamFile {{ version 2.0; format ascii; class {cls}; location "0/{region}"; object {name}; }}\n'
            f"dimensions {dimensions};\ninternalField uniform {internal};\nboundaryField {{\n{body}\n}}\n"
        )

    def coupled(method, t):
        return f"type compressible::turbulentTemperatureCoupledBaffleMixed; Tnbr T; kappaMethod {method}; value uniform {t};"

    temps = []
    for name in ("hot", "cold"):
        region = regions[name]
        if region["reynolds"] >= 2300:
            raise ValueError("Initial laminar template requires Reynolds below 2300")
        t = region["properties"]["temperature_k"]
        temps.append(t)
        v = "(" + " ".join(str(float(x)) for x in region["velocity_vector"]) + ")"
        inlet = name + "Inlet"
        outlet = name + "Outlet"
        interface = interface_names[name + "_to_wall"]
        walls = [interface] + (["outerWall"] if name == "cold" else [])
        field(
            name,
            "U",
            "volVectorField",
            "[0 1 -1 0 0 0 0]",
            v,
            {
                inlet: f"type fixedValue; value uniform {v};",
                outlet: "type zeroGradient;",
                **{p: "type noSlip;" for p in walls},
            },
        )
        field(
            name,
            "T",
            "volScalarField",
            "[0 0 0 1 0 0 0]",
            t,
            {
                inlet: f"type fixedValue; value uniform {t};",
                outlet: "type zeroGradient;",
                interface: coupled("fluidThermo", t),
                **({"outerWall": "type zeroGradient;"} if name == "cold" else {}),
            },
        )
        field(
            name,
            "p_rgh",
            "volScalarField",
            "[1 -1 -2 0 0 0 0]",
            pressure_pa,
            {
                inlet: "type fixedFluxPressure; value uniform " + str(pressure_pa) + ";",
                outlet: f"type fixedValue; value uniform {pressure_pa};",
                **{p: f"type fixedFluxPressure; value uniform {pressure_pa};" for p in walls},
            },
        )
        field(
            name,
            "p",
            "volScalarField",
            "[1 -1 -2 0 0 0 0]",
            pressure_pa,
            {p: f"type calculated; value uniform {pressure_pa};" for p in [inlet, outlet, *walls]},
        )
    t = sum(temps) / 2
    solid_patches = ["solidEnds", interface_names["wall_to_hot"], interface_names["wall_to_cold"]]
    field(
        "wall",
        "T",
        "volScalarField",
        "[0 0 0 1 0 0 0]",
        t,
        {
            "solidEnds": "type zeroGradient;",
            interface_names["wall_to_hot"]: coupled("solidThermo", t),
            interface_names["wall_to_cold"]: coupled("solidThermo", t),
        },
    )
    # The solid thermo carries an equation of state (rhoConst), so the solver reads p and p_rgh in the solid region
    # too and stops at "cannot find file 0/wall/p" without them. They are computed there, never solved.
    for name in ("p", "p_rgh"):
        field(
            "wall",
            name,
            "volScalarField",
            "[1 -1 -2 0 0 0 0]",
            pressure_pa,
            {p: f"type calculated; value uniform {pressure_pa};" for p in solid_patches},
        )
    return {
        "files": files,
        "target": "OpenCFD v2312",
        "status": "initial_field_templates",
        "qualification": "not_qualified",
        "blockers": [
            "Confirm mapped interface patches",
            "Generate thermophysical and turbulence dictionaries",
            "Set gravity and solver controls",
            "Execute mesh and solver checks",
        ],
    }
