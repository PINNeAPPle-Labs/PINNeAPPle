"""Constant-property thermophysical templates for OpenCFD v2312; untested in solver."""
from math import isfinite


def thermo_templates(plan, solid_density, solid_cp):
    if not all(isfinite(v) and v>0 for v in (solid_density,solid_cp)):
        raise ValueError("Positive solid density and heat capacity required")
    files={}
    for r in plan["regions"]:
        name=r["name"]
        header=f'FoamFile {{ version 2.0; format ascii; class dictionary; location "constant/{name}"; object thermophysicalProperties; }}\n'
        if r["kind"]=="fluid":
            p=r["properties"]
            if r["reynolds"]>=2300:
                raise ValueError("Laminar template only")
            pr=p["cp"]*p["viscosity"]/p["thermal_k"]
            body=f"""thermoType
{{
    type heRhoThermo;
    mixture pureMixture;
    transport const;
    thermo hConst;
    equationOfState rhoConst;
    specie specie;
    energy sensibleEnthalpy;
}}
mixture
{{
    specie {{ molWeight 18.01528; }}
    equationOfState {{ rho {p["density"]}; }}
    thermodynamics {{ Cp {p["cp"]}; Hf 0; }}
    transport {{ mu {p["viscosity"]}; Pr {pr}; }}
}}
"""
            files[f"constant/{name}/turbulenceProperties"]='FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\nsimulationType laminar;\n'
        else:
            body=f"""thermoType
{{
    type heSolidThermo;
    mixture pureMixture;
    transport constIso;
    thermo hConst;
    equationOfState rhoConst;
    specie specie;
    energy sensibleEnthalpy;
}}
mixture
{{
    specie {{ molWeight 1; }}
    equationOfState {{ rho {solid_density}; }}
    thermodynamics {{ Cp {solid_cp}; Hf 0; }}
    transport {{ kappa {r["thermal_k"]}; }}
}}
"""
        files[f"constant/{name}/thermophysicalProperties"]=header+body
    files["constant/regionProperties"]="FoamFile { version 2.0; format ascii; class dictionary; object regionProperties; }\nregions (fluid (hot cold) solid (wall));\n"
    files["constant/g"]="FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }\ndimensions [0 1 -2 0 0 0 0];\nvalue (0 0 0);\n"
    return files
