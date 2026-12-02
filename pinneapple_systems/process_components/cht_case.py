"""OpenCFD candidate case; solver compatibility requires runtime checks."""

from math import isfinite

from .cht_fields import initial_fields
from .cht_mesh import concentric_block_mesh
from .cht_thermo import thermo_templates

# splitMeshRegions -cellZones names the interfaces it creates after the regions it joins. The
# candidate case writes its fields before the split, so the only names that keep the archived
# case runnable with its own command list are the ones the split will produce.
SPLIT_INTERFACES = {
    "hot_to_wall": "hot_to_wall",
    "wall_to_hot": "wall_to_hot",
    "cold_to_wall": "cold_to_wall",
    "wall_to_cold": "wall_to_cold",
}


def assemble_case(
    plan,
    interfaces=None,
    solid_density=8000,
    solid_cp=500,
    pressure_pa=101325,
    end_time=10.0,
    delta_t=0.01,
    quadrant_cells=8,
    radial_cells=(8, 4, 8),
):
    if (
        not all(isfinite(x) and x > 0 for x in (end_time, delta_t))
        or not 1 <= end_time / delta_t <= 100000
    ):
        raise ValueError("Invalid time budget")
    interfaces = {**SPLIT_INTERFACES, **(interfaces or {})}
    geo = plan["geometry"]
    mesh = concentric_block_mesh(
        geo["radii_m"], geo["length_m"], plan["mesh"]["axial_cells"], quadrant_cells, radial_cells
    )
    if mesh["cell_count"] > 1000000:
        raise ValueError("Mesh budget exceeded")
    files = initial_fields(plan, interfaces, pressure_pa)["files"]
    files.update(thermo_templates(plan, solid_density, solid_cp))
    files["system/blockMeshDict"] = mesh["blockMeshDict"]

    def header(name):
        return f"FoamFile {{ version 2.0; format ascii; class dictionary; object {name}; }}\n"

    files["system/controlDict"] = (
        header("controlDict")
        + f"""application chtMultiRegionFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {end_time};
deltaT {delta_t};
writeControl adjustableRunTime;
writeInterval {end_time / 10};
purgeWrite 2;
writeFormat ascii;
runTimeModifiable false;
adjustTimeStep yes;
maxCo 0.5;
maxDi 0.5;
maxDeltaT {delta_t};
"""
    )
    for region in ("hot", "cold", "wall"):
        prefix = f"system/{region}/"
        files[prefix + "fvSchemes"] = (
            header("fvSchemes")
            + """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss upwind; div(phi,h) Gauss upwind; div(phi,K) Gauss upwind; div(phiv,p) Gauss upwind; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""
        )
        files[prefix + "fvSolution"] = (
            header("fvSolution")
            + """solvers
{
    "(p_rgh|p_rghFinal)" { solver GAMG; tolerance 1e-8; relTol 0; smoother GaussSeidel; }
    "(U|h|e|T|rho|UFinal|hFinal|eFinal|TFinal|rhoFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }
}
PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 1; }
"""
        )
    # splitMeshRegions reads the case-level schemes before it splits, and fails without them.
    files["system/fvSchemes"] = files["system/hot/fvSchemes"]
    files["system/fvSolution"] = files["system/hot/fvSolution"]
    return {
        "files": files,
        "cell_count": mesh["cell_count"],
        "target": "OpenCFD v2312",
        "status": "candidate_case_generated",
        "qualification": "not_qualified",
        "commands": [
            ["blockMesh"],
            ["splitMeshRegions", "-cellZones", "-overwrite"],
            *[["checkMesh", "-region", r] for r in ("hot", "wall", "cold")],
            ["chtMultiRegionFoam"],
        ],
        "blockers": [
            "Region mesh quality has to be read from checkMesh output before the solver",
            "Transient convergence and conservation have to be checked independently",
            "No experimental qualification of the case",
        ],
    }
