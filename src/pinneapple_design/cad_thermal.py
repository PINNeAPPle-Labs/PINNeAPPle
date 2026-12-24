"""Partitioned steady heat transfer for a symmetric parallel-plate passage."""

import json
import shutil
from pathlib import Path

import numpy as np

from .cad_channel import command, flow

NX = 24
LENGTH = 0.1
WIDTH = 0.02
WALL = 0.002
GAP = 0.01
KF = 0.6
KS = 16.0
CAP = 4.18e6


def fluid(d, base, wall, ny):
    d.mkdir()
    shutil.copytree(base / "constant", d / "constant")
    shutil.copytree(base / "system", d / "system")
    (d / "0").mkdir()
    shutil.copy(next(p for p in base.glob("*/U") if p.parent.name != "0"), d / "0/U")

    def write(filename, body, kind="dictionary"):
        p = d / filename
        p.write_text(
            f"FoamFile\n{{version 2.0; format ascii; class {kind}; object {p.name};}}\n"
            + body
            + "\n"
        )

    write("constant/transportProperties", f"DT [0 2 -1 0 0 0 0] {KF / CAP};")
    write(
        "system/controlDict",
        """application scalarTransportFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime 1;
deltaT 1; writeControl timeStep; writeInterval 1;
writeFormat ascii; writePrecision 13; runTimeModifiable false;""",
    )
    write(
        "system/fvSchemes",
        """ddtSchemes {default steadyState;}
gradSchemes {default Gauss linear;}
divSchemes {default none; div(phi,T) Gauss upwind;}
laplacianSchemes {default Gauss linear corrected;}
interpolationSchemes {default linear;}
snGradSchemes {default corrected;}""",
    )
    write(
        "system/fvSolution",
        """solvers {
T { solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 0; }
}
SIMPLE { nNonOrthogonalCorrectors 0; }""",
    )
    values = " ".join(map(str, np.tile(wall, 2).tolist()))
    write(
        "0/T",
        f"""dimensions [0 0 0 1 0 0 0];
internalField uniform 300;
boundaryField {{
inlet {{type fixedValue; value uniform 300;}} outlet {{type zeroGradient;}}
walls {{type fixedValue; value nonuniform List<scalar> {NX * 2} ({values});}}
frontBack {{type empty;}}}}""",
        "volScalarField",
    )
    command(d, "scalarTransportFoam")
    data = (d / "1/T").read_text().split("internalField")[1].split(";")[0]
    temp = np.fromstring(data.split("(")[1].split(")")[0], sep=" ").reshape(ny, NX)
    if not np.isfinite(temp).all() or not np.allclose(temp, temp[::-1], rtol=0, atol=1e-5):
        raise ValueError("Nonfinite or asymmetric temperature")
    flux = KF * (wall - temp[0]) * 2 * ny / GAP
    u = np.loadtxt(base / "profile.csv", delimiter=",")[:, 1]
    gain = (
        WIDTH
        * GAP
        * np.mean(CAP * u * (temp[:, -1] - 300) + KF * (temp[:, 0] - 300) * 2 * NX / LENGTH)
    )
    return flux, float(gain), float(np.average(temp[:, -1], weights=u))


def solid(d, flux):
    d.mkdir()
    nz = 4

    def node(i, j, k):
        return 1 + i + (NX + 1) * (j + 2 * k)

    lines = ["*HEADING", "Wall SI", "*NODE"]
    for k in range(nz + 1):
        for j in range(2):
            for i in range(NX + 1):
                lines.append(f"{node(i, j, k)},{LENGTH * i / NX},{WIDTH * j},{WALL * k / nz}")
    lines.append("*ELEMENT,TYPE=DC3D8,ELSET=WALL")
    for k in range(nz):
        for i in range(NX):
            ids = [
                node(i + a, b, k + c) for c in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))
            ]
            lines.append(f"{1 + i + NX * k}," + ",".join(map(str, ids)))
    lines.extend(
        [
            "*NSET,NSET=ALLN,GENERATE",
            f"1,{node(NX, 1, nz)},1",
            "*SOLID SECTION,ELSET=WALL,MATERIAL=STEEL",
            "*MATERIAL,NAME=STEEL",
            "*CONDUCTIVITY",
            str(KS),
            "*STEP",
            "*HEAT TRANSFER,STEADY STATE",
            "1.,1.",
            "*BOUNDARY",
        ]
    )
    lines.extend(f"{node(i, j, nz)},11,11,350." for i in range(NX + 1) for j in range(2))
    lines.append("*DFLUX")
    lines.extend(f"{i + 1},S1,{-q:.10g}" for i, q in enumerate(flux))
    lines.extend(["*NODE PRINT,NSET=ALLN", "NT", "*END STEP"])
    (d / "wall.inp").write_text("\n".join(lines) + "\n")
    command(d, "ccx", "wall")
    rows = [line.split() for line in (d / "wall.dat").read_text().splitlines()]
    t = {int(r[0]): float(r[1]) for r in rows if len(r) == 2 and r[0].isdigit()}

    def face(k):
        return np.array(
            [np.mean([t[node(i + a, j, k)] for j in range(2) for a in range(2)]) for i in range(NX)]
        )

    return face(0), float(KS * LENGTH * WIDTH * (350 - face(0).mean()) / WALL)


def coupled(root, ny=32):
    from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_file, sha256_json

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    ledger = EvidenceLedger()
    settings = dict(
        ny=ny,
        nx=NX,
        gap_m=GAP,
        wall_m=WALL,
        width_m=WIDTH,
        length_m=LENGTH,
        inlet_K=300,
        external_K=350,
        fluid_k=KF,
        wall_k=KS,
        capacity=CAP,
        code=sha256_file(__file__),
    )
    digest = sha256_json(settings)
    history = []
    result = dict(inputs=settings, history=history)
    try:
        with ledger.run(
            "cht", inputs_sha256=digest, tool="icoFoam + scalarTransportFoam + ccx"
        ) as e:
            base = root / "flow"
            hyd = flow(base, LENGTH, GAP, WIDTH, ny)
            result["hydraulics"] = hyd
            wall = np.full(NX, 350.0)
            for i in range(20):
                flux, gain, outlet = fluid(root / f"fluid{i}", base, wall, ny)
                updated, power = solid(root / f"wall{i}", flux)
                heat = float(flux.mean() * LENGTH * WIDTH * 2)
                residual = float(np.max(abs(updated - wall)))
                balance = max(abs(2 * power - heat), abs(gain - heat)) / max(abs(heat), 1e-12)
                history.append(
                    dict(
                        iteration=i + 1,
                        temperature_residual_K=residual,
                        heat_W=heat,
                        fluid_W=gain,
                        solid_W=2 * power,
                        energy_error=balance,
                        outlet_K=outlet,
                    )
                )
                if residual < 0.001 and balance < 0.001:
                    break
                if i < 19:
                    wall = updated
            np.savetxt(
                root / "interface.csv",
                np.c_[(np.arange(NX) + 0.5) * LENGTH / NX, wall, updated, flux],
                delimiter=",",
                header="x_m,T_fluid_face_K,T_solid_face_K,q_W_m2",
            )
            e.outputs = {"last": history[-1], "flow": hyd}
            e.passed = (
                residual < 0.001
                and balance < 0.001
                and 300 < outlet < 350
                and heat > 0
                and hyd["relative_l2"] < 0.005
                and hyd["section_imbalance"] < 1e-5
            )
    finally:
        result["admitted"] = ledger.admits(["cht"], inputs_sha256=digest)
        (root / "ledger.json").write_text(json.dumps(ledger.to_dict(), indent=2))
        (root / "report.json").write_text(json.dumps(result, indent=2))
    return result
