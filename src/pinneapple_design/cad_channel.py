"""Verification problems for an ideal parallel-plate passage. SI except CAD input."""

import json
import re
import subprocess
from pathlib import Path

import numpy as np


def command(d, *args):
    with (d / (args[0] + ".log")).open("w") as log:
        subprocess.run(args, cwd=d, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)


def plates(length, gap, width, thickness):
    return [
        ("lower", [0, -thickness, 0, width, length, thickness], []),
        ("upper", [0, gap, 0, width, length, thickness], []),
    ]


def flow(d, length, gap, width, n, peak=0.01):
    """Fully developed channel, kinematic pressure gradient in m/s²."""
    d.mkdir()

    def write(path, body, kind="dictionary"):
        p = d / path
        p.parent.mkdir(exist_ok=True)
        p.write_text(
            f"FoamFile\n{{version 2.0; format ascii; class {kind}; object {p.name};}}\n"
            + body
            + "\n"
        )

    nu = 1e-4
    grad = 8 * nu * peak / gap**2
    pts = [(0, 0), (length, 0), (length, gap), (0, gap)]
    vertices = " ".join(f"({x} {y} {z})" for z in (0, width) for x, y in pts)
    nx = 24
    write(
        "system/blockMeshDict",
        f"""scale 1;
vertices ({vertices});
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {n} 1) simpleGrading (1 1 1));
edges ();
boundary (
inlet {{type patch; faces ((0 4 7 3));}}
outlet {{type patch; faces ((1 2 6 5));}}
walls {{type wall; faces ((0 1 5 4) (3 7 6 2));}}
frontBack {{type empty; faces ((0 3 2 1) (4 5 6 7));}}
);
mergePatchPairs ();""",
    )
    stop = gap**2 / nu
    steps = max(200, n * n)
    write(
        "system/controlDict",
        f"""application icoFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime {stop};
deltaT {stop / steps}; writeControl timeStep; writeInterval {steps};
writeFormat ascii; writePrecision 12; runTimeModifiable false;""",
    )
    write(
        "system/fvSchemes",
        """ddtSchemes {default Euler;}
gradSchemes {default Gauss linear;}
divSchemes {default none; div(phi,U) Gauss linear;}
laplacianSchemes {default Gauss linear corrected;}
interpolationSchemes {default linear;}
snGradSchemes {default corrected;}
fluxRequired {default no; p;}""",
    )
    write(
        "system/fvSolution",
        """solvers {
p { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }
pFinal { $p; relTol 0; }
U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-11; relTol 0; }
}
PISO {nCorrectors 2; nNonOrthogonalCorrectors 0;}""",
    )
    write("constant/transportProperties", f"nu [0 2 -1 0 0 0 0] {nu};")
    write(
        "0/U",
        """dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {
inlet {type zeroGradient;} outlet {type zeroGradient;}
walls {type fixedValue; value uniform (0 0 0);}
frontBack {type empty;}}""",
        "volVectorField",
    )
    write(
        "0/p",
        f"""dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {{
inlet {{type fixedValue; value uniform {grad * length};}}
outlet {{type fixedValue; value uniform 0;}}
walls {{type zeroGradient;}} frontBack {{type empty;}}}}""",
        "volScalarField",
    )
    command(d, "blockMesh")
    command(d, "checkMesh")
    if "Mesh OK" not in (d / "checkMesh.log").read_text():
        raise ValueError("checkMesh failed")
    command(d, "icoFoam")
    ufile = max(
        (p for p in d.glob("*/U") if p.parent.name != "0"), key=lambda p: float(p.parent.name)
    )
    if not np.isclose(float(ufile.parent.name), stop, rtol=1e-5):
        raise ValueError("Incomplete flow solution")
    data = ufile.read_text().split("internalField")[1].split(";")[0]
    velocity = np.array(
        [list(map(float, s.split())) for s in re.findall(r"\(([^()]+)\)", data)]
    ).reshape(n, nx, 3)
    u = velocity[:, :, 0]
    y = (np.arange(n) + 0.5) / n
    exact = 4 * peak * y * (1 - y)
    np.savetxt(
        d / "profile.csv",
        np.c_[y, u[:, nx // 2], exact],
        delimiter=",",
        header="y_over_gap,u_m_s,reference_m_s",
    )
    return dict(
        cells=n * nx,
        relative_l2=float(np.linalg.norm(u[:, nx // 2] - exact) / np.linalg.norm(exact)),
        section_imbalance=float(abs(u[:, 0].mean() - u[:, -1].mean()) / peak),
        cross_velocity_ratio=float(np.max(abs(velocity[:, :, 1:])) / peak),
        mean_m_s=float(u.mean()),
        gradient_m_s2=grad,
    )


def thermal(d, length, width, thickness, n):
    """DC3D8 conduction with fixed face temperatures and insulated edges."""
    d.mkdir()
    lines = ["*HEADING", "Plate conduction SI", "*NODE"]
    for i in range(n + 1):
        for j, (x, z) in enumerate([(0, 0), (length, 0), (length, width), (0, width)]):
            lines.append(f"{4 * i + j + 1},{x},{z},{thickness * i / n}")
    lines.append("*ELEMENT,TYPE=DC3D8,ELSET=PLATE")
    for i in range(n):
        lines.append(f"{i + 1}," + ",".join(str(4 * i + j + 1) for j in range(8)))
    lines += [
        "*NSET,NSET=ALLN,GENERATE",
        f"1,{4 * n + 4},1",
        "*SOLID SECTION,ELSET=PLATE,MATERIAL=STEEL",
        "*MATERIAL,NAME=STEEL",
        "*CONDUCTIVITY",
        "16.",
        "*STEP",
        "*HEAT TRANSFER,STEADY STATE",
        "1.,1.",
        "*BOUNDARY",
    ]
    for i in range(1, 5):
        lines += [f"{i},11,11,300.", f"{i + 4 * n},11,11,350."]
    lines += ["*NODE PRINT,NSET=ALLN", "NT", "*EL PRINT,ELSET=PLATE", "HFL", "*END STEP"]
    (d / "plate.inp").write_text("\n".join(lines) + "\n")
    command(d, "ccx", "plate")
    text = (d / "plate.dat").read_text()
    values = [
        line.split() for line in text.splitlines() if line.strip() and line.split()[0].isdigit()
    ]
    temps = {int(a[0]): float(a[1]) for a in values if len(a) == 2}
    flux = np.array([float(a[4]) for a in values if len(a) >= 5])
    if len(temps) != 4 * (n + 1) or len(flux) != 8 * n:
        raise ValueError("Incomplete CalculiX output")
    ref = -16 * 50 / thickness
    return dict(
        elements=n,
        max_temperature_error_K=max(
            abs(t - 300 - 50 * ((k - 1) // 4) / n) for k, t in temps.items()
        ),
        flux_W_m2=float(flux.mean()),
        relative_flux_error=float(max(abs(flux / ref - 1))),
    )


def pinn(d):
    """Fit a tanh PINN by nonlinear least squares on -u''=1, u(0)=u(1)=0."""
    from scipy.optimize import least_squares

    def evaluate(theta, grid):
        w, b, c = np.split(theta, 3)
        x = grid[:, None]
        a = np.tanh(x * w + b)
        da = w * (1 - a * a)
        return (x * (1 - x) * a) @ c, (
            2 * a - 2 * (1 - 2 * x) * da + 2 * x * (1 - x) * w * a * da
        ) @ c

    train = np.linspace(0, 1, 40)
    initial = np.random.default_rng(27).normal(size=24)
    fit = least_squares(lambda t: evaluate(t, train)[1] - 1, initial, max_nfev=300)
    grid = np.linspace(0, 1, 501)
    u, r = evaluate(fit.x, grid)
    np.savez(d / "pinn.npz", theta=fit.x)
    return (
        float(np.mean((u[:-1] + u[1:]) / 2)),
        float(np.max(abs(r - 1))),
        float(np.max(abs(u - grid * (1 - grid) / 2))),
    )


def optimize(d, length, width):
    """Physics-informed random-feature DeepONet for -u'' = f with hard no-slip.
    Trunk is tanh, linear sensor branch learned via least squares on PDE residuals.
    """
    rng = np.random.default_rng(42)
    w = rng.uniform(-3, 3, 48)
    b = rng.uniform(-2, 2, 48)

    def trunk(x):
        x = np.asarray(x)[:, None]
        t = np.tanh(w * x + b)
        dt = w * (1 - t * t)
        return x * (1 - x) * t, 2 * t - 2 * (1 - 2 * x) * dt + 2 * x * (1 - x) * w * t * dt

    def forcing(y):
        return np.column_stack([np.ones_like(y), np.sin(np.pi * y), np.sin(2 * np.pi * y)])

    sensors = np.linspace(0, 1, 9)
    train = rng.normal(size=(40, 3))
    x = np.linspace(0, 1, 125)
    branch = np.linalg.pinv(train @ forcing(sensors).T) @ train
    weights = branch @ forcing(x).T @ np.linalg.pinv(trunk(x)[1].T, rcond=1e-10)
    np.savez(d / "operator.npz", weights=weights, w=w, b=b, sensors=sensors)
    y = np.linspace(0, 1, 501)
    v, res = trunk(y)
    test = rng.normal(size=(12, 3))
    pred = test @ forcing(sensors).T @ weights
    ref = test @ np.array(
        [y * (1 - y) / 2, np.sin(np.pi * y) / np.pi**2, np.sin(2 * np.pi * y) / (2 * np.pi) ** 2]
    )
    error = np.linalg.norm(pred @ v.T - ref) / np.linalg.norm(ref)
    pde = np.max(abs(pred @ res.T - test @ forcing(y).T))
    shape = np.ones(9) @ weights @ v.T
    factor = float(np.mean((shape[1:] + shape[:-1]) / 2))
    # Fixed volumetric flow. Trade pumping power against a declared linear gap penalty.
    q = 1.0e-6
    nu = 1.0e-4
    gaps = np.linspace(0.006, 0.012, 121)
    pinn_factor, pinn_residual, pinn_error = pinn(d)
    # Conservative choice of the two predicted conductances.
    gradients = q * nu / (width * gaps**3 * min(factor, pinn_factor))
    power = 1000 * length * q * gradients
    cost = power + 0.003 * gaps
    k = int(np.argmin(cost))
    analytic = 1000 * length * q * q * nu * 12 / (width * gaps**3) + 0.003 * gaps
    np.savetxt(
        d / "candidates.csv",
        np.c_[gaps, gradients, power, cost, analytic],
        delimiter=",",
        header="gap_m,gradient_m_s2,pump_W,objective_W,reference_W",
    )
    return dict(
        pinn_residual=pinn_residual,
        pinn_max_error=pinn_error,
        heldout_relative_l2=float(error),
        max_pde_residual=float(pde),
        no_slip=float(np.max(abs((pred @ v.T)[:, [0, -1]]))),
        gap_m=float(gaps[k]),
        reference_gap_m=float(gaps[analytic.argmin()]),
        pump_W=float(power[k]),
        target_m3_s=q,
        peak=float(gradients[k] * gaps[k] ** 2 / (8 * nu)),
    )


def study(root):
    from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_file, sha256_json

    from .cad_compare import execute

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    length, width, thickness = 0.1, 0.02, 0.002
    spec = dict(
        length_m=length,
        width_m=width,
        thickness_m=thickness,
        nu=1e-4,
        rho=1000,
        k=16,
        wall_K=[300, 350],
        code=sha256_file(__file__),
    )
    digest = sha256_json(spec)
    ledger = EvidenceLedger()
    required = ["operator", "flow", "conduction", "cad"]
    report = {
        "scope": "Ideal planar passage and independent steady wall conduction only",
        "inputs": spec,
    }
    try:
        with ledger.run("operator", inputs_sha256=digest, tool="physics-informed DeepONet") as e:
            opt = optimize(root, length, width)
            gap = opt["gap_m"]
            e.outputs = report["operator"] = opt
            e.passed = (
                opt["pinn_residual"] < 1e-4
                and opt["pinn_max_error"] < 1e-5
                and opt["heldout_relative_l2"] < 1e-4
                and opt["max_pde_residual"] < 1e-3
                and opt["no_slip"] < 1e-9
                and abs(gap - opt["reference_gap_m"]) < 0.000051
            )
        with ledger.run("flow", inputs_sha256=digest, tool="icoFoam") as e:
            levels = [
                flow(root / f"flow{n}", length, gap, width, n, opt["peak"]) for n in (8, 16, 32)
            ]
            qerr = abs(levels[-1]["mean_m_s"] * width * gap / opt["target_m3_s"] - 1)
            e.outputs = report["flow"] = dict(levels=levels, relative_flow_error=qerr)
            e.passed = (
                levels[0]["relative_l2"] > levels[1]["relative_l2"] > levels[2]["relative_l2"]
                and levels[-1]["relative_l2"] < 0.005
                and qerr < 0.005
                and max(max(z["section_imbalance"], z["cross_velocity_ratio"]) for z in levels)
                < 1e-5
            )
        with ledger.run("conduction", inputs_sha256=digest, tool="CalculiX") as e:
            heat = thermal(root / "wall", length, width, thickness, 8)
            e.outputs = report["conduction"] = heat
            e.passed = heat["max_temperature_error_K"] < 0.01 and heat["relative_flux_error"] < 1e-4
        with ledger.run("cad", inputs_sha256=digest, tool="CadQuery") as e:
            parts = plates(*(1000 * p for p in (length, gap, width, thickness)))
            cad = execute("cadquery", parts, root)
            e.outputs = report["cad"] = cad
            e.passed = abs(cad["volume_mm3"] / (2 * length * width * thickness * 1e9) - 1) < 1e-6
    finally:
        report["admitted"] = ledger.admits(required, inputs_sha256=digest)
        (root / "ledger.json").write_text(json.dumps(ledger.to_dict(), indent=2))
        (root / "report.json").write_text(json.dumps(report, indent=2))
    return report
