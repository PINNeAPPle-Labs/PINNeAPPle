"""Declarative parametric part generation and bounded repair."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .cad_compare import ENGINES, WORKER, execute, mesh_stats, request_json

CONTRACT = """Return JSON only. Schema: {"parameters":{"r":10},"components":[{"id":"boss",
"body":[0,0,0,8,"r"],"cuts":[[0,0,-1,10,3]]}],"constraints":[]}.
All dimensions mm. A primitive [x,y,z,height,radius] is a Z cylinder with base center x,y,z;
[x,y,z,height,length,width] is a box from minimum corner, length along X, width along Y.
Use numbers or parameter names. No code or expressions. Each cut must remove material.
1..64 components, max 160 cuts total. No volumetric overlaps. Unique ASCII identifiers.
Optional constraints are lists ["stack","base","top"] (bottom of top meets top of base),
["coaxial","a","b"] (same XY center), ["equal","paramA","paramB"].
Constraints are assertions. Return {} if impossible. Respect all user dimensions."""


def resolve(spec):
    if not isinstance(spec, dict) or set(spec) != {"parameters", "components", "constraints"}:
        raise ValueError("Expected parameters, components and constraints")
    params = spec["parameters"]

    def identifier(k):
        return isinstance(k, str) and re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,31}", k)

    def number(v):
        if type(v) not in (int, float) or not -10000 <= v <= 10000:
            raise ValueError("Use finite dimensions within 10000 mm")
        return float(v)

    if not isinstance(params, dict) or len(params) > 128 or not all(map(identifier, params)):
        raise ValueError("Invalid parameter names")
    params = {k: number(v) for k, v in params.items()}

    def scalar(v):
        return number(params.get(v) if isinstance(v, str) else v)

    def vector(v):
        if not isinstance(v, list) or len(v) != 3:
            raise ValueError("Expected XYZ triplet")
        return [scalar(x) for x in v]

    def primitive(a):
        if isinstance(a, dict):
            key = "loft" if "loft" in a else "primitive"
            if set(a) - {key, "rotate", "translate"} or key not in a:
                raise ValueError("Unknown freeform operation")
            obj = {
                "rotate": vector(a.get("rotate", [0, 0, 0])),
                "translate": vector(a.get("translate", [0, 0, 0])),
            }
            if key == "primitive":
                if not isinstance(a[key], list):
                    raise ValueError("Expected primitive array")
                obj[key] = primitive(a[key])
            else:
                sections = a[key]
                if not isinstance(sections, list) or not 2 <= len(sections) <= 12:
                    raise ValueError("Loft needs 2..12 sections")
                obj[key] = []
                for pts in sections:
                    if not isinstance(pts, list) or not 4 <= len(pts) <= 64:
                        raise ValueError("Expected 4..64 spline points")
                    ring = [vector(v) for v in pts]
                    if len(set(map(tuple, ring))) != len(ring):
                        raise ValueError("Repeated spline point")
                    obj[key].append(ring)
            return obj
        if not isinstance(a, list) or len(a) not in (5, 6):
            raise ValueError("Invalid box or cylinder")
        values = [number(params.get(v) if isinstance(v, str) else v) for v in a]
        if min(values[3:]) < 0.05:
            raise ValueError("Minimum primitive dimension 0.05 mm")
        return values

    items = spec["components"]
    if not isinstance(items, list) or not 1 <= len(items) <= 64:
        raise ValueError("Expected 1..64 components")
    parts = []
    bodies = {}
    count = 0
    for obj in items:
        if not isinstance(obj, dict) or set(obj) != {"id", "body", "cuts"}:
            raise ValueError("Use id, body and cuts")
        name = obj["id"]
        if not identifier(name) or name.lower() in bodies or not isinstance(obj["cuts"], list):
            raise ValueError("Invalid or duplicate component")
        count += len(obj["cuts"])
        if count > 160:
            raise ValueError("Too many cuts")
        body = primitive(obj["body"])
        bodies[name.lower()] = body
        parts.append((name, body, [primitive(a) for a in obj["cuts"]]))
    rules = spec["constraints"]
    if not isinstance(rules, list) or len(rules) > 128:
        raise ValueError("Invalid constraints")

    def center(a):
        return a[:2] if len(a) == 5 else [a[0] + a[4] / 2, a[1] + a[5] / 2]

    for rule in rules:
        if not isinstance(rule, list) or len(rule) != 3 or not all(map(identifier, rule)):
            raise ValueError("Malformed constraint")
        op, x, y = rule
        if op == "equal":
            ok = x in params and y in params and params[x] == params[y]
        else:
            a, b = bodies.get(x.lower()), bodies.get(y.lower())
            if isinstance(a, dict) or isinstance(b, dict):
                raise ValueError("Only equal constraints on freeform bodies")
            ok = (
                a
                and b
                and (
                    (op == "stack" and abs(a[2] + a[3] - b[2]) < 1e-7)
                    or (
                        op == "coaxial"
                        and all(
                            abs(u - v) < 1e-7 for u, v in zip(center(a), center(b), strict=True)
                        )
                    )
                )
            )
        if not ok:
            raise ValueError(f"Unsatisfied constraint {rule}")
    return parts


def local(prompt):
    s = prompt.lower().strip().replace(",", ".")
    loft = re.fullmatch(r"loft ([0-9.]+) x ([0-9.]+) x ([0-9.]+) mm(?: @ (-?[0-9.]+))?", s)
    if loft:
        start, end, length, angle = map(float, loft.groups(default="0"))
        if min(start, end, length) <= 0:
            raise ValueError("Positive diameters and length required")
        rings = []
        for fraction, radius, shift in [
            (0, start / 2, 0),
            (0.5, (start + end) / 4, length * 0.15),
            (1, end / 2, 0),
        ]:
            rings.append(
                [
                    [
                        shift + radius * math.cos(i * math.pi / 8),
                        radius * math.sin(i * math.pi / 8),
                        fraction * length,
                    ]
                    for i in range(16)
                ]
            )
        body = dict(loft=rings, rotate=[0, "angle", 0])
        return dict(
            parameters=dict(angle=angle),
            components=[dict(id="transition", body=body, cuts=[])],
            constraints=[],
        )
    m = re.fullmatch(
        r"(?:(?:gere|crie) (?:um |uma )?)?(bloco|placa|tubo|cilindro|box|tube) ([0-9.]+) *(?:x|×) *([0-9.]+)(?: *(?:x|×) *([0-9.]+))? *(?:mm)?",
        s,
    )
    if not m:
        raise ValueError(
            "Try 'tubo 30 x 24 x 100 mm' or 'bloco 80 x 40 x 10 mm', or use a provider"
        )
    kind, x, y, z = m.groups()
    a, b = float(x), float(y)
    cuts = []
    if kind == "cilindro" and not z:
        params = dict(radius=a / 2, height=b)
        body = [0, 0, 0, "height", "radius"]
    elif kind in ("tubo", "tube") and z:
        params = dict(outer=a / 2, inner=b / 2, height=float(z))
        body = [0, 0, 0, "height", "outer"]
        cuts = [[0, 0, 0, "height", "inner"]]
    elif kind in ("bloco", "placa", "box") and z:
        params = dict(length=a, width=b, height=float(z))
        body = [0, 0, 0, "height", "length", "width"]
    else:
        raise ValueError("Incorrect dimension count")
    return dict(parameters=params, components=[dict(id=kind, body=body, cuts=cuts)], constraints=[])


def tetra(d, span):
    import meshio

    command = [
        "gmsh",
        "model.step",
        "-3",
        "-format",
        "msh2",
        "-o",
        "volume.msh",
        "-clmax",
        str(span / 80),
        "-setnumber",
        "Mesh.MinimumCirclePoints",
        "32",
        "-algo",
        "del2d",
    ]
    with (d / "gmsh.log").open("w") as f:
        subprocess.run(command, cwd=d, stdout=f, stderr=f, check=True, timeout=120)
    from contextlib import redirect_stdout

    import numpy as np

    with (d / "gmsh.log").open("a") as log, redirect_stdout(log):
        mesh = meshio.read(d / "volume.msh")
    nodes = mesh.points[mesh.get_cells_type("tetra")]
    det = np.linalg.det(nodes[:, 1:] - nodes[:, :1])
    if not len(det) or not np.all(det > 0):
        raise ValueError("Missing or inverted tetrahedra")
    return {"tetrahedra": len(det), "tetra_mm3": float(det.sum() / 6)}


def generate(
    root, prompt, provider="local", engine="cadquery", spec=None, mesh=False, render=True, retries=2
):
    if engine not in (*ENGINES, "all") or provider not in ("local", "astra", "opus"):
        raise ValueError("Unknown engine or provider")
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2000 or not 0 <= retries <= 3:
        raise ValueError("Invalid prompt or retries")
    if mesh and engine == "openscad":
        raise ValueError("Tetra meshing requires a STEP engine")
    if provider != "local" and spec is not None:
        raise ValueError("Supply a local spec or a remote prompt")
    model = os.getenv(f"PINNEAPPLE_{provider.upper()}_MODEL") if provider != "local" else None
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        path=str(root),
        prompt=prompt,
        provider=provider,
        model=model,
        engine=engine,
        attempts=[],
        ok=False,
    )

    def save():
        (root / "report.json").write_text(json.dumps(report, indent=2))

    task = CONTRACT + "\nTarget: " + engine + "\nUser request: " + prompt
    if engine == "cadquery":
        task += (
            ' CadQuery freeform option for body or cut: {"loft":[ring1,ring2,...],"rotate":[rx,ry,rz],"translate":[x,y,z]}. '
            "Each of 2..12 rings is an ordered list of 4..64 unique XYZ points for a closed periodic spline. "
            'Use planar ends. Instead of loft use "primitive": array for a rotated box or cylinder. '
            "XYZ rotations in degrees about world origin then translation. Use only equal constraints here."
        )
    original = task
    for i in range(1 if provider == "local" else retries + 1):
        d = root / f"revision{i}"
        d.mkdir()
        row = {"revision": i, "results": {}}
        report["attempts"].append(row)
        start = time.monotonic()
        design = None
        try:
            design = (
                (spec if spec is not None else local(prompt))
                if provider == "local"
                else request_json(task, provider, model)
            )
            (d / "design.json").write_text(json.dumps(design, indent=2, allow_nan=False))
            parts = resolve(design)
            if engine != "cadquery" and any(
                isinstance(p, dict) for _, body, cuts in parts for p in [body, *cuts]
            ):
                raise ValueError("Freeform geometry needs --engine cadquery")
            (d / "parts.json").write_text(json.dumps(parts))
            proc = subprocess.run(
                [sys.executable, str(WORKER), "inspect"],
                cwd=d,
                capture_output=True,
                text=True,
                timeout=90,
            )
            if proc.returncode:
                raise ValueError(
                    proc.stderr.strip().splitlines()[-1][:300]
                    if proc.stderr
                    else "Geometry inspection failed"
                )
            volume = json.loads((d / "inspection.json").read_text())["volume"]
            for name in ENGINES if engine == "all" else [engine]:
                target = d / name
                metrics = row["results"][name] = execute(name, parts, d)
                metrics.update(mesh_stats(target / "model.stl"))
                metrics["reference_mm3"] = volume
                if abs(metrics.get("volume_mm3", metrics["mesh_mm3"]) / volume - 1) > (
                    0.02 if name == "openscad" else 1e-5
                ):
                    raise ValueError(f"{name}: volume mismatch")
                if mesh and name != "openscad":
                    metrics.update(tetra(target, max(metrics["size_mm"])))
                    if abs(metrics["tetra_mm3"] / volume - 1) > 0.02:
                        raise ValueError("Tetrahedral volume mismatch")
                if render:
                    with (target / "preview.log").open("w") as log:
                        subprocess.run(
                            [
                                "blender",
                                "-b",
                                "--factory-startup",
                                "--python-exit-code",
                                "1",
                                "-P",
                                str(WORKER.with_name("cad_render.py")),
                                "--",
                                str(target / "model.stl"),
                            ],
                            stdout=log,
                            stderr=log,
                            timeout=180,
                            check=True,
                        )
                    if not (target / "model.png").is_file():
                        raise OSError("No preview")
            report["ok"] = True
        except (ValueError, subprocess.CalledProcessError) as exc:
            row["error"] = str(exc)[:400]
            diagnostic = str(exc)[:300] if isinstance(exc, ValueError) else "CAD command failed"
            task = (
                original
                + "\nRepair: "
                + diagnostic
                + "\nPrevious JSON: "
                + json.dumps(design)[:16000]
            )
        except (KeyError, OSError, subprocess.TimeoutExpired, ImportError) as exc:
            row["error"] = str(exc)[:400]
            break
        finally:
            row["seconds"] = round(time.monotonic() - start, 3)
            save()
        if report["ok"]:
            break
    return report


CHALLENGES = {
    "tube": (
        "One hollow vertical tube, OD 30, ID 24, length 100 mm.",
        math.pi * (15**2 - 12**2) * 100,
        1,
    ),
    "block": ("One 80 x 40 x 10 mm solid rectangular block.", 32000, 1),
    "plate": (
        "One 100 x 60 x 8 mm plate with four diameter 6 through holes, axes 10 mm from adjacent edges.",
        48000 - 4 * math.pi * 9 * 8,
        1,
    ),
    "sleeve": (
        "Two coaxial stacked annuli with ID 20 mm. Lower OD 36 mm and height 10 mm. Upper OD 28 mm and height 15 mm. Separate parts.",
        math.pi * ((324 - 100) * 10 + (196 - 100) * 15),
        2,
    ),
    "stack": (
        "Three separate parallel square 50 x 50 x 4 mm plates along Z with two 6 mm air gaps. Each plate has a centered diameter 10 mm through bore.",
        12 * (2500 - 25 * math.pi),
        3,
    ),
}


def benchmark(root, render=True):
    """Independent single shots. Structural checks do not imply semantic correctness."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, (prompt, volume, count) in CHALLENGES.items():
        for provider, key in (("astra", "OPENAI_API_KEY"), ("opus", "ANTHROPIC_API_KEY")):
            model = os.getenv("PINNEAPPLE_" + provider.upper() + "_MODEL")
            for name in ENGINES:
                row = dict(
                    case=case,
                    engine=name,
                    provider=provider,
                    model=model,
                    status="missing_credentials_or_model",
                    expected_mm3=volume,
                    expected_components=count,
                    prompt=prompt,
                )
                rows.append(row)
                if model and os.getenv(key):
                    directory = root / case / provider / name
                    outcome = generate(directory, prompt, provider, name, render=render, retries=0)
                    row["status"] = "failed"
                    row["seconds"] = outcome["attempts"][0]["seconds"]
                    if outcome["ok"]:
                        result = outcome["attempts"][0]["results"][name]
                        row["volume_error"] = abs(
                            result.get("volume_mm3", result["mesh_mm3"]) / volume - 1
                        )
                        row["components"] = len(
                            json.loads((directory / "revision0/parts.json").read_text())
                        )
                        row["status"] = "review"
                        if (
                            row["volume_error"] < (0.02 if name == "openscad" else 1e-5)
                            and row["components"] == count
                        ):
                            row["status"] = "basic_checks_passed"
                (root / "matrix.json").write_text(json.dumps(rows, indent=2))
    return dict(
        path=str(root),
        planned=len(rows),
        attempted=sum(r["status"] != "missing_credentials_or_model" for r in rows),
        basic_checks_passed=sum(r["status"] == "basic_checks_passed" for r in rows),
    )


def main(argv):
    parser = argparse.ArgumentParser(
        description="Parametric CAD, verification study or two-provider benchmark"
    )
    parser.add_argument("mode", choices=["generate", "channel", "arena", "cht", "step"])
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--provider", choices=["local", "astra", "opus"], default="local")
    parser.add_argument("--engine", choices=[*ENGINES, "all"], default="cadquery")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--out", default="runs")
    parser.add_argument("--axis", choices=["auto", "x", "y", "z"], default="auto")
    parser.add_argument("--cold", type=float, default=300.0)
    parser.add_argument("--hot", type=float, default=350.0)
    parser.add_argument("--conductivity", type=float, default=16.0)
    parser.add_argument("--mesh", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "step" and not args.prompt:
        parser.error("Supply an input STEP path")
    if args.mode != "step" and (args.axis, args.cold, args.hot, args.conductivity) != (
        "auto",
        300.0,
        350.0,
        16.0,
    ):
        parser.error("Thermal terminal options only apply to step")
    if args.mode != "generate" and (
        (args.prompt and args.mode != "step")
        or args.spec
        or args.set
        or args.mesh
        or args.provider != "local"
        or args.engine != "cadquery"
    ):
        parser.error("channel and arena use fixed cases")
    if args.mode == "generate" and not (args.prompt or args.spec):
        parser.error("Provide a prompt or --spec")
    Path(args.out).mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(dir=args.out, prefix="cad-")).resolve() / args.mode
    if args.mode == "step":
        from .cad_step import conduct

        result = conduct(root, args.prompt, args.axis, args.cold, args.hot, args.conductivity)
        ok = result["admitted"]
    elif args.mode == "cht":
        from .cad_thermal import coupled

        result = coupled(root)
        ok = result["admitted"]
    elif args.mode == "arena":
        result = benchmark(root, not args.no_render)
        ok = result["basic_checks_passed"] == result["planned"]
    elif args.mode == "channel":
        from .cad_channel import study

        result = study(root)
        ok = result["admitted"]
    else:
        spec = json.loads(args.spec.read_text()) if args.spec else None
        if args.set and not spec:
            parser.error("--set requires --spec")
        for override in args.set:
            key, _, value = override.partition("=")
            if key not in spec["parameters"]:
                parser.error("Unknown parameter " + key)
            spec["parameters"][key] = float(value)
        result = generate(
            root,
            args.prompt or "Local assembly",
            args.provider,
            args.engine,
            spec,
            args.mesh,
            not args.no_render,
        )
        if args.spec:
            (root / "parent.json").write_bytes(args.spec.read_bytes())
        ok = result["ok"]
    print(json.dumps({"directory": str(root), "result": result}, indent=2))
    return int(not ok)
