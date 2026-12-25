"""Portable industrial CAD fixtures. Dimensions in millimetres."""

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

ENGINES = ("freecad", "cadquery", "build123d", "openscad", "solidcraft")
CASES = ("bundle", "radiator", "plates", "flange", "sink")
WORKER = Path(__file__).with_name("cad_worker.py").resolve()


def geometry(case, scale=1.0):
    if case not in CASES or type(scale) not in (float, int) or not 0.5 <= scale <= 2:
        raise ValueError("Invalid case or scale")
    parts = []

    def add(label, body, cuts=()):
        parts.append((label + str(len(parts)), body, list(cuts)))

    def circle(n, radius):
        return [
            (
                round(radius * math.cos(i * math.tau / n), 6),
                round(radius * math.sin(i * math.tau / n), 6),
            )
            for i in range(n)
        ]

    if case == "bundle":
        pts = [
            (22 * i + 11 * j, 11 * math.sqrt(3) * j)
            for i in range(-2, 3)
            for j in range(-2, 3)
            if abs(i + j) <= 2
        ]
        for x, y in pts:
            add("Tube", [x, y, 0, 320, 8], [[x, y, -1, 322, 6.5]])
        for z in (0, 76, 156, 236, 308):
            end = z in (0, 308)
            h = 12 if end else 8
            cuts = [[x, y, z - 1, h + 2, 8 if end else 8.4] for x, y in pts]
            if end:
                cuts.extend([x, y, z - 1, h + 2, 3.5] for x, y in circle(12, 63))
            else:
                cuts.append([-65, 26 if z != 156 else -96, z - 1, h + 2, 130, 70])
            add("Sheet" if end else "Baffle", [0, 0, z, h, 70 if end else 57], cuts)
    elif case == "radiator":
        for x in (-43, 0, 43):
            add("Pipe", [x, 0, 0, 230, 13], [[x, 0, -1, 232, 11]])
        for z in range(18, 215, 12):
            add(
                "Fin",
                [-70, -30, z, 2, 140, 60],
                [[x, 0, z - 1, 4, 13] for x in (-43, 0, 43)],
            )
    elif case == "plates":
        ports = [(x, y) for x in (-38, 38) for y in (-68, 68)]
        for z in [0, *range(16, 112, 8), 114]:
            h = 10 if z in (0, 114) else 3
            add(
                "Plate",
                [-56, -86, z, h, 112, 172],
                [[x, y, z - 1, h + 2, 10] for x, y in ports],
            )
        for x, y in ports:
            add("Port", [x, y, 0, 146, 10], [[x, y, -1, 148, 8]])
            add("Collar", [x, y, 138, 8, 15], [[x, y, 137, 10, 10]])
    elif case == "flange":
        add(
            "Flange",
            [0, 0, 0, 18, 90],
            [[0, 0, -1, 20, 38]] + [[x, y, -1, 20, 7] for x, y in circle(12, 73)],
        )
        for z, h, r in [(18, 9, 56), (27, 42, 44), (69, 4, 46)]:
            add("Neck", [0, 0, z, h, r], [[0, 0, z - 1, h + 2, 38]])
    else:
        add(
            "Base",
            [-80, -55, 0, 9, 160, 110],
            [[x, y, -1, 11, 4] for x in (-72, 72) for y in (-47, 47)],
        )
        for i in range(15):
            for y in (-51, 3):
                add("Fin", [-64 + 9 * i, y, 9, 44, 2, 48])
    return [
        (name, [v * scale for v in body], [[v * scale for v in cut] for cut in holes])
        for name, body, holes in parts
    ]


def scripts(parts):
    lines = ["$fn=64;"]
    commands = []
    for name, body, holes in parts:
        lines.append("difference(){")
        for i, (x, y, z, h, r, *width) in enumerate([body, *holes]):
            label = name if not i else f"{name}cut{i}"
            p = {"body_name": label, "height": h}
            if width:
                op = "solid.box"
                p.update(corner=[x, y, z], length=r, width=width[0])
                code = f"cube([{r},{width[0]},{h}]);"
            else:
                op = "solid.cylinder"
                p.update(base=[x, y, z], radius=r)
                code = f"cylinder(h={h},r={r});"
            lines.append(f"translate([{x},{y},{z}]) {code}")
            commands.append({"command": op, "params": p})
            if i:
                commands.append(
                    {
                        "command": "solid.combine",
                        "params": {
                            "target": name,
                            "tools": [label],
                            "operation": "cut",
                        },
                    }
                )
        lines.append("}")
    return "\n".join(lines), {"commands": commands}


def execute(engine, parts, root):
    if engine not in ENGINES:
        raise ValueError(engine)
    d = root / engine
    d.mkdir()
    (d / "parts.json").write_text(json.dumps(parts))
    if engine in ("openscad", "solidcraft"):
        scad, solid = scripts(parts)
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        env.pop(key, None)

    def call(argv, environ=env):
        with (d / "build.log").open("ab") as log:
            subprocess.run(
                argv,
                cwd=d,
                env=environ,
                stdout=log,
                stderr=log,
                check=True,
                timeout=240,
            )

    if engine == "openscad":
        (d / "model.scad").write_text(scad)
        call(["openscad", "-o", "model.stl", "model.scad"])
    elif engine == "solidcraft":
        (d / "model.json").write_text(json.dumps(solid, indent=2))
        call(["solidcraft-cli", "run", "model.json", "--out", "model.step"])
    elif engine == "freecad":
        call(
            [env.get("FREECAD_PYTHON", "/usr/bin/python3"), str(WORKER), engine],
            dict(env, PYTHONPATH=env.get("FREECAD_LIB", "/usr/lib/freecad/lib")),
        )
    else:
        call([sys.executable, str(WORKER), engine])
    if engine != "openscad":
        call([sys.executable, str(WORKER), "check"])
    if not (d / "model.stl").stat().st_size:
        raise ValueError("Empty mesh")
    return json.loads((d / "check.json").read_text()) if engine != "openscad" else {}


def plan(prompt, provider="local", model=None):
    """Resolve one bounded fixture or a full sweep. No generated code or paths."""

    if not prompt.strip() or len(prompt) > 2000:
        raise ValueError("Supply 1 to 2000 characters")
    if provider == "local":
        aliases = (
            "feixe|casco|bundle",
            "radiador|radiator",
            "placas|plates",
            "flange",
            "dissipador|sink",
            "todos|all|cinco|five",
        )
        matches = [
            name
            for name, pattern in zip((*CASES, "all"), aliases, strict=True)
            if re.search(r"\b(" + pattern + r")\b", prompt.lower())
        ]
        if len(matches) != 1 or re.search(r"\d", prompt):
            raise ValueError("Use one preset without dimensions or 'todos'")
        return {"case": matches[0], "scale": 1}
    if provider not in ("astra", "opus"):
        raise ValueError("Expected local, astra or opus")
    model = model or os.environ.get("PINNEAPPLE_" + provider.upper() + "_MODEL")
    if not model:
        raise ValueError("Set PINNEAPPLE_" + provider.upper() + "_MODEL to your API model ID")
    task = (
        "Return JSON only with exactly case and scale. Allowed cases: bundle (19 tube core), "
        "radiator (3 pipes), plates (plate stack), flange (12 holes), sink (split heat sink), "
        "all (sweep). Only uniform numeric scale 0.5..2, default 1. Reject unsupported dimensions "
        "or requests by returning {}. User request: " + prompt
    )
    spec = request_json(task, provider, model)
    if (
        not isinstance(spec, dict)
        or set(spec) != {"case", "scale"}
        or spec["case"] not in (*CASES, "all")
        or type(spec["scale"]) not in (int, float)
        or not 0.5 <= spec["scale"] <= 2
    ):
        raise ValueError("Unsupported request or invalid response")
    return spec


def compare(prompt, provider="local", engine="all", out="runs", model=None, render=True):
    if engine not in (*ENGINES, "all"):
        raise ValueError(engine)
    spec = plan(prompt, provider, model)
    Path(out).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="cad-", dir=out)).resolve()
    report = {
        "path": str(root),
        "spec": spec,
        "provider": provider,
        "model": (model or os.getenv(f"PINNEAPPLE_{provider.upper()}_MODEL"))
        if provider != "local"
        else None,
        "results": {},
    }
    for case in CASES if spec["case"] == "all" else [spec["case"]]:
        d = root / case
        d.mkdir()
        parts = geometry(case, spec["scale"])
        for e in ENGINES if engine == "all" else [engine]:
            start = time.monotonic()
            row = report["results"][case + "/" + e] = {}
            try:
                row.update(execute(e, parts, d))
                row.update(mesh_stats(d / e / "model.stl"))
                row["status"] = "mesh_only" if e == "openscad" else "step_checked"
                if render:
                    row["preview"] = False
                    with (d / e / "build.log").open("ab") as log:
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
                                str(d / e / "model.stl"),
                            ],
                            check=True,
                            stdout=log,
                            stderr=log,
                            timeout=180,
                        )
                    row["preview"] = (d / e / "model.png").is_file()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                row.setdefault("status", "failed")
                row["error"] = str(exc)
            row["seconds"] = round(time.monotonic() - start, 3)
            (root / "report.json").write_text(json.dumps(report, indent=2))
    if render:
        boards(root)
    return report


def _fixture_prompt(prompt):
    try:
        plan(prompt)
    except ValueError:
        return False
    return True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "design":
        from .cad_engineering import main as design

        return design(argv[1:])
    if argv and (
        argv[0] == "describe"
        or (
            argv[0] not in ("generate", "channel", "arena", "cht", "step", "project")
            and not _fixture_prompt(argv[0])
            and not argv[0].startswith("-")
            and "--no-render" not in argv
            and not any(arg.startswith("--engine") for arg in argv)
        )
    ):
        from .cad_text import main as describe

        return describe(argv[1:] if argv[0] == "describe" else argv)
    if argv and argv[0] == "project":
        from .cad_project import main as build

        return build(argv[1:])
    if argv and argv[0] in ("generate", "channel", "arena", "cht", "step"):
        from .cad_studio import main as studio

        return studio(argv)
    parser = argparse.ArgumentParser(
        description="Quoted description or fixture. Subcommands: design, describe, generate, channel, arena, cht, step, project"
    )
    parser.add_argument("prompt", help="feixe, radiador, placas, flange, dissipador, todos")
    parser.add_argument("--provider", choices=("local", "astra", "opus"), default="local")
    parser.add_argument("--model")
    parser.add_argument("--engine", choices=(*ENGINES, "all"), default="all")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--no-render", action="store_true")
    a = parser.parse_args(argv)
    try:
        report = compare(a.prompt, a.provider, a.engine, a.out, a.model, not a.no_render)
    except (OSError, KeyError, IndexError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return int(any("error" in r or r.get("preview") is False for r in report["results"].values()))


def mesh_stats(path):
    """STL signed volume magnitude, including all assembly shells."""
    import numpy as np

    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) == 84 + 50 * count:
        triangles = np.frombuffer(raw, dtype="3f4,(3,3)f4,u2", offset=84)["f1"].astype(float)
    else:
        triangles = np.array(
            [row.split()[1:] for row in raw.splitlines() if row.strip().startswith(b"vertex ")],
            float,
        ).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Invalid mesh")
    volume = abs(np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2])) / 6)
    return {
        "triangles": len(triangles),
        "mesh_mm3": float(volume),
        "size_mm": np.ptp(triangles.reshape(-1, 3), axis=0).tolist(),
    }


def boards(root):
    """Compose the rendered output from each kernel in fixed order."""
    from PIL import Image, ImageDraw, ImageFont

    names = ("FreeCAD", "CadQuery", "build123d", "OpenSCAD", "SolidCraft")
    titles = (
        "Feixe tubular",
        "Radiador aletado",
        "Conjunto de placas",
        "Flange com pescoço",
        "Dissipador bipartido",
    )

    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()

    rows = []
    for case, title in zip(CASES, titles, strict=True):
        d = root / case
        if not d.exists():
            continue
        row = Image.new("RGB", (2400, 565), "#0b1826")
        draw = ImageDraw.Draw(row)
        draw.text((32, 16), title, font=font(39), fill="#f2fafc")
        draw.text(
            (2360, 26),
            "PINNeAPPle    /    CAD     +     " + case.upper(),
            font=font(22),
            anchor="ra",
            fill="#64d7ca",
        )
        for i, e in enumerate(ENGINES):
            x = i * 480
            draw.rounded_rectangle((x + 12, 82, x + 468, 548), 14, fill="#162939")
            draw.text((x + 32, 98), names[i], font=font(27), fill="white")
            p = d / e / "model.png"
            if not p.is_file():
                draw.text((x + 32, 300), "Sem imagem", font=font(22))
                continue
            with Image.open(p) as im:
                im.thumbnail((440, 360))
                row.paste(im, (x + 20, 135), im.getchannel("A"))
            data = mesh_stats(p.with_suffix(".stl"))
            draw.text(
                (x + 30, 502),
                f"{data['triangles']:,} tri.    /    {data['mesh_mm3'] / 1000:.2f} cm³",
                font=font(21),
                fill="#89dcd3",
            )
        row.save(d / "comparison.png")
        rows.append(row)
    sheet = Image.new("RGB", (2400, 565 * len(rows)))
    for i, row in enumerate(rows):
        sheet.paste(row, (0, i * 565))
    sheet.save(root / "comparison.png")


def request_json(task, provider, model):
    import urllib.request

    if provider not in ("astra", "opus") or not model:
        raise ValueError("Set an explicit provider and API model ID")
    headers = {"Content-Type": "application/json"}
    if provider == "astra":
        url = "https://api.openai.com/v1/responses"
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
        body = {"model": model, "input": task, "store": False}
    else:
        url = "https://api.anthropic.com/v1/messages"
        headers.update(
            {
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
            }
        )
        body = {
            "model": model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": task}],
        }
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.load(response)
    if provider == "astra":
        content = [
            p
            for item in data["output"]
            for p in item.get("content", [])
            if p.get("type") == "output_text"
        ]
    else:
        content = [p for p in data["content"] if p.get("type") == "text"]

    if not content:
        raise ValueError("Empty model response")
    return json.loads(content[0]["text"])


if __name__ == "__main__":
    raise SystemExit(main())
