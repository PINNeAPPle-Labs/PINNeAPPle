"""Natural-language assembly planning, with no pre-existing CAD project required."""

import argparse
import json
import math
import os
import re
import tempfile
import unicodedata
import zipfile
from pathlib import Path

from .cad_compare import CASES, geometry, request_json
from .cad_project import build_project
from .cad_studio import CONTRACT, local, resolve

NUM = r"\d+(?:\.\d+)?"
UNIT = r"mm|cm|m"
PALETTE = {
    "Shell": "729cb5",
    "Rib": "437487",
    "Tank": "63b3b3",
    "Plate": "8cb4bc",
    "Tube": "eaa65a",
    "Nozzle": "ffa14d",
    "Pipe": "4fc2be",
    "Beam": "7e9ba8",
    "Deck": "becbd0",
    "Header": "26768b",
    "Mirror": "6aa7ca",
    "Panel": "236083",
    "Frame": "457088",
    "Port": "ed934f",
}


def mm(value, unit):
    return float(value) * {"m": 1000, "cm": 10, "mm": 1}[unit]


def dimensions(text, kind, n):
    pattern = (
        kind
        + r"\s*(?:de |com |medindo |of )?"
        + r"\s*[x×]\s*".join([rf"({NUM})\s*({UNIT})?"] * n)
        + r"\b"
    )
    match = re.search(pattern, text)
    if not match:
        return None
    values = match.groups()
    if not values[-1]:
        raise ValueError("Specify a unit: mm, cm or m")
    return [mm(v, u or values[-1]) for v, u in zip(values[::2], values[1::2], strict=True)]


def parse_text(prompt):
    """Extract a constrained local layout. Keep all inferred values visible."""
    s = (
        unicodedata.normalize("NFKD", prompt.replace("×", "x"))
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )
    s = re.sub(r"(?<=\d),(?=\d)", ".", s).replace("³", "3")
    for word, digit in [
        ("dois", 2),
        ("duas", 2),
        ("tres", 3),
        ("quatro", 4),
        ("cinco", 5),
        ("seis", 6),
        ("sete", 7),
        ("nove", 9),
        ("oito", 8),
        ("dez", 10),
    ]:
        s = re.sub(rf"\b{word}\b", str(digit), s)
    if re.search(r"\b(sem|exceto|without|nao incluir|instead of)\b", s):
        raise ValueError("Local mode requires an affirmative list of equipment")

    def count(noun, default=0):
        if re.search(rf"(?<!\d)(?:-\s*\d+|\d+\.\d+)\s+(?:{noun})\b", s):
            raise ValueError("Use non-negative integer equipment counts")
        hits = re.findall(rf"(?<![\d.\-])(\d+)\s+(?:{noun})\b", s)
        if len(hits) > 1:
            raise ValueError("Specify one count per equipment type")
        return int(hits[0]) if hits else default

    def length(pattern, default):
        v = re.search(pattern + rf"\s*(?:de |a |of )?({NUM})\s*({UNIT})\b", s)
        return mm(*v.groups()) if v else default

    plant = bool(
        re.search(r"dessalini|desalin|evaporador|evaporator|flash|modulos?\b|modules?\b", s)
    )
    array = dimensions(s, r"(?:plataforma|platform)", 2)
    module = dimensions(s, r"(?:vasos?|corpo|vessels?|modulos?|modules?)", 3)
    n = count("modulos?|modules?|evaporador(?:es)?|evaporators?", 1 if plant else 0)
    tubes = count("tubos?|tubes?", 24 if plant else 0)
    tanks = count(
        "tanques?|tanks?|reservatorios?",
        1 if re.search(r"\b(?:tanque|tank|reservatorio)\b", s) else 0,
    )
    plates = count("placas?|plates?", 12 if "trocador" in s and "placas" in s else 0)
    solar = count("coletor(?:es)?|collectors?")
    pv = count("painel|paineis|panels?")
    if not any((n, tubes, tanks, plates, solar, pv)):
        desc = re.sub(r"^(?:gere|crie|modele|make|generate) (?:um |uma |a )?", "", s)
        try:
            spec = local(desc)
        except ValueError:
            aliases = {
                "radiador": "radiator",
                "dissipador": "sink",
                "feixe": "bundle",
                "placas": "plates",
            }
            case = aliases.get(desc, desc)
            if case not in CASES:
                raise ValueError(
                    "Local description not recognized. Try a dimensioned part, a flash plant or an explicit LLM provider."
                ) from None
            spec = spec_from(geometry(case))
        return {"custom": spec}
    capacity = re.search(
        r"(?:tanques?|reservatorios?|tanks?)\s+(?:de |of )?(" + NUM + r")\s*(m3|litros|l)\b", s
    )
    volume = float(capacity[1]) * (1 if capacity[2] == "m3" else 0.001) if capacity else None
    rows = count("fileiras?|linhas?|rows?", 2 if n > 1 else 1)
    if n and not 1 <= rows <= n:
        raise ValueError("Invalid row count")
    od = length(r"(?:diametro externo|diametro|od|tubos? de|tubes? of)", 25)
    return dict(
        modules=n,
        rows=rows,
        vessel=module or [3000, 1800, 2200],
        platform=array,
        elevation=length(
            r"(?:elevacao|altura da plataforma|elevada|piso|plataforma(?=\s*\+))(?:\s*\+)?",
            0 if n == 1 and not array else 6000,
        ),
        tubes=tubes,
        od=od,
        bore=length(r"(?:diametro interno|id)", od * 0.9),
        pitch=length(r"(?:passo|pitch)", od * 1.3),
        layers=count("camadas?|layers?", max(1, math.ceil(math.sqrt(tubes)))),
        nozzles=count("bicos?|nozzles?", 3),
        tanks=tanks,
        tank_m3=volume if volume is not None else 20,
        plates=plates,
        collectors=solar,
        panels=pv,
    )


def spec_from(parts):
    return dict(
        parameters={},
        constraints=[],
        components=[
            dict(id=f"{label}{i}", body=body, cuts=list(cuts))
            for i, (label, body, cuts) in enumerate(parts)
        ],
    )


def box(x, y, z, length, w, h):
    return [x, y, z, h, length, w]


def pipe(x, y, z, length, r):
    return dict(primitive=[0, 0, 0, length, r], rotate=[0, 90, 0], translate=[x, y, z])


def compile_scene(plan):
    """Compile dimensioned parts into reusable groups and placed assemblies."""
    groups = {}
    scenes = {}

    def group(key, items, scale=1):
        spec = spec_from(items)
        resolve(spec)
        groups[key] = {"scale": scale, "spec": spec}
        return [key, 0, 0, 0]

    def placed(keys, x, y, z):
        return [[key, a + x, b + y, c + z] for key, a, b, c in keys]

    if set(plan) == {"custom"}:
        resolve(plan["custom"])
        return {"Part": {"spec": plan["custom"], "scale": 1}}, {"Model": [["Part", 0, 0, 0]]}
    limits = dict(
        modules=32,
        rows=32,
        tubes=160,
        layers=32,
        nozzles=24,
        tanks=32,
        plates=40,
        collectors=500,
        panels=1500,
    )
    for key, limit in limits.items():
        if type(plan[key]) is not int or not 0 <= plan[key] <= limit:
            raise ValueError(f"Invalid {key} count (max {limit})")
    n, t = plan["modules"], plan["tubes"]
    length, w, h = plan["vessel"]
    od, bore, pitch, layers = map(plan.get, ["od", "bore", "pitch", "layers"])
    if not (400 <= length <= 9500 and 400 <= w <= 9500 and 450 <= h <= 9500):
        raise ValueError("Vessel outside supported size")
    deck = plan["elevation"]
    if not 0 <= deck <= 30000:
        raise ValueError("Invalid deck elevation")
    overall = []
    skid = []
    if t:
        if not (1 <= layers <= t and 0 < bore < od < pitch and pitch - od > 0.3):
            raise ValueError("Require 0 < bore < OD < pitch and valid layer count")
        dy = pitch * math.sqrt(3) / 2
        pts = []
        for row in range(layers):
            q = t // layers + int(row < t % layers)
            pts.extend(
                [
                    (
                        (i - (math.ceil(t / layers) - 1) / 2) * pitch
                        + (0.25 if row % 2 else -0.25) * pitch,
                        row * dy + od / 2 + 8,
                    )
                    for i in range(q)
                ]
            )
        half = max(abs(y) for y, z in pts) + od / 2 + 8
        depth = (layers - 1) * dy + od + 16
        if n and 2 * half > w - 60:
            raise ValueError("Bundle does not fit the vessel width")
        bundle = []
        for j in range(0, t, 48):
            bundle.append(
                group(
                    "Bundle" + str(j // 48),
                    [
                        ("Tube", pipe(0, y, z, length, od / 2), [pipe(0, y, z, length, bore / 2)])
                        for y, z in pts[j : j + 48]
                    ],
                )
            )
        if t <= 160:
            bundle.append(
                group(
                    "Sheet",
                    [
                        (
                            "Plate",
                            box(0, -half, 0, 12, 2 * half, depth),
                            [pipe(0, y, z, 12, od / 2 + 0.1) for y, z in pts],
                        )
                    ],
                )
            )
            bundle.append(["Sheet", length - 12, 0, 0])
        else:
            raise ValueError("At most 160 holes per sheet")
        bundle.append(
            group(
                "Casing",
                [("Frame", box(0, y, 0, length, 10, depth), []) for y in (-half - 10, half)]
                + [("Header", box(0, -half - 10, depth, length, 2 * half + 20, 14), [])],
            )
        )
        scenes["Condenser"] = bundle
        if n:
            skid += placed(bundle, 0, w / 2, h)
        else:
            overall += bundle
    if n:
        rows = plan["rows"]
        if not 1 <= rows <= n:
            raise ValueError("Invalid rows")
        cols = math.ceil(n / rows)
        L, W = plan["platform"] or [cols * (length + 650), rows * (w + 500)]
        if not (cols * length < L <= 80000 and rows * (w + 30) <= W <= 80000):
            raise ValueError("Increase platform size or reduce module count")
        ribs = [
            ("Rib", box(x, y, 0, 28, 15, h), [])
            for x in [length * 0.1, length * 0.33, length * 0.66, length * 0.9]
            for y in [-15, w]
        ]
        shell = [("Shell", box(0, 0, 0, length, w, h), [box(12, 12, 12, length - 24, w - 24, h)])]
        internal = [
            (
                "Pipe",
                pipe(12, w / 2, h * 0.78, length - 24, 18),
                [pipe(12, w / 2, h * 0.78, length - 24, 14)],
            )
        ]
        for j in range(plan["nozzles"]):
            x = (j + 0.5) * length / plan["nozzles"]
            internal.append(
                ("Nozzle", [x, w / 2, h * 0.78 - 88, 70, 15], [[x, w / 2, h * 0.78 - 88, 70, 9]])
            )
        skid.extend([group("Vessel", shell + ribs), group("Spray", internal)])
        scenes["Evaporator"] = skid
        # Use the same envelope and body dimensions for the site view.
        group(
            "Unit",
            [("Shell", box(0, 0, 0, length, w, h), [])]
            + ribs
            + (
                [("Header", box(0, w / 2 - half - 10, h, length, 2 * half + 20, depth + 14), [])]
                if t
                else []
            ),
        )
        layout = [
            [
                "Unit",
                ((i % cols) + 0.5) * L / cols - length / 2,
                ((i // cols) + 0.5) * W / rows - w / 2,
                deck,
            ]
            for i in range(n)
        ]
        if deck:
            if deck < 400:
                raise ValueError("Deck height below support thickness")
            scale = max(1, math.ceil(max(L, W, deck) / 9000))
            pl = [("Deck", box(0, 0, (deck - 150) / scale, L / scale, W / scale, 150 / scale), [])]
            for i in range(min(8, cols)):
                for j in range(min(6, rows + 1)):
                    pl.append(
                        (
                            "Beam",
                            box(
                                ((i + 0.5) * L / min(8, cols) - 100) / scale,
                                (120 + j * (W - 240) / min(6, rows) - 100) / scale,
                                0,
                                200 / scale,
                                200 / scale,
                                (deck - 150) / scale,
                            ),
                            [],
                        )
                    )
            layout.append(group("Support", pl, scale))
        scenes["Platform"] = layout
        overall += layout
    else:
        L = length
        W = w
    y = W + 1200 if overall else 0
    if plan["tanks"]:
        volume = plan["tank_m3"]
        if not 0.2 <= volume <= 400:
            raise ValueError("Tank capacity outside 0.2..400 cubic metres")
        r = (volume * 1e9 / (2 * math.pi)) ** (1 / 3)
        group(
            "Tank",
            [
                ("Tank", [0, 0, 0, 2 * r + 20, r + 20], [[0, 0, 20, 2 * r + 1, r]]),
                ("Header", [0, 0, 2 * r + 20, 30, r + 20], []),
            ]
            + [
                ("Rib", [0, 0, h0, 20, r + 42], [[0, 0, h0, 20, r + 20]])
                for h0 in (r * 0.5, r, r * 1.5)
            ],
        )
        scenes["Storage"] = [
            ["Tank", r + 50 + i * (2 * r + 500), r + 50, 0] for i in range(plan["tanks"])
        ]
        overall += placed(scenes["Storage"], 0, y, 0)
        y += 2 * r + 1300
    if plan["plates"]:
        p = plan["plates"]
        ports = [(x, z) for x in (95, 555) for z in (130, 1270)]
        sheet = (
            group(
                "Pack",
                [
                    (
                        "Plate",
                        box(i * 16, 0, 0, 7, 650, 1400),
                        [pipe(i * 16, a, b, 7, 45) for a, b in ports],
                    )
                    for i in range(p)
                ],
            )
            if p <= 40
            else None
        )
        if not sheet:
            raise ValueError("At most 40 plates with four ports")
        ends = group(
            "Ends",
            [
                (
                    "Frame",
                    box(x, -30, -30, 38, 710, 1460),
                    [pipe(x, a, b, 38, 45) for a, b in ports],
                )
                for x in [-38, p * 16]
            ]
            + [("Port", pipe(-180, a, b, 142, 55), [pipe(-180, a, b, 142, 45)]) for a, b in ports],
        )
        scenes["Recovery"] = [sheet, ends]
        overall += placed([sheet, ends], 200, y, 30)
        y += 2200
    for key, label in [("collectors", "Solar"), ("panels", "PV")]:
        count = plan[key]
        if not count:
            continue
        if key == "collectors":
            mirror = []
            for j in range(24):
                a = -1000 + j * 2000 / 24
                b = a + 2000 / 24
                slope = (a + b) / 2000
                mirror.append(
                    (
                        "Mirror",
                        dict(
                            primitive=box(
                                0, 0, -4, 3000, math.hypot(b - a, (b - a) * slope) - 1, 4
                            ),
                            rotate=[math.degrees(math.atan(slope)), 0, 0],
                            translate=[0, a, a * a / 2000],
                        ),
                        [],
                    )
                )
            group(
                label, mirror + [("Tube", pipe(0, 0, 500, 3000, 18), [pipe(0, 0, 500, 3000, 15)])]
            )
        else:
            group(label, [("Panel", box(0, -550, 0, 2000, 1100, 50), [])])
        scenes[label] = [[label, 0, 0, 0]]
        stride = math.ceil(math.sqrt(count))
        overall.extend(
            [
                [label, (i % stride) * 3200, y + 1200 + (i // stride) * 2600, 800]
                for i in range(count)
            ]
        )
        y += 2600 * math.ceil(count / stride) + 1500
    if not overall:
        raise ValueError("No supported equipment")
    if len(scenes) > 1 or plan["panels"] or plan["collectors"]:
        scenes = {"Layout": overall, **scenes}
    return groups, scenes


def from_prompt(prompt, out="runs", provider="local", model=None, jobs=3, usdz=True):
    """Build an assembly from text. Remote providers require explicit selection."""
    from .cad_view import VIEWER

    if not prompt.strip() or len(prompt) > 4000:
        raise ValueError("Supply 1..4000 characters")
    if provider == "local":
        plan = parse_text(prompt)
    else:
        model = model or os.getenv(f"PINNEAPPLE_{provider.upper()}_MODEL")
        sample = parse_text("2 modules 2 tanks")
        task = (
            "Return only JSON. For evaporator layouts use this exact schema (mm except tank_m3, platform null or [length,width], integer counts, zero for absent equipment): "
            + json.dumps(sample)
            + " For other CAD return a single key custom containing this spec: "
            + CONTRACT
            + "\nRequest: "
            + prompt
        )
        plan = request_json(task, provider, model)
        if set(plan) not in (set(sample), {"custom"}):
            raise ValueError("Invalid CAD plan")
    groups, scenes = compile_scene(plan)
    cfg = dict(
        version=1,
        name="Design",
        parts=groups,
        color=PALETTE,
        scenes=scenes,
        step={key: None for key in scenes if key != "Layout"},
        mtime=0,
        glass=[],
        plan=plan,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Design.ppcad"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("project.json", json.dumps(cfg, allow_nan=False))
            z.writestr("viewer.html", VIEWER)
        return dict(build_project(path, out, jobs, usdz), plan=plan)


def main(argv):
    parser = argparse.ArgumentParser(description="Generate a conceptual CAD layout from text")
    parser.add_argument("prompt")
    parser.add_argument("--provider", choices=("local", "astra", "opus"), default="local")
    parser.add_argument("--model")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", default="runs")
    parser.add_argument("--no-usdz", action="store_true")
    a = parser.parse_args(argv)
    print(
        json.dumps(
            from_prompt(a.prompt, a.out, a.provider, a.model, a.jobs, not a.no_usdz), indent=2
        )
    )
    return 0
