"""Rebuild trusted, local multi-assembly CAD projects from declarative inputs."""

import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cad_studio import generate, resolve


def _identifier(key):
    if not isinstance(key, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,48}", key):
        raise ValueError("Invalid project identifier")
    return key


def _read(source):
    with zipfile.ZipFile(source) as z:
        if (
            len(set(z.namelist())) != len(z.namelist())
            or sum(f.file_size for f in z.infolist()) > 32_000_000
        ):
            raise ValueError("Invalid project size or duplicate member")
        cfg = json.loads(z.read("project.json"))
        page = z.read("viewer.html")
        extras = {k: z.read(k) for k in ("reference.png", "reference.md") if k in z.namelist()}
    if cfg["version"] != 1 or page.count(b"__DATA__") != 1:
        raise ValueError("Expected project v1 and one viewer payload slot")
    _identifier(cfg["name"])
    parts = cfg["parts"]
    scenes = cfg["scenes"]
    if (
        not 1 <= len(parts) <= 128
        or not 1 <= len(scenes) <= 64
        or not set(cfg["step"]) <= set(scenes)
    ):
        raise ValueError("Invalid assembly manifest")
    for table in (parts, scenes):
        if len({_identifier(k).lower() for k in table}) != len(table):
            raise ValueError("Case-insensitive file name collision")
    for item in parts.values():
        if type(item["scale"]) not in (int, float) or not 0 < item["scale"] <= 100:
            raise ValueError("Invalid scale")
        for key, _, _ in resolve(item["spec"]):
            _identifier(re.sub(r"[0-9]+$", "", key))
    for _name, items in scenes.items():
        if not 1 <= len(items) <= 5000:
            raise ValueError("Invalid scene size")
        for key, x, y, z in items:
            if key not in parts or any(
                type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e7
                for v in (x, y, z)
            ):
                raise ValueError("Invalid placement")
    for color in cfg["color"].values():
        if not re.fullmatch("[a-fA-F0-9]{6}", color):
            raise ValueError("Expected six hexadecimal color digits")
    return cfg, page, extras


def _group(root, key, item):
    path = root / "groups" / key
    result = generate(path, key, spec=item["spec"], render=False)
    if not result["ok"]:
        raise ValueError(f"{key}: {result['attempts'][-1].get('error')}")
    return path / "revision0/cadquery/model.step"


def _assemble(cfg, files, out):
    import cadquery as cq

    shapes = {}
    data = {}
    rows = []
    for key, item in cfg["parts"].items():
        specs = item["spec"]["components"]
        solids = cq.importers.importStep(str(files[key])).solids().vals()
        scale = item["scale"]
        group = {}
        for obj, s in zip(specs, solids, strict=True):
            label = re.sub("[0-9]+$", "", obj["id"])
            group.setdefault(label, []).append(s)
        shape = cq.Compound.makeCompound(solids)
        shapes[key] = shape if scale == 1 else shape.scale(scale)
        rows.append([key, len(solids), scale, round(shapes[key].Volume() / 1e6, 4), True])
        data[key] = []
        for label, sub in group.items():
            pts = []
            tri = []
            for s in sub:
                vertices, indices = s.tessellate(0.1, 0.21)
                offset = len(pts) // 3
                pts.extend(round(c * scale, 3) for p in vertices for c in p.toTuple())
                tri.extend(i + offset for f in indices for i in f)
            data[key].append([label, cfg["color"].get(label, "8babb6"), pts, tri, len(sub)])
    with (out / "Verificacoes.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            ["grupo", "solidos", "fator_restauracao", "volume_geometrico_L", "checagem_PINNeAPPle"]
        )
        w.writerows(rows)
    return shapes, dict(parts=data, scenes=cfg["scenes"])


def _audit(solids):
    boxes = [s.BoundingBox() for s in solids]
    for i, b in enumerate(boxes):
        for j, c in enumerate(boxes[:i]):
            if all(
                min(getattr(b, k + "max"), getattr(c, k + "max"))
                - max(getattr(b, k + "min"), getattr(c, k + "min"))
                > 1e-5
                for k in "xyz"
            ):
                v = solids[i].intersect(solids[j]).Volume()
                if v > 1e-4:
                    raise ValueError(f"Interference between solids {i} and {j}: {v} mm3")


def _step(cfg, shapes, out):
    import cadquery as cq

    (out / "STEP").mkdir()
    with (out / "Conjuntos.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "solidos", "X_mm", "Y_mm", "Z_mm", "reimportacao_valida"])
        for name, expected in cfg["step"].items():
            model = cq.Compound.makeCompound(
                [shapes[k].translate((x, y, z)) for k, x, y, z in cfg["scenes"][name]]
            )
            path = str(out / "STEP" / (name + ".step"))
            cq.exporters.export(model, path)
            loaded = cq.importers.importStep(path).val()
            bb = loaded.BoundingBox()
            solids = loaded.Solids()
            dims = [len(solids), round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)]
            if expected is None:
                original = model.BoundingBox()
                expected = [
                    len(model.Solids()),
                    round(original.xlen, 2),
                    round(original.ylen, 2),
                    round(original.zlen, 2),
                ]
            if dims != expected or not loaded.isValid() or len(solids) != len(model.Solids()):
                raise ValueError(f"{name}: STEP check failed, measured {dims}")
            _audit(solids)
            w.writerow([name, *dims, True])


def build_project(source, out="runs", jobs=3, usdz=True):
    """Generate in a unique directory. Viewer templates contain JavaScript. Use trusted sources."""
    from .cad_exchange import write_glb, write_usdz

    cfg, page, extras = _read(source)
    if not 1 <= jobs <= 8:
        raise ValueError("Use 1..8 workers")
    if usdz:
        from importlib.util import find_spec

        if find_spec("pxr") is None:
            raise ImportError("Install usd-core or use --no-usdz")
    name = cfg["name"]
    out = Path(out).resolve()
    out.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix=name + "-", dir=out))
    dest = root / "export"
    dest.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = {key: pool.submit(_group, root, key, item) for key, item in cfg["parts"].items()}
        files = {key: f.result() for key, f in futures.items()}
    shapes, data = _assemble(cfg, files, dest)
    raw = json.dumps(data, separators=(",", ":")).encode()
    payload = base64.b64encode(gzip.compress(raw, 5, mtime=cfg["mtime"]))
    html = page.replace(b"__DATA__", payload)
    viewer = dest / (name + "-3D.html")
    viewer.write_bytes(html)
    sha = hashlib.sha256(html).hexdigest()
    _step(cfg, shapes, dest)
    write_glb(data, cfg, dest)
    if usdz:
        write_usdz(data, cfg, dest)
    for k, v in extras.items():
        (dest / k).write_bytes(v)
    shutil.copyfile(source, dest / (name + ".ppcad"))
    result = dict(
        groups=len(files),
        step=len(cfg["step"]),
        scenes=len(cfg["scenes"]),
        usdz=usdz,
        viewer_sha256=sha,
        identical=sha == cfg.get("sha256") if cfg.get("sha256") else None,
    )
    if "plan" in cfg:
        (dest / "plan.json").write_text(json.dumps(cfg["plan"], indent=2))
    (dest / "report.json").write_text(json.dumps(result, indent=2))
    archive = shutil.make_archive(str(root / (name + "-CAD")), "zip", dest)
    return dict(result, viewer=str(viewer), archive=archive)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild a trusted local .ppcad project")
    parser.add_argument("source")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--no-usdz", action="store_true")
    a = parser.parse_args(argv)
    result = build_project(a.source, a.out, a.jobs, not a.no_usdz)
    print(json.dumps(result, indent=2))
    return 1 if result["identical"] is False else 0
