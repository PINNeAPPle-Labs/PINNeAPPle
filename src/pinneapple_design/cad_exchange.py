"""Local GLB and USDZ writers for CAD assemblies."""

import json
import struct

import numpy as np


def write_glb(data, cfg, dest):
    (dest / "GLB").mkdir(exist_ok=True)
    for scene, items in data["scenes"].items():
        blob = bytearray()
        doc = dict(
            asset={"version": "2.0", "generator": cfg["name"] + " • PINNeAPPle CAD"},
            scene=0,
            scenes=[dict(name=scene, nodes=[])],
            nodes=[],
            meshes=[],
            accessors=[],
            bufferViews=[],
            materials=[],
        )

        def block(a, index=False, *, blob=blob, doc=doc):
            record = {
                "buffer": 0,
                "byteOffset": len(blob),
                "byteLength": a.nbytes,
                "target": 34963 if index else 34962,
            }
            doc["bufferViews"].append(record)
            ac = {
                "bufferView": len(doc["bufferViews"]) - 1,
                "componentType": 5125 if index else 5126,
                "type": "SCALAR" if index else "VEC3",
                "count": a.size if index else len(a),
            }
            if not index:
                ac.update(min=a.min(0).tolist(), max=a.max(0).tolist())
            doc["accessors"].append(ac)
            blob.extend(a.tobytes())
            return len(doc["accessors"]) - 1

        refs = {}
        for k, x, y, z in items:
            if k not in refs:
                refs[k] = []
                for name, color, points, faces, _num in data["parts"][k]:
                    ps = np.array(points, dtype="<f4").reshape(-1, 3)[:, [0, 2, 1]] * 0.001
                    ps[:, 2] *= -1
                    tris = np.array(faces, dtype="<u4").reshape(-1, 3)
                    a, b, c = ps[tris].transpose(1, 0, 2)
                    norm = np.cross(b - a, c - a)
                    N = np.zeros_like(ps)
                    for i in range(3):
                        np.add.at(N, tris[:, i], norm)
                    lengths = np.linalg.norm(N, axis=1)
                    N[lengths == 0] = [0, 1, 0]
                    N /= np.where(lengths > 0, lengths, 1)[:, None]
                    rgb = [(int(color[i : i + 2], 16) / 255) ** 2.2 for i in [0, 2, 4]]
                    mat = dict(
                        name=name,
                        doubleSided=True,
                        pbrMetallicRoughness=dict(
                            baseColorFactor=rgb + [0.25 if name in cfg.get("glass", []) else 1],
                            metallicFactor=0.18,
                            roughnessFactor=0.46,
                        ),
                    )
                    if name in cfg.get("glass", []):
                        mat.update(alphaMode="BLEND")
                    doc["materials"].append(mat)
                    prim = dict(
                        attributes={"POSITION": block(ps), "NORMAL": block(N)},
                        indices=block(tris, True),
                        material=len(doc["materials"]) - 1,
                    )
                    refs[k].append((len(doc["meshes"]), name))
                    doc["meshes"].append(dict(name=k + " / " + name, primitives=[prim]))
            idx = len(doc["nodes"])
            doc["scenes"][0]["nodes"].append(idx)
            doc["nodes"].append(
                dict(
                    name=k,
                    translation=[x / 1000, z / 1000, -y / 1000],
                    children=list(range(idx + 1, idx + 1 + len(refs[k]))),
                )
            )
            for mesh, name in refs[k]:
                doc["nodes"].append(dict(mesh=mesh, name=name))
        doc["buffers"] = [dict(byteLength=len(blob))]
        j = json.dumps(doc, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        raw = (
            struct.pack("<4sIIII", b"glTF", 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A)
            + j
            + struct.pack("<II", len(blob), 0x004E4942)
            + blob
        )
        (dest / "GLB" / (scene + ".glb")).write_bytes(raw)


def write_usdz(data, cfg, dest):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

    (dest / "USDZ").mkdir(exist_ok=True)
    for name, items in data["scenes"].items():
        f = str(dest.parent / (cfg["name"].lower() + "_" + name + ".usdc"))
        stage = Usd.Stage.CreateNew(f)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, ("/" + cfg["name"]))
        stage.SetDefaultPrim(root.GetPrim())
        refs = {}
        for i, (k, x, y, z) in enumerate(items):
            gid = "/" + cfg["name"] + "/" + k + "_" + str(i)
            obj = UsdGeom.Xform.Define(stage, gid)
            obj.AddTranslateOp().Set(Gf.Vec3d(x / 1000, z / 1000, -y / 1000))
            if k in refs:
                obj.GetPrim().GetReferences().AddInternalReference(refs[k])
                continue
            refs[k] = gid
            for label, c, xyz, t, _num in data["parts"][k]:
                geo = UsdGeom.Mesh.Define(stage, gid + "/" + label)
                a = np.array(xyz, dtype=np.float32).reshape(-1, 3)[:, [0, 2, 1]] * 0.001
                a[:, 2] *= -1
                geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(a.copy()))
                geo.CreateFaceVertexCountsAttr([3] * (len(t) // 3))
                geo.CreateFaceVertexIndicesAttr(t)
                geo.CreateSubdivisionSchemeAttr("none")
                geo.CreateDoubleSidedAttr(True)
                geo.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(geo.GetPointsAttr().Get()))
                rgb = Gf.Vec3f(*[(int(c[i : i + 2], 16) / 255) ** 2.2 for i in [0, 2, 4]])
                geo.CreateDisplayColorAttr([rgb])
                mat = UsdShade.Material.Define(stage, "/" + cfg["name"] + "/Materials/M" + c)
                sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shading"))
                sh.CreateIdAttr("UsdPreviewSurface")
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.44)
                if label in cfg.get("glass", []):
                    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.23)
                mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)
        stage.GetRootLayer().Save()
        target = str(dest / "USDZ" / (name + ".usdz"))
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(f), target):
            raise ValueError("USDZ packaging failed")
        new = Usd.Stage.Open(target)
        n = sum(p.IsA(UsdGeom.Mesh) for p in new.Traverse())
        if n != sum(len(data["parts"][item[0]]) for item in items):
            raise ValueError("USDZ mesh count mismatch")
