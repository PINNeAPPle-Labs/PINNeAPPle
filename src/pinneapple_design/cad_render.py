"""Blender 4.3 background renderer. One scene per STL."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

for arg in sys.argv[sys.argv.index("--") + 1 :]:
    path = Path(arg).resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 10
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 1100
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (0.23, 0.28, 0.35)
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = bpy.context.object
    center = sum((Vector(v) for v in obj.bound_box), Vector()) / 8
    size = max(obj.dimensions)
    obj.scale *= 4 / size
    obj.location = -center * 4 / size
    for name, color in [
        ("Steel", (0.34, 0.48, 0.59, 1)),
        ("Copper", (0.8, 0.32, 0.1, 1)),
    ]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        node = mat.node_tree.nodes.get("Principled BSDF")
        node.inputs["Base Color"].default_value = color
        node.inputs["Metallic"].default_value = 0.64
        node.inputs["Roughness"].default_value = 0.31
        obj.data.materials.append(mat)
    case = path.parents[1].name
    for face in obj.data.polygons:
        z = face.center.z / size
        if (
            (
                case in ("bundle", "radiator")
                and abs(face.normal.z) < 0.05
                and max(obj.data.vertices[k].co.z for k in face.vertices)
                - min(obj.data.vertices[k].co.z for k in face.vertices)
                > size * 0.045
            )
            or (case == "plates" and z > 0.85)
            or (case == "sink" and z < 0.057)
            or (case == "flange" and 0.101 < z < 0.15)
        ):
            face.material_index = 1
    for loc, power, width in [
        ((-4, -4, 7), 1250, 5),
        ((4, 3, 5), 1550, 4),
        ((2, -5, 0), 420, 3),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        light.data.energy = power
        light.data.size = width
    bpy.ops.object.camera_add(location=(5, -8, 5 if case in ("bundle", "radiator") else 7))
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = {
        "bundle": 6.1,
        "radiator": 6.6,
        "plates": 6.7,
        "flange": 5.2,
        "sink": 5.7,
    }.get(case, 7.6)
    camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path.with_suffix(".png"))
    bpy.ops.render.render(write_still=True)
