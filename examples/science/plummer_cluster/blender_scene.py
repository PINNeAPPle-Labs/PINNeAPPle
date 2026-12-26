"""Render measured simulated tracer positions with speed-coded glyphs in Blender."""
import csv
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
rows = list(csv.DictReader((out/"blender_particles.csv").open()))
data = [(float(r["x"]), float(r["y"]), float(r["z"]), float(r["speed"])) for r in rows]
palette = [(0.15,.25,.8), (.1,.55,1), (.29,.85,1), (.95,.96,1), (1,.75,.32), (1,.35,.08)]
mats=[]
for i,rgb in enumerate(palette):
    mat=bpy.data.materials.new(f"Speed bin {i+1}")
    mat.use_nodes=True
    nodes=mat.node_tree.nodes
    nodes.clear()
    e=nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value=(*rgb,1)
    e.inputs["Strength"].default_value=3.0
    o=nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(e.outputs[0],o.inputs[0])
    mats.append(mat)

# Equal-sized octahedral glyphs (not actual stellar radii). Each center comes
# directly from the final timestep, restricted to the documented view radius.
verts, faces, bins=[],[],[]
glyph=.020
coords=((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
triangles=((0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5))
for x,y,z,s in data:
    if x*x+y*y+z*z > 7**2:
        continue
    i=len(verts)
    verts.extend((x+glyph*u,y+glyph*v,z+glyph*w) for u,v,w in coords)
    faces.extend(tuple(i+k for k in tri) for tri in triangles)
    bins.extend([min(5,int(s/1.4*6))]*8)
mesh=bpy.data.meshes.new("Actual simulated particle centers")
mesh.from_pydata(verts,[],faces)
mesh.update()
obj=bpy.data.objects.new("Plummer stellar tracers at t=8",mesh)
bpy.context.collection.objects.link(obj)
for mat in mats:
    obj.data.materials.append(mat)
for face,b in zip(mesh.polygons,bins):
    face.material_index=b

scene=bpy.context.scene
scene.world.color=(0,0,0)
scene.world.use_nodes=True
scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.002,.004,.015,1)
scene.world.node_tree.nodes["Background"].inputs[1].default_value=.3
bpy.ops.object.camera_add(location=(12,-17,10))
camera=bpy.context.object
camera.rotation_euler=(-camera.location).to_track_quat("-Z","Y").to_euler()
camera.data.type="ORTHO"
camera.data.ortho_scale=13.8
scene.camera=camera
scene.render.engine="CYCLES"
scene.cycles.samples=8
scene.cycles.use_denoising=False
scene.render.resolution_x=1200
scene.render.resolution_y=1200
scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG"
scene.render.filepath=str(out/"cluster_render.png")
scene.use_nodes=True
nt=scene.node_tree
nt.nodes.clear()
rl=nt.nodes.new("CompositorNodeRLayers")
g=nt.nodes.new("CompositorNodeGlare")
g.glare_type="FOG_GLOW"
g.threshold=1
g.quality="HIGH"
g.size=8
co=nt.nodes.new("CompositorNodeComposite")
nt.links.new(rl.outputs["Image"],g.inputs["Image"])
nt.links.new(g.outputs["Image"],co.inputs["Image"])
scene.view_settings.view_transform="AgX"
scene.render.threads_mode="FIXED"
scene.render.threads=2
bpy.ops.wm.save_as_mainfile(filepath=str(out/"cluster_scene.blend"),compress=True)
bpy.ops.render.render(write_still=True)
print(f"RENDERED {len(verts)//6} actual tracers of {len(data)} at t=8. Glyph radius {glyph}; display r<=7a.")
