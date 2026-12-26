"""Trusted Blender render of generated FEM surface JSON, not an uploaded scene."""
import bpy,json,math
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/"results";d=json.loads((root/"steel_surface.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
coords=d["coords_m"];tri=d["triangles"];values=d["displacement_z_mm"]
mesh=bpy.data.meshes.new("Actual native P2 exterior");mesh.from_pydata(coords,[],tri);mesh.update()
obj=bpy.data.objects.new("Steel cantilever native FEM",mesh);bpy.context.collection.objects.link(obj)
lo=min(values);hi=max(values)
def jet(t): return tuple(max(0,min(1,1.5-abs(4*t-x))) for x in (3,2,1))
a=mesh.color_attributes.new(name="native_displacement",type="FLOAT_COLOR",domain="POINT")
for c,v in zip(a.data,values):
    rgb=jet((v-lo)/(hi-lo) if hi>lo else .5);c.color=(*[x**2.2 for x in rgb],1)
mat=bpy.data.materials.new("Displacement [mm]");mat.use_nodes=True
nodes=mat.node_tree.nodes;links=mat.node_tree.links
vertex=nodes.new("ShaderNodeVertexColor");vertex.layer_name=a.name
links.new(vertex.outputs["Color"],nodes.get("Principled BSDF").inputs["Base Color"])
nodes.get("Principled BSDF").inputs["Roughness"].default_value=.55
obj.data.materials.append(mat)
scene=bpy.context.scene
scene.render.engine="CYCLES";scene.cycles.samples=32;scene.cycles.use_denoising=False;scene.cycles.device="CPU"
scene.render.threads_mode="FIXED";scene.render.threads=2
scene.render.resolution_x=1100;scene.render.resolution_y=500;scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG";scene.view_settings.view_transform="Standard"
scene.world=bpy.data.worlds.new("Background");scene.world.use_nodes=True;scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.035,.06,.1,1)
box=[obj.matrix_world@Vector(x) for x in obj.bound_box];center=sum(box,Vector((0,0,0)))/8;extent=max((x-center).length for x in box)
camera=bpy.data.objects.new("Camera",bpy.data.cameras.new("Camera"));scene.collection.objects.link(camera)
camera.location=center+Vector((.2,-1.5,1.1)).normalized()*extent*4
camera.rotation_euler=(center-camera.location).to_track_quat("-Z","Y").to_euler()
camera.data.type="ORTHO";camera.data.ortho_scale=extent*2.5;scene.camera=camera
for idx,(dr,power) in enumerate([((1,-2,3),350),((-2,1,2),220),((2,2,1),140)]):
    l=bpy.data.lights.new("area"+str(idx),"AREA");l.energy=power*extent**2;l.shape="DISK";l.size=extent*2
    o=bpy.data.objects.new(l.name,l);scene.collection.objects.link(o);o.location=center+Vector(dr).normalized()*extent*3;o.rotation_euler=(center-o.location).to_track_quat("-Z","Y").to_euler()
scene.render.filepath=str(root/"steel_native_raw.png");bpy.ops.render.render(write_still=True)
bpy.ops.object.select_all(action="DESELECT");obj.select_set(True);bpy.context.view_layer.objects.active=obj
bpy.ops.export_scene.gltf(filepath=str(root/"steel_native.glb"),export_format="GLB",use_selection=True)
(root/"steel_render_meta.json").write_text(json.dumps({"blender_version":bpy.app.version_string,"m_per_px":camera.data.ortho_scale/1100,"range_mm":[lo,hi],"source_sha256":d["source_sha256"]}))

