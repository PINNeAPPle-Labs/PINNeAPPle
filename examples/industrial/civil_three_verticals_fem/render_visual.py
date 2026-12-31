import bpy,json
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parent;out=root/"visual";selection=json.loads((out/"selection.json").read_text())
def aim(obj,c):obj.rotation_euler=(Vector(c)-obj.location).to_track_quat("-Z","Y").to_euler()
for name,sel in selection.items():
 for idx in sel["cases"]:
    d=json.loads((out/f"{name}_{idx}.json").read_text());v=d["nodes"];tri=d["triangles"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene.render.engine="CYCLES";scene.cycles.samples=12;scene.cycles.use_denoising=False;scene.render.threads_mode="FIXED";scene.render.threads=1
    scene.render.resolution_x=620;scene.render.resolution_y=470;scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG"
    scene.world=bpy.data.worlds.new("Deep navy");scene.world.use_nodes=True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value=(.005,.009,.017,1);scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.85
    scene.view_settings.view_transform="Standard";scene.view_settings.look="None"
    mins=[min(x[k] for x in v) for k in range(3)];maxs=[max(x[k] for x in v) for k in range(3)]
    center=Vector([(a+b)/2 for a,b in zip(mins,maxs)]);span=max(b-a for a,b in zip(mins,maxs))
    obs=[]
    m=bpy.data.meshes.new("CAD tessellation from native mesh");m.from_pydata(v,[],tri);m.update()
    o=bpy.data.objects.new("CAD",m);bpy.context.collection.objects.link(o);obs.append(o)
    mat=bpy.data.materials.new("Gray CAD");mat.use_nodes=True;n=mat.node_tree.nodes;bs=n.get("Principled BSDF")
    bs.inputs["Base Color"].default_value=(.29,.34,.40,1);bs.inputs["Roughness"].default_value=.36;bs.inputs["Metallic"].default_value=.15;o.data.materials.append(mat)
    xyz=[];faces=[]
    for j,f in enumerate(tri):faces.append([3*j,3*j+1,3*j+2]);xyz.extend([v[k] for k in f])
    m=bpy.data.meshes.new("FEM stress field");m.from_pydata(xyz,[],faces);m.update()
    attr=m.color_attributes.new(name="stress",type="FLOAT_COLOR",domain="CORNER")
    for k,col in enumerate(d["colors"]):
        lin=[a/12.92 if a<=.04045 else ((a+.055)/1.055)**2.4 for a in col[:3]]+[1.]
        for j in range(3):attr.data[3*k+j].color=lin
    o=bpy.data.objects.new("FEM von Mises",m);bpy.context.collection.objects.link(o);obs.append(o)
    mat=bpy.data.materials.new("MPa face colors");mat.use_nodes=True;n=mat.node_tree.nodes;links=mat.node_tree.links;n.clear();outnode=n.new("ShaderNodeOutputMaterial");vc=n.new("ShaderNodeVertexColor");vc.layer_name="stress";em=n.new("ShaderNodeEmission");em.inputs["Strength"].default_value=1;links.new(vc.outputs["Color"],em.inputs["Color"]);links.new(em.outputs[0],outnode.inputs["Surface"]);o.data.materials.append(mat)
    camera_direction=Vector((-1.35,-1.5,1.22) if name=="petroleum_elbow" else (1.4,-1.8,1.65) if name=="manufacturing_fixture" else (-1.35,-1.5,1.15))
    bpy.ops.object.camera_add(location=center+camera_direction*span);cam=bpy.context.object;aim(cam,center);cam.data.type="ORTHO";cam.data.ortho_scale=span*(1.38 if name=="petroleum_elbow" else 1.26);scene.camera=cam
    for key,dr,factor in [("Key",(-.4,-1.4,2.2),1.),("Fill",(1.4,1.2,1.2),.6),("Rim",(-1.5,.8,1.5),.4)]:
        bpy.ops.object.light_add(type="AREA",location=center+Vector(dr)*span);l=bpy.context.object;l.name=key;l.data.energy=(span/.16)**2*factor;l.data.shape="DISK";l.data.size=span;aim(l,center)
    for j,ob in enumerate(obs):
        for k,o in enumerate(obs):o.hide_render=k!=j
        scene.render.filepath=str(out/f"{name}_{idx}_{j}.png");bpy.ops.render.render(write_still=True)
