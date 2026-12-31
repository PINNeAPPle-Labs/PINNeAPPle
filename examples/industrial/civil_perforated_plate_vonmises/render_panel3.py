import bpy,json,math
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parent;out=root/"panel3";sc=json.loads((out/"scales.json").read_text())
def aim(obj,center):obj.rotation_euler=(Vector(center)-obj.location).to_track_quat("-Z","Y").to_euler()
for case in sc["cases"]:
    d=json.loads((out/f"mesh_{case:03d}.json").read_text());verts=d["nodes"];faces=d["triangles"];L,W,T=d["params"][:3]
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene
    scene.render.engine="CYCLES";scene.cycles.samples=12;scene.cycles.use_denoising=False;scene.render.threads_mode="FIXED";scene.render.threads=1
    scene.render.resolution_x=520;scene.render.resolution_y=380;scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG"
    scene.world=bpy.data.worlds.new("Deep navy");scene.world.use_nodes=True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value=(0.005,0.009,0.017,1);scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.9
    scene.view_settings.view_transform="Standard";scene.view_settings.look="None"
    objects=[]
    idx=0
    for name in ("CAD surface","Native FEM","MLP surrogate","Absolute error"):
        if idx==0:
            m=bpy.data.meshes.new(name);m.from_pydata(verts,[],faces);m.update()
        else:
            xyz=[];tri=[]
            for j,f in enumerate(faces):tri.append([3*j,3*j+1,3*j+2]);xyz.extend([verts[k] for k in f])
            m=bpy.data.meshes.new(name);m.from_pydata(xyz,[],tri);m.update()
            attr=m.color_attributes.new(name="stress",type="FLOAT_COLOR",domain="CORNER")
            for k,col in enumerate(d["colors"][idx-1]):
                lin=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in col[:3]]+[1.]
                for j in range(3):attr.data[3*k+j].color=lin
        ob=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(ob)
        mat=bpy.data.materials.new(name);mat.use_nodes=True;n=mat.node_tree.nodes;links=mat.node_tree.links;n.clear();o=n.new("ShaderNodeOutputMaterial")
        if idx==0:
            bs=n.new("ShaderNodeBsdfPrincipled");bs.inputs["Base Color"].default_value=(.34,.38,.43,1);bs.inputs["Roughness"].default_value=.37;bs.inputs["Metallic"].default_value=.15
            links.new(bs.outputs[0],o.inputs["Surface"])
        else:
            vc=n.new("ShaderNodeVertexColor");vc.layer_name="stress";e=n.new("ShaderNodeEmission");e.inputs["Strength"].default_value=1.;links.new(vc.outputs["Color"],e.inputs["Color"]);links.new(e.outputs[0],o.inputs["Surface"])
        ob.data.materials.append(mat);objects.append(ob);idx+=1
    bpy.ops.object.camera_add(location=(L*.95,-W*1.6,L*1.7));cam=bpy.context.object;aim(cam,(L*.5,W*.5,T*.5));cam.data.type="ORTHO";cam.data.ortho_scale=L*1.26;scene.camera=cam
    for name,loc,power,size in [("Key",(L*.1,-W*.6,L*1.9),1.0,.18),("Fill",(L*1.4,W*1.4,L*.9),.6,.15),("Back",(-L*.3,W*.7,L*1.4),.3,.12)]:
        bpy.ops.object.light_add(type="AREA",location=loc);o=bpy.context.object;o.name=name;o.data.energy=power;o.data.shape="DISK";o.data.size=size;aim(o,(L*.5,W*.5,T*.5))
    for j,ob in enumerate(objects):
        for k,o in enumerate(objects):o.hide_render=k!=j
        scene.render.filepath=str(out/f"case_{case:03d}_{j}.png");bpy.ops.render.render(write_still=True)
