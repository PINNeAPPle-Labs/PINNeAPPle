"""Render the actual CAD and native/predicted field on the same real tetra surface."""
from pathlib import Path
import sys,math,os
import bpy,numpy as np
from mathutils import Vector
root=Path(sys.argv[sys.argv.index('--')+1]);d=np.load(root/'fields.npz');nodes=d['nodes'];faces=d['triangles'];true=d['von_mises'];pred=d['predicted'] if 'predicted' in d.files else None
center=(nodes.max(0)+nodes.min(0))/2;scale=max(np.ptp(nodes,axis=0));bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=12 if os.environ.get('FIXTURE_RENDER_FAST') else 16;scene.cycles.device='CPU';scene.cycles.use_denoising=False;scene.render.threads_mode='FIXED';scene.render.threads=1;scene.render.resolution_x=580 if os.environ.get('FIXTURE_RENDER_FAST') else 720;scene.render.resolution_y=480 if os.environ.get('FIXTURE_RENDER_FAST') else 600;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.world.color=(.045,.06,.08);scene.view_settings.view_transform='AgX'
def matte(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;s=m.node_tree.nodes.get('Principled BSDF');s.inputs['Base Color'].default_value=(*color,1);s.inputs['Metallic'].default_value=.23;s.inputs['Roughness'].default_value=.36;return m
bpy.ops.wm.stl_import(filepath=str(root/'design.stl'));cad=bpy.context.object;cad.name='Actual fixture B-Rep tessellation';
for v in cad.data.vertices:v.co=Vector((np.array(v.co)-center)/scale)
cad.data.materials.append(matte('Machined aluminum',(.48,.58,.66)))
# True and predicted fields share an identical fixed scale per case. Absolute errors have their own scale.
limit=float(max(true.max(),pred.max() if pred is not None else 0));palette=np.array([[.035,.015,.20],[.09,.17,.72],[.02,.65,.72],[.27,.77,.38],[.98,.82,.08],[.97,.12,.04]])
err_palette=np.array([[.02,.025,.09],[.25,.10,.42],[.80,.18,.28],[1,.68,.12],[1,.98,.72]])
def mesh_field(name,values,vmax,pal):
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(((nodes-center)/scale).tolist(),[],faces.tolist());mesh.update();ob=bpy.data.objects.new(name,mesh);scene.collection.objects.link(ob);cl=mesh.color_attributes.new(name='scalar',type='FLOAT_COLOR',domain='POINT');
 for i,val in enumerate(values):
  q=float(np.clip(val/max(vmax,1e-12),0,1))*(len(pal)-1);k=min(int(q),len(pal)-2);f=q-k;cl.data[i].color=tuple(((1-f)*pal[k]+f*pal[k+1]).tolist())+(1.,)
 m=bpy.data.materials.new(name);m.use_nodes=True;attrs=m.node_tree.nodes.new('ShaderNodeVertexColor');attrs.layer_name='scalar';m.node_tree.links.new(attrs.outputs['Color'],m.node_tree.nodes.get('Principled BSDF').inputs['Base Color']);m.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.42;mesh.materials.append(m);return ob
field=mesh_field('P2 FEM averaged stress MPa',true,limit,palette);objs=[cad,field];labels=['cad','fem']
if pred is not None:
 error=np.abs(true-pred);guess=mesh_field('Held-out surrogate prediction MPa',pred,limit,palette);e=mesh_field('Absolute error MPa',error,float(error.max()),err_palette);objs.extend([guess,e]);labels.extend(['pred','error'])
def aim(obj,target=(0,0,0)):obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=(1.6,-2.2,1.55));cam=bpy.context.object;aim(cam);cam.data.type='ORTHO';cam.data.ortho_scale=1.48;scene.camera=cam
for pos,p,size in [((2,-3,4),380,3),((-3,-1,3),220,3),((1,3,3),320,3)]:
 bpy.ops.object.light_add(type='AREA',location=pos);o=bpy.context.object;o.data.energy=p;o.data.shape='DISK';o.data.size=size;aim(o)
for ob,label in zip(objs,labels):
 for v in objs:v.hide_render=v!=ob
 scene.render.filepath=str(root/f'{label}.png');bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'fixture_fields.blend'))
# export actual native FE field with original tessellation and colors
bpy.ops.object.select_all(action='DESELECT');field.select_set(True);bpy.context.view_layer.objects.active=field;bpy.ops.export_scene.gltf(filepath=str(root/'fixture_fem.glb'),export_format='GLB',use_selection=True)
