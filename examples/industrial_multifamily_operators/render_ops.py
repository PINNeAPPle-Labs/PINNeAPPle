"""Actual native FEM, DeepONet, FNO prediction and error on real civil CAD surfaces."""
from pathlib import Path
import sys,json,bpy,numpy as np
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:];root=Path(args[0]);cycle=args[1];name=root.name;predpath=Path('predictions') if cycle=='cycle1' else Path('cycle2_predictions');d=np.load(root/'fields.npz');nodes=d['nodes'];faces=d['triangles'];true=d['von_mises'];
if cycle=='cycle1':
 a=np.load(predpath/('full_deeponet_'+name+'.npz'))['predicted_mpa'];b=np.load(predpath/('full_fno_'+name+'.npz'))['predicted_mpa'];best=b;label='fno_error'
else:
 a=np.load(predpath/('deeponet_'+name+'.npz'))['predicted_mpa'];b=np.load(predpath/('fno_'+name+'.npz'))['predicted_mpa'];r=json.load(open('cycle2_report.json'));best=a if r['models']['deeponet']['best_validation_relative_l2']<=r['models']['fno']['best_validation_relative_l2'] else b;label='selected_error'
limit=float(max(true.max(),a.max(),b.max()));err=np.abs(true-best);palette=np.array([[.035,.015,.20],[.09,.17,.72],[.02,.65,.72],[.27,.77,.38],[.98,.82,.08],[.97,.12,.04]]);epal=np.array([[.02,.025,.09],[.25,.10,.42],[.80,.18,.28],[1,.68,.12],[1,.98,.72]])
center=(nodes.max(0)+nodes.min(0))/2;scale=max(np.ptp(nodes,axis=0));bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=12;scene.cycles.device='CPU';scene.cycles.use_denoising=False;scene.render.threads_mode='FIXED';scene.render.threads=1;scene.render.resolution_x=580;scene.render.resolution_y=480;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.world.color=(.045,.06,.08);scene.view_settings.view_transform='AgX'
def matte(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;s=m.node_tree.nodes.get('Principled BSDF');s.inputs['Base Color'].default_value=(*color,1);s.inputs['Metallic'].default_value=.23;s.inputs['Roughness'].default_value=.36;return m
bpy.ops.wm.stl_import(filepath=str(root/'design.stl'));cad=bpy.context.object;cad.name='Actual civil CAD tessellation';
for v in cad.data.vertices:v.co=Vector((np.array(v.co)-center)/scale)
cad.data.materials.append(matte('Aluminum',(.48,.58,.66)))
def field(name,values,mx,pal):
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(((nodes-center)/scale).tolist(),[],faces.tolist());mesh.update();ob=bpy.data.objects.new(name,mesh);scene.collection.objects.link(ob);cl=mesh.color_attributes.new(name='scalar',type='FLOAT_COLOR',domain='POINT');
 for i,val in enumerate(values):
  q=float(np.clip(val/max(mx,1e-12),0,1))*(len(pal)-1);k=min(int(q),len(pal)-2);t=q-k;cl.data[i].color=tuple(((1-t)*pal[k]+t*pal[k+1]).tolist())+(1.,)
 m=bpy.data.materials.new(name);m.use_nodes=True;attrs=m.node_tree.nodes.new('ShaderNodeVertexColor');attrs.layer_name='scalar';m.node_tree.links.new(attrs.outputs['Color'],m.node_tree.nodes.get('Principled BSDF').inputs['Base Color']);m.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.42;mesh.materials.append(m);return ob
objs=[cad,field('P2 FEM stress MPa',true,limit,palette),field('DeepONet stress MPa',a,limit,palette),field('FNO stress MPa',b,limit,palette),field('Absolute error MPa',err,float(err.max()),epal)];labels=['cad','fem','deeponet','fno',label]
def aim(obj,target=(0,0,0)):obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=(1.6,-2.2,1.55));cam=bpy.context.object;aim(cam);cam.data.type='ORTHO';cam.data.ortho_scale=1.78;scene.camera=cam
for pos,p,size in [((2,-3,4),380,3),((-3,-1,3),220,3),((1,3,3),320,3)]:
 bpy.ops.object.light_add(type='AREA',location=pos);o=bpy.context.object;o.data.energy=p;o.data.shape='DISK';o.data.size=size;aim(o)
for ob,label in zip(objs,labels):
 for v in objs:v.hide_render=v!=ob
 scene.render.filepath=str(root/(cycle+'_'+label+'.png'));bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=str(root/(cycle+'_operators.blend')))
