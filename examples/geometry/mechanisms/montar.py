import bpy as b,os,math
from mathutils import Vector
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
s.render.engine='CYCLES';s.cycles.samples=12;s.cycles.use_denoising=False
s.render.resolution_x=1500;s.render.resolution_y=1740;s.render.resolution_percentage=100
s.world=b.data.worlds.new('studio');s.world.color=(.032,.043,.062)
for i in range(6):
 b.ops.object.select_all(action='DESELECT')
 b.ops.import_scene.gltf(filepath=os.path.abspath(('Gen' if i<3 else 'Raptor')+str(i%3+1)+'_corte.glb'))
 nome=('Gen' if i<3 else 'Raptor')+str(i%3+1)
 root=b.data.collections.new(nome);s.collection.children.link(root)
 groups={}
 for o in list(b.context.selected_objects):
  key=o.name.split('_')[0]
  if key not in groups:
   groups[key]=b.data.collections.new(nome+' '+key);root.children.link(groups[key])
  for col in list(o.users_collection):col.objects.unlink(o)
  groups[key].objects.link(o)
  if not o.parent:
   o.location+=Vector(((i%3-1)*1.23,0,2.1 if i<3 else 0));o.rotation_euler.z=-.09 if i<3 else -.13
  if o.type=='MESH':
   if "tube" in o.name or "joint" in o.name or "panel" in o.name:
    for p in o.data.polygons:p.use_smooth=True
def aim(o):o.rotation_euler=(Vector((0,0,2))-o.location).to_track_quat('-Z','Y').to_euler()
b.ops.object.camera_add(location=(0,-10,1.91));s.camera=b.context.object;s.camera.rotation_euler=(math.pi/2,0,0);s.camera.data.type='ORTHO';s.camera.data.ortho_scale=4.44
for xyz,w,size in [((-4,-4,5),550,3),((4,-2,3),300,2),((1,2,5),800,3),((-2,1,1),200,2)]:
 b.ops.object.light_add(type='AREA',location=xyz);o=b.context.object;o.data.energy=w*.52;o.data.shape='DISK';o.data.size=size;aim(o)
s.render.filepath=os.path.abspath('corte.png')
b.ops.wm.save_as_mainfile(filepath=os.path.abspath("Mecanismos.blend"),compress=True)
b.ops.render.render(write_still=True)
