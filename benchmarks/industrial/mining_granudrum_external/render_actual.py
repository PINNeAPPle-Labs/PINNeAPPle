"""Render only actual saved DEM particles; drum ring indicates the modeled civil laboratory boundary."""
import sys, math, pathlib
import bpy
import numpy as np
from mathutils import Vector
args = sys.argv[sys.argv.index("--")+1:]
src=pathlib.Path(args[0]);out=pathlib.Path(args[1])
data=np.load(src)
pos=data["positions"][-1]*1000.0; speed=np.linalg.norm(data["velocities"][-1],axis=1)
assert pos.shape==(500,3) and np.isfinite(pos).all() and np.isfinite(speed).all()
r=float(data["radius"])*1000.; t=float(data["times"][-1])
bpy.ops.object.select_all(action="SELECT");bpy.ops.object.delete(use_global=False)
scene=bpy.context.scene
scene.render.engine="CYCLES";scene.cycles.samples=32;scene.cycles.use_denoising=False
scene.render.resolution_x=1100;scene.render.resolution_y=800;scene.render.resolution_percentage=100
scene.world.color=(0.035,0.04,0.05)
def material(name,color,metal=.3,rough=.35):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
    p=m.node_tree.nodes.get("Principled BSDF");p.inputs["Base Color"].default_value=(*color,1)
    p.inputs["Metallic"].default_value=metal;p.inputs["Roughness"].default_value=rough
    return m
palette=[]
for k in range(16):
    q=k/15; palette.append(material(f"measured_speed_bin_{k}",(.03+.88*q*q,.27+.48*q,.76-.68*q),.22,.33))
vmax=max(float(speed.max()),1e-12)
# One mesh per speed material, shared across every displayed actual sphere of that bin.
meshes=[]
for k,m in enumerate(palette):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=r)
    o=bpy.context.object;o.data.materials.append(m);meshes.append(o.data)
    bpy.data.objects.remove(o,do_unlink=True)
for i,(p,v) in enumerate(zip(pos,speed)):
    ob=bpy.data.objects.new(f"native_particle_{i:04d}",meshes[min(15,int(16*v/vmax))]);scene.collection.objects.link(ob)
    ob.location=(float(p[0]),float(-p[2]),float(p[1]))
    ob["native_speed_m_s"]=float(v);ob["radius_mm"]=r
    for f in ob.data.polygons:f.use_smooth=True
# Exact standard nominal boundary (48 facets); open wire edges to keep actual particles visible.
ring_mat=material("modeled_drum_boundary",(.55,.67,.78),.65,.30)
def curve_ring(name,y):
    c=bpy.data.curves.new(name,"CURVE");c.dimensions="3D";c.bevel_depth=.35;c.bevel_resolution=2
    sp=c.splines.new("POLY");sp.points.add(47)
    for i,pt in enumerate(sp.points):
        a=2*math.pi*i/48;pt.co=(42*math.cos(a),y,42*math.sin(a),1)
    sp.use_cyclic_u=True;c.materials.append(ring_mat)
    obj=bpy.data.objects.new(name,c);scene.collection.objects.link(obj)
curve_ring("drum_front_nominal",-10);curve_ring("drum_rear_nominal",10)
for i in range(0,48,8):
    a=2*math.pi*i/48;c=bpy.data.curves.new(f"drum_axial_{i}","CURVE");c.dimensions="3D";c.bevel_depth=.22
    sp=c.splines.new("POLY");sp.points.add(1)
    for p,y in zip(sp.points,[-10,10]):p.co=(42*math.cos(a),y,42*math.sin(a),1)
    c.materials.append(ring_mat);ob=bpy.data.objects.new(c.name,c);scene.collection.objects.link(ob)
def aim(obj, target):
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()
bpy.ops.object.camera_add(location=(92,-203,84));cam=bpy.context.object;aim(cam,(0,0,0));cam.data.type="ORTHO";cam.data.ortho_scale=116;scene.camera=cam
for loc,energy,size in [((65,-95,100),650000,90),((-90,-25,35),400000,70),((0,65,80),450000,80)]:
    bpy.ops.object.light_add(type="AREA",location=loc);light=bpy.context.object;light.data.energy=energy;light.data.shape="DISK";light.data.size=size;aim(light,(0,0,0))
scene.view_settings.view_transform="AgX"
scene["experiment"]="Native PINNeAPPle DEM; nominal GranuDrum apparatus; external screening only."
scene["frame_time_s"]=t;scene["speed_min_m_s"]=float(speed.min());scene["speed_max_m_s"]=vmax
scene.render.filepath=str(out/"mining_granudrum_actual.png")
bpy.ops.wm.save_as_mainfile(filepath=str(out/"mining_granudrum_actual.blend"))
bpy.ops.render.render(write_still=True)
print("ACTUAL_FRAME",t,"PARTICLES",len(pos),"MAX_SPEED_M_S",vmax)
