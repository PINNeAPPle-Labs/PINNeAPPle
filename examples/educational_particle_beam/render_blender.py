"""Visual metaphor only: Blender scene from actual numerical trajectories."""
import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector

out=Path(sys.argv[sys.argv.index("--")+1])
data=json.loads((out/"scene_input.json").read_text())
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
scene=bpy.context.scene
scene.render.engine="CYCLES"
scene.cycles.samples=32
scene.cycles.use_denoising=False
scene.render.resolution_x=1400
scene.render.resolution_y=850
scene.render.resolution_percentage=100
scene.world.color=(.025,.032,.05)
scene.view_settings.view_transform="AgX"

def mat(name,c,metal=0.,rough=.4,emit=0.):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    bs=m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value=(*c,1)
    bs.inputs["Metallic"].default_value=metal
    bs.inputs["Roughness"].default_value=rough
    bs.inputs["Emission Color"].default_value=(*c,1)
    bs.inputs["Emission Strength"].default_value=emit
    return m

steel=mat("Conceptual chamber metal",(.15,.22,.32),.7,.28)
dark=mat("Backdrop",(.018,.027,.045),.18,.43)
gridmat=mat("Reference grid",(.045,.08,.12),.2,.35)
marker=mat("Last sample",(.95,.62,.1),.15,.3,1.4)
colors=[(.05,.65,1),(.05,.85,.8),(.25,1,.66),(.85,.9,.22),(.98,.6,.15),(.95,.3,.12),(.9,.15,.5),(.55,.2,.95),(.2,.45,1.)]

def curve(name,pts,material,r):
    cu=bpy.data.curves.new(name,"CURVE")
    cu.dimensions="3D"
    cu.bevel_depth=r
    cu.bevel_resolution=3
    spline=cu.splines.new("POLY")
    spline.points.add(len(pts)-1)
    for p,v in zip(spline.points,pts): p.co=(*v,1.)
    ob=bpy.data.objects.new(name,cu)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    return ob

# Uniform scaling and permutation preserve all trajectory geometry.
scale=8.
def transform(v): return (v[2]*scale,v[0]*scale,v[1]*scale)
for i,c in enumerate(colors):
    pts=[transform(sample[i]) for sample in data["trajectories"]]
    curve(f"Test electron {i+1:02d} - computed trajectory",pts,mat("Trajectory %02d"%i,c,.1,.3,1.7),.018)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=.055,location=pts[-1])
    bpy.context.object.name=f"Final numerical sample {i+1:02d}"
    bpy.context.object.data.materials.append(marker)
# Decorative hoops: no engineering dimensions or field generation.
maxx=transform(data["trajectories"][-1][0])[0]
r=1.65
for i in range(5):
    x=maxx*i/4
    pts=[(x,r*math.cos(2*math.pi*k/96),r*math.sin(2*math.pi*k/96)) for k in range(97)]
    curve("Decorative chamber guide",pts,steel,.045)
for theta in (math.pi*.42,math.pi*1.42):
    curve("Decorative chamber rail",[(0,r*math.cos(theta),r*math.sin(theta)),(maxx,r*math.cos(theta),r*math.sin(theta))],steel,.04)
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-1.92))
plane=bpy.context.object
plane.data.materials.append(dark)
for j in range(-8,12):
    curve("Display grid",[(j,-7,-1.9),(j,7,-1.9)],gridmat,.006)
for j in range(-8,9):
    curve("Display grid",[(-8,j,-1.9),(12,j,-1.9)],gridmat,.006)
def aim(ob,target): ob.rotation_euler=(Vector(target)-ob.location).to_track_quat("-Z","Y").to_euler()
target=(maxx/2,0,0)
bpy.ops.object.camera_add(location=(maxx*.84,-12,6.5))
cam=bpy.context.object
aim(cam,target)
cam.data.type="ORTHO"
cam.data.ortho_scale=maxx+4.5
scene.camera=cam
for name,loc,power,size,color in (("Key",(maxx*.6,-5,8),1800,6,(.65,.8,1.)),("Rim",(maxx*.3,5,4),2200,5,(.25,.55,1.)),("Fill",(-2,-3,3),700,4,(1.,.65,.35))):
    bpy.ops.object.light_add(type="AREA",location=loc)
    l=bpy.context.object
    l.name=name
    l.data.energy=power
    l.data.shape="DISK"
    l.data.size=size
    l.data.color=color
    aim(l,target)
scene.render.image_settings.file_format="PNG"
scene.render.filepath=str(out/"scene_render.png")
bpy.ops.wm.save_as_mainfile(filepath=str(out/"educational_beam.blend"),compress=True)
bpy.ops.render.render(write_still=True)
