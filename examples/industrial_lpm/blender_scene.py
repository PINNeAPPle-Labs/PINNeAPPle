"""Run inside Blender 4.x: exact archived native sample positions and mesh edges."""
import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector, Euler
args=sys.argv[sys.argv.index("--")+1:]
scene_path,outdir=args[0],Path(args[1]);outdir.mkdir(parents=True,exist_ok=True)
D=json.loads(Path(scene_path).read_text())
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
scene=bpy.context.scene
scene.render.engine='BLENDER_WORKBENCH'
scene.display.shading.light='STUDIO'
scene.display.shading.studio_light='paint.sl'
scene.display.shading.color_type='MATERIAL'
scene.display.shading.show_shadows=True
scene.display.shading.show_cavity=True
scene.display.shading.cavity_type='BOTH'
scene.display.shading.show_specular_highlight=True
scene.display.shading.background_type='WORLD'
world=scene.world or bpy.data.worlds.new("Studio background");scene.world=world;world.color=(0.035,0.045,0.06)
scene.render.resolution_x=1800;scene.render.resolution_y=980;scene.render.resolution_percentage=100
scene.display.render_aa='16'
scene.render.image_settings.file_format='PNG'
scene.render.film_transparent=False
scene.view_settings.view_transform='Standard'
def mat(name,rgb):
 m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1);return m
# Source colors use identical scales for native/prediction and a symmetric signed-error scale.
palette_n=[mat('Field_%02d'%i,c) for i,c in enumerate(D['palette_field'])]
palette_e=[mat('Error_%02d'%i,c) for i,c in enumerate(D['palette_error'])]
meshmat=mat('Archived native mesh edges',(.20,.26,.34))
surfacemat=mat('Archived surface sample positions',(.32,.43,.52))
textmat=mat('Text',(.88,.92,.96))
accent=mat('VeriPhysics reject',(.90,.28,.24))
# Rigid camera-facing isometric rotation; same for all three panels.
R=Euler((math.radians(22),math.radians(-16),math.radians(-24)),'XYZ').to_matrix()
query=[Vector(v) for v in D['query']];surface=[Vector(v) for v in D['surface']];edges=D['edges']
pts=query+surface+[Vector(v) for e in edges for v in e]
mn=Vector(tuple(min(p[i] for p in pts) for i in range(3)));mx=Vector(tuple(max(p[i] for p in pts) for i in range(3)))
center=(mn+mx)/2
raw=[R@(p-center) for p in pts];rx=max(p.x for p in raw)-min(p.x for p in raw);rz=max(p.z for p in raw)-min(p.z for p in raw)
scale=min(2.25/max(rx,1e-12),3.9/max(rz,1e-12))
# Fit a radius to actual sample spacing without inventing topology.
qbase=[scale*(R@(p-center)) for p in query]
radius=max(.012,min(.055,D['point_radius_fraction']*max(rx,rz)*scale))
# Unit ico sphere template, then one material-indexed mesh per panel for actual nodal/cell-center glyphs.
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1)
tmp=bpy.context.object
sv=[v.co.copy() for v in tmp.data.vertices];sf=[tuple(poly.vertices) for poly in tmp.data.polygons]
bpy.data.objects.remove(tmp,do_unlink=True)
def cloud(name, points, radii, palette, inds):
    verts=[];faces=[];mids=[]
    for pos,rad,mi in zip(points,radii,inds):
        off=len(verts);verts.extend([tuple(pos+rad*v) for v in sv]);faces.extend([tuple(off+i for i in f) for f in sf]);mids.extend([mi]*len(sf))
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);scene.collection.objects.link(obj)
    for m in palette:mesh.materials.append(m)
    for poly,mi in zip(mesh.polygons,mids):poly.material_index=mi;poly.use_smooth=True
    return obj
def wires(name,line_segments,shift):
    if not line_segments:return
    curve=bpy.data.curves.new(name,'CURVE');curve.dimensions='3D';curve.resolution_u=1;curve.bevel_depth=.004;curve.bevel_resolution=1
    for e in line_segments:
        sp=curve.splines.new('POLY');sp.points.add(1)
        for pt,v in zip(sp.points,e):
            w=scale*(R@(Vector(v)-center))+shift;pt.co=(*w,1)
    obj=bpy.data.objects.new(name,curve);scene.collection.objects.link(obj);obj.data.materials.append(meshmat)
def txt(name,body,pos,size,material=textmat):
    c=bpy.data.curves.new(name,'FONT');c.body=body;c.size=size;c.align_x='CENTER';c.align_y='CENTER'
    o=bpy.data.objects.new(name,c);scene.collection.objects.link(o);o.rotation_euler=(math.pi/2,0,0);o.location=pos;o.data.materials.append(material)
field=D['fields'][D['default_field']]
for i,(name,vals,lim,pal) in enumerate([('NATIVE SOLVER',field['native'],field['scale'],palette_n),('LPM SURROGATE',field['prediction'],field['scale'],palette_n),('SIGNED ERROR',field['error'],field['error_scale'],palette_e)]):
    shift=Vector(((i-1)*3.1,0,-.05))
    q=[p+shift for p in qbase]
    idx=[max(0,min(len(pal)-1,int(round((v-lim[0])/(lim[1]-lim[0])*(len(pal)-1))))) for v in vals]
    wires(name+' | archived mesh',edges,shift)
    if not edges:
        # Actual archived surface samples only; not reconstructed mesh.
        p=[scale*(R@(s-center))+shift for s in surface]
        cloud(name+' | geometry samples',p,[radius*.32]*len(p),[surfacemat],[0]*len(p))
    cloud(name+' | exact samples',q,[radius]*len(q),pal,idx)
    txt(name,name,(shift.x,-.85,2.25),.22)
    txt(name+' range',f'{lim[0]:.4g} … {lim[1]:.4g} {field["unit"]}',(shift.x,-.85,-2.25),.14)
    # 24 color chips explicitly correspond to the same displayed numeric scale.
    for j in range(24):
        bpy.ops.mesh.primitive_cube_add(size=1,location=(shift.x-1.05+(j+.5)*2.1/24,-.85,-2.04))
        o=bpy.context.object;o.name=f'{name} scale {j}';o.scale=(2.1/24,.08,.1);o.data.materials.append(pal[round(j*(len(pal)-1)/23)])
txt('Title',D['case'].replace('_',' ').title()+' | '+field['name']+' ['+field['unit']+']',(0,-.85,2.78),.25)
representation = "Native mesh edges" if edges else "Point samples only"
txt("Footer",f"{D['label']} · {len(query)} exact native samples · VeriPhysics: {D['verdict']} · {representation}",(0,-.85,-2.58),.13,accent)
bpy.ops.object.camera_add(location=(0,-18,.05),rotation=(math.pi/2,0,0))
cam=bpy.context.object;cam.data.type='ORTHO';cam.data.ortho_scale=11.4;scene.camera=cam
scene.render.filepath=str(outdir/'blender.png')
# Save the actual editable scene; no external dependencies or generated physics.
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(outdir/'scene.blend'),compress=True)
bpy.ops.render.render(write_still=True)
print('BLENDER_SCENE_OK',outdir)
