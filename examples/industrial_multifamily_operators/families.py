"""Civil industrial equipment mounting bracket family: genuine CAD + native P2 FEM.
Units mm, N, MPa. No contact or bolt preload: clamped washer patches and distributed
nominal lug bore traction. Research reference, not an industrial qualification.
"""
from pathlib import Path
import time,json,argparse,os
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import gmsh,cadquery as cq
from pinneapple_design.generative.ir import GeometrySpec
from pinneapple_design.generative.compile import compile_spec,export_build
from pinneapple_design.generative.gate import geometry_gate
from pinneapple_simulation.numerical_solvers.tet_fem import TetMesh,shape,dshape,_Bmat,_scatter

BOUNDS=np.array([[120,150],[90,115],[8,12],[10,16],[52,72],[22,34],[40,49],[1800,4500],[0.,.22]],float)
NAMES=['length_mm','width_mm','base_t_mm','web_t_mm','height_mm','boss_width_mm','boss_od_mm','force_N','lateral_ratio']

def translation(p,xyz):return {'op':'translate','part':p,'x':float(xyz[0]),'y':float(xyz[1]),'z':float(xyz[2])}
def rotation(p,axis,ang):return {'op':'rotate','part':p,'axis':axis,'angle':ang}
def box(center,extent):return translation({'op':'box','length':float(extent[0]),'width':float(extent[1]),'height':float(extent[2])},center)
def cylinder(center,d,h,along='z'):
    p={'op':'cylinder','diameter':float(d),'height':float(h)}
    if along=='y':p=rotation(p,'x',90.)
    return translation(p,center)
def prism_xz(points,t,center_y):return translation(rotation({'op':'prism','points':[[float(x),float(z)] for x,z in points],'height':float(t)},'x',90.),(0,center_y+t/2,0))
# y-z plane via rotation local x->y, local y->z, local z->x (cyclic)
def prism_yz(points,t,center_x):return translation(rotation(rotation({'op':'prism','points':[[float(y),float(z)] for y,z in points],'height':float(t)},'x',90.),'z',90.),(center_x-t/2,0,0))

def geometry(params):
    L,W,tb,tw,H,bw,OD,F,lr=map(float,params);x0=L*.12;z0=H;hole=18.;rd=OD/2;mount=11.
    parts=[box((0,0,tb/2),(L,W,tb)),prism_xz([(-L/2+10,tb-1),(x0+rd,tb-1),(x0+rd,z0),(x0-rd,z0),(-L/2+10,tb+8)],tw,0),cylinder((x0,bw/2,z0),OD,bw,'y')]
    # Rounded cylindrical bearing boss, plus two transverse buttressing ribs.
    for sign in (-1,1):
        points=[(sign*(tw/2-1),tb-1),(sign*(W/2-13),tb-1),(sign*(tw/2-1),z0-rd+7)]
        parts.append(prism_yz(points,max(5.,tw*.50),x0-10.))
    holes=[(x,y) for x in (-L/2+17,L/2-17) for y in (-W/2+15,W/2-15)]
    cuts=[cylinder((x,y,-1),mount,tb+2) for x,y in holes]+[cylinder((x0,bw/2+2,z0),hole,bw+4,'y')]
    spec={'part':{'op':'cut','parts':[{'op':'union','parts':parts},{'op':'union','parts':cuts}]},'constraints':['n_solids == 1']}
    return spec,{'lug_x':x0,'lug_z':z0,'lug_r':hole/2,'boss_width':bw,'mount_xy':holes,'mount_r':mount/2,'base_t':tb,'force_N':F,'lateral_ratio':lr}

def build(params,out):
    out.mkdir(parents=True,exist_ok=True);spec,meta=geometry(params);(out/'spec.json').write_text(json.dumps(spec,indent=2));s=GeometrySpec.from_dict(spec);b=compile_spec(s);g=geometry_gate(b,s);shape=next(iter(b.components.values())).shape
    if not g.approved or not shape.isValid() or len(shape.Solids())!=1:raise RuntimeError('CAD invalid or disconnected')
    vol=float(shape.Volume());cq.exporters.export(shape,str(out/'design.step'));cq.exporters.export(shape,str(out/'design.stl'),tolerance=.15,angularTolerance=.18)
    return meta,vol


FAMILY_BOUNDS={
 'mount':BOUNDS,
 'angle':np.array([[105,145],[90,115],[95,135],[8,13],[8,13],[5,9],[.55,.70],[1500,4200],[.02,.20]]),
 'flange':np.array([[115,150],[9,14],[45,75],[52,70],[22,30],[5,9],[8,12],[1800,4500],[.05,.25]])}
FAMILY_NAMES={
 'mount':NAMES,
 'angle':['length_mm','width_mm','height_mm','wall_t_mm','shelf_t_mm','rib_t_mm','shelf_height_ratio','force_N','lateral_ratio'],
 'flange':['base_od_mm','base_t_mm','neck_h_mm','neck_od_mm','bore_mm','rib_t_mm','top_t_mm','force_N','lateral_ratio']}

def cylx(center,d,h):return translation(rotation({'op':'cylinder','diameter':float(d),'height':float(h)},'y',90.),center)
def angle_geometry(params):
 L,W,H,tw,ts,tr,ratio,F,lr=map(float,params);h=H*ratio
 parts=[box((tw/2,0,H/2),(tw,W,H)),box((L/2,0,h+ts/2),(L,W,ts))]
 for y in (-W*.28,W*.28):parts.append(prism_xz([(tw-1,h-0.65*H*ratio),(L-12,h+1),(tw-1,h+1)],tr,y))
 holes=[(y,z) for y in (-W/2+15,W/2-15) for z in (H*.18,H*.84)]
 cuts=[cylx((-1,y,z),11.,tw+2) for y,z in holes]+[cylinder((L*.79,y,h-1),13.,ts+2) for y in (-W*.25,W*.25)]
 return {'part':{'op':'cut','parts':[{'op':'union','parts':parts},{'op':'union','parts':cuts}]},'constraints':['n_solids == 1']},{'family':'angle','mount_yz':holes,'mount_r':5.5,'shelf_top':h+ts,'length':L,'force_N':F,'lateral_ratio':lr}

def flange_geometry(params):
 D,tb,H,OD,ID,tr,tt,F,lr=map(float,params);top_z=tb+H+tt-2;pcd=D*.35
 parts=[cylinder((0,0,0),D,tb),cylinder((0,0,tb-1),OD,H+1),cylinder((0,0,tb+H-2),OD*1.18,tt)]
 for ang in (0.,90.,180.,270.):
  rib=prism_xz([(OD/2-1,tb-1),(D/2-12,tb-1),(OD/2-1,tb+H*.78)],tr,0)
  parts.append(rotation(rib,'z',ang))
 holes=[(pcd*np.cos(a),pcd*np.sin(a)) for a in np.pi/4+np.arange(4)*np.pi/2]
 cuts=[cylinder((x,y,-1),11.,tb+2) for x,y in holes]+[cylinder((0,0,-1),ID,top_z+2)]
 return {'part':{'op':'cut','parts':[{'op':'union','parts':parts},{'op':'union','parts':cuts}]},'constraints':['n_solids == 1']},{'family':'flange','mount_xy':holes,'mount_r':5.5,'top_z':top_z,'force_N':F,'lateral_ratio':lr}

def family_build(family,params,out):
 out.mkdir(parents=True,exist_ok=True)
 if family=='mount':spec,meta=geometry(params);meta['family']=family
 elif family=='angle':spec,meta=angle_geometry(params)
 elif family=='flange':spec,meta=flange_geometry(params)
 else:raise ValueError('unsupported family')
 (out/'spec.json').write_text(json.dumps(spec,indent=2));s=GeometrySpec.from_dict(spec);b=compile_spec(s);g=geometry_gate(b,s);shape=next(iter(b.components.values())).shape
 if not g.approved or not shape.isValid() or len(shape.Solids())!=1:raise RuntimeError('CAD invalid/disconnected')
 vol=float(shape.Volume());cq.exporters.export(shape,str(out/'design.step'));cq.exporters.export(shape,str(out/'design.stl'),tolerance=.15,angularTolerance=.18);return meta,vol

def family_run(family,params,out,size):
 t=time.monotonic();meta,vol=family_build(family,params,out);r,a=native_fem(out/'design.step',meta,size);r.update({'family':family,'params':dict(zip(FAMILY_NAMES[family],map(float,params))),'geometry_meta':meta,'cad_volume_mm3':vol,'relative_volume_error':abs(r['volume_mm3']-vol)/vol,'elapsed_s':time.monotonic()-t});(out/'report.json').write_text(json.dumps(r,indent=2));np.savez_compressed(out/'fields.npz',**a);return r

def native_fem(step,meta,size=7.,center=None,local_size=None,radius=8.):
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',1);gmsh.option.setString('Geometry.OCCTargetUnit','MM');gmsh.model.add('fixture');gmsh.model.occ.importShapes(str(step));gmsh.model.occ.synchronize();gmsh.option.setNumber('Mesh.CharacteristicLengthMin',size*.55);gmsh.option.setNumber('Mesh.CharacteristicLengthMax',size);gmsh.option.setNumber('Mesh.ElementOrder',2);gmsh.option.setNumber('Mesh.HighOrderOptimize',1 if os.environ.get('MESH_OPT')=='1' else 0);gmsh.option.setNumber('Mesh.Algorithm3D',1 if os.environ.get('MESH_OPT')=='1' else 10);
        if center is not None:
            f=gmsh.model.mesh.field.add('Ball');field=gmsh.model.mesh.field
            for key,val in zip(('XCenter','YCenter','ZCenter'),center):field.setNumber(f,key,float(val))
            for key,val in [('Radius',radius),('Thickness',radius),('VIn',local_size),('VOut',size)]:field.setNumber(f,key,val)
            field.setAsBackgroundMesh(f);gmsh.option.setNumber('Mesh.CharacteristicLengthMin',local_size*.7)
        gmsh.model.mesh.generate(3);gmsh.model.mesh.setOrder(2)
        tags,xyz,_=gmsh.model.mesh.getNodes();nodes=np.array(xyz).reshape(-1,3);et,_,en=gmsh.model.mesh.getElements(3);j=list(et).index(11);raw=np.array(en[j]).reshape(-1,10);idx=np.argsort(tags);conn=idx[np.searchsorted(np.array(tags)[idx],raw)];m=TetMesh(nodes,conn,2)
        if center is not None and len(nodes)>55000:raise RuntimeError("mesh exceeds 55000-node resource cap")
    finally:gmsh.finalize()
    # Exact conforming native PINNeAPPle P2 derivatives and sparse assembly.
    a,b=.5854101966249685,.1381966011250105;lam=np.array([np.roll([a,b,b,b],i) for i in range(4)]);der=dshape(2,lam);E=70000.;nu=.33;l=E*nu/((1+nu)*(1-2*nu));mu=E/(2*(1+nu));D=np.zeros((6,6));D[:3,:3]=l;D[np.arange(3),np.arange(3)]+=2*mu;D[3:,3:]=np.eye(3)*mu
    K=sp.csr_matrix((3*len(nodes),3*len(nodes)));volume=0.;dmin=np.inf
    for i in range(0,len(conn),600):
        ix=conn[i:i+600];X=nodes[ix];J=np.einsum('mbi,qbj->mqij',X,der,optimize=True);det=np.linalg.det(J);dmin=min(dmin,det.min());
        if np.any(det<=0):raise RuntimeError('inverted tetrahedra')
        G=np.einsum('qbj,mqji->mqbi',der,np.linalg.inv(J),optimize=True);B=_Bmat(G);DB=np.einsum('vw,mqwj->mqvj',D,B,optimize=True)*det[...,None,None]/24;Ke=np.einsum('mqvi,mqvj->mij',B,DB,optimize=True);dof=(ix[:,:,None]*3+np.arange(3)).reshape(len(ix),-1);K+=_scatter(dof,Ke,3*len(nodes));volume+=det.sum()/24
    ti,fi=m.boundary_faces();faces=m.face_nodes(ti,fi);tri=faces[:,[0,1,2]];X=nodes[faces];area=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)/2
    # Geometry-specific physical boundary masks selected on actual surfaces.
    family=meta.get('family','mount');fixed=np.zeros(len(nodes),bool)
    if family=='mount':
        for x,y in meta['mount_xy']:
            r=np.hypot(nodes[:,0]-x,nodes[:,1]-y);fixed|=(abs(nodes[:,2])<.03)&(r<meta['mount_r']+4.5)
        rr=np.hypot(X[:,:,0]-meta['lug_x'],X[:,:,2]-meta['lug_z']);sel=(np.max(abs(rr-meta['lug_r']),axis=1)<.22)&(X[:,:,2].mean(1)<meta['lug_z']-.1)
        R=np.array([0.,meta['force_N']*meta['lateral_ratio'],-meta['force_N']])
    elif family=='angle':
        for y,z in meta['mount_yz']:
            r=np.hypot(nodes[:,1]-y,nodes[:,2]-z);fixed|=(abs(nodes[:,0])<.03)&(r<meta['mount_r']+5.)
        # top surface near free end, distributed nominal shear/downward traction.
        sel=(np.max(abs(X[:,:,2]-meta['shelf_top']),axis=1)<.03)&(X[:,:,0].mean(1)>meta['length']*.69)
        R=np.array([meta['force_N']*meta['lateral_ratio'],0.,-meta['force_N']])
    elif family=='flange':
        for x,y in meta['mount_xy']:
            r=np.hypot(nodes[:,0]-x,nodes[:,1]-y);fixed|=(abs(nodes[:,2])<.03)&(r<meta['mount_r']+4.5)
        # upper annular face, lateral resultant + axial compression.
        sel=(np.max(abs(X[:,:,2]-meta['top_z']),axis=1)<.03)
        R=np.array([meta['force_N'],0.,-meta['force_N']*meta['lateral_ratio']])
    else:raise ValueError('unknown civil fixture topology')
    if fixed.sum()<12:raise RuntimeError('clamp region underresolved')
    if sel.sum()<6:raise RuntimeError('nominal loading surface underresolved')
    # P2 constant face traction: corner shape-function area integrals vanish; midside integrals A/3.
    w=np.zeros(len(nodes));np.add.at(w,faces[sel,3:].ravel(),np.repeat(area[sel]/3,3));w/=w.sum();force=(w[:,None]*R).ravel()
    fix=(np.flatnonzero(fixed)[:,None]*3+np.arange(3)).ravel();free=np.setdiff1d(np.arange(len(force)),fix);u=np.zeros(len(force));
    try:
        from pypardiso import spsolve as fastsolve
        u[free]=fastsolve(K[free][:,free].tocsr(),force[free])
    except ImportError:u[free]=spsolve(K[free][:,free].tocsc(),force[free]);
    res=K@u-force;err=np.linalg.norm(res[free])/max(np.linalg.norm(force[free]),1e-30);react=res.reshape(-1,3)[fixed].sum(0);balance=np.linalg.norm(react+R)/np.linalg.norm(R)
    if not np.isfinite(u).all() or err>1e-7 or balance>1e-7:raise RuntimeError('invalid static equilibrium')
    stress_acc=np.zeros((len(nodes),6));cnt=np.zeros(len(nodes));max_cell=0.;gauss_xyz=[];gauss_vm=[]
    for i in range(0,len(conn),600):
        ix=conn[i:i+600];XX=nodes[ix];J=np.einsum('mbi,qbj->mqij',XX,der,optimize=True);G=np.einsum('qbj,mqji->mqbi',der,np.linalg.inv(J),optimize=True);B=_Bmat(G);eps=np.einsum('mqvi,mi->mqv',B,u.reshape(-1,3)[ix].reshape(len(ix),-1));sig=np.einsum('vw,mqw->mqv',D,eps);vm=lambda s:np.sqrt(.5*((s[...,0]-s[...,1])**2+(s[...,1]-s[...,2])**2+(s[...,2]-s[...,0])**2)+3*(s[...,3:]**2).sum(-1));max_cell=max(max_cell,float(vm(sig).max()));gauss_xyz.append(np.einsum("qi,mij->mqj",shape(2,lam),XX).reshape(-1,3));gauss_vm.append(vm(sig).ravel());avg=sig.mean(1);np.add.at(stress_acc,ix.ravel(),np.repeat(avg,10,axis=0));np.add.at(cnt,ix.ravel(),1.)
    if np.any(cnt==0):raise RuntimeError('unused nodes')
    nodal=vm(stress_acc/cnt[:,None]);U=u.reshape(-1,3);tri=np.concatenate([faces[:,[0,3,5]],faces[:,[3,1,4]],faces[:,[5,4,2]],faces[:,[3,4,5]]]);report={'nodes':len(nodes),'tet10':len(conn),'mesh_size_mm':size,'mesh_strategy':'optimized Delaunay' if os.environ.get('MESH_OPT')=='1' else 'HXT unoptimized high-order','volume_mm3':float(volume),'min_jacobian':float(dmin),'clamped_nodes':int(fixed.sum()),'loaded_faces':int(sel.sum()),'force_N':R.tolist(),'reaction_N':react.tolist(),'relative_free_residual':float(err),'force_balance_relative':float(balance),'peak_nodal_von_mises_mpa':float(nodal.max()),'peak_gauss_von_mises_mpa':max_cell,'peak_displacement_mm':float(np.linalg.norm(U,axis=1).max()),'load_weighted_displacement_mm':(w@U).tolist()}
    return report,{'nodes':nodes,'elements':conn,'triangles':tri,'von_mises':nodal,'displacement':U,'fixed':fixed,'loaded':w>0,'load_weights':w,'reaction':res.reshape(-1,3),'gauss_xyz':np.concatenate(gauss_xyz),'gauss_vm':np.concatenate(gauss_vm)}

def run(params,out,size):
    t=time.monotonic();meta,vol=build(params,out);r,arrays=native_fem(out/'design.step',meta,size);r.update({'params':dict(zip(NAMES,map(float,params))),'geometry_meta':meta,'cad_volume_mm3':vol,'relative_volume_error':abs(r['volume_mm3']-vol)/vol,'elapsed_s':time.monotonic()-t});(out/'report.json').write_text(json.dumps(r,indent=2));np.savez_compressed(out/'fields.npz',**arrays);return r

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',choices=list(FAMILY_BOUNDS),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=float,default=7.);p.add_argument('--params',nargs=9,type=float);a=p.parse_args();print(json.dumps(family_run(a.family,FAMILY_BOUNDS[a.family].mean(1) if a.params is None else a.params,a.out,a.size),indent=2))
