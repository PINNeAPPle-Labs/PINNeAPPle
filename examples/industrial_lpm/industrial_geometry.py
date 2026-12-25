"""Parametric conforming industrial meshes in SI; no numerical field synthesis.

Vertices/cells are solver domains. Surface export is a face extraction of
those cells, not display CAD. New variants stay separate from legacy campaigns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEX_FACES=((0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))
HEX_TETS=((0,1,2,6),(0,2,3,6),(0,3,7,6),(0,7,4,6),(0,4,5,6),(0,5,1,6))


@dataclass(frozen=True)
class HexGeometry:
    nodes: np.ndarray
    cells: np.ndarray
    surface_faces: np.ndarray
    surface_owner: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    surface_triangles: np.ndarray
    volumes: np.ndarray

    def export(self, path):
        """Save actual closed faceted mesh and extracted native surface (NPZ+OBJ)."""
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path/"geometry.npz",vertices_m=self.nodes,hex_cells=self.cells,
                            surface_quad_faces=self.surface_faces,surface_triangles=self.surface_triangles,
                            surface_owner=self.surface_owner,points_m=self.points,normals=self.normals,
                            cell_volumes_m3=self.volumes)
        with (path/"surface.obj").open("w",encoding="ascii") as f:
            f.write("# Extracted domain boundary, undeformed metres; no interpolation\n")
            for p in self.nodes:f.write("v "+" ".join(format(v,".16g") for v in p)+"\n")
            for tri in self.surface_triangles:f.write("f "+" ".join(str(i+1) for i in tri)+"\n")


def validate_hex(nodes,cells):
    """Check oriented tetra decomposition, conforming face incidence and boundary winding."""
    x=np.asarray(nodes,dtype=float);c=np.asarray(cells,dtype=np.int64)
    if x.ndim!=2 or x.shape[1]!=3 or c.ndim!=2 or c.shape[1]!=8 or not len(c) or not np.isfinite(x).all():
        raise ValueError("finite 3-D hexahedral mesh required")
    if c.min()<0 or c.max()>=len(x) or len(np.unique(x,axis=0))!=len(x):
        raise ValueError("mesh has invalid indices or duplicate coordinate nodes")
    if any(len(set(row))!=8 for row in c.tolist()):raise ValueError("degenerate hexahedron")
    tet=c[:,np.asarray(HEX_TETS)]
    v=x[tet];signed=np.linalg.det(v[:,:,1:]-v[:,:,:1])/6
    if np.any(signed<=0):raise ValueError("inverted or zero-volume tetra in hex decomposition")
    owners={}
    for i,row in enumerate(c):
        for loc in HEX_FACES:
            face=tuple(row[list(loc)]);owners.setdefault(tuple(sorted(face)),[]).append((face,i))
    if any(len(e)>2 for e in owners.values()):raise ValueError("nonmanifold volume surface")
    adj=[set() for _ in c]
    for uses in owners.values():
        if len(uses)==2:
            i,j=uses[0][1],uses[1][1];adj[i].add(j);adj[j].add(i)
    seen={0};todo=[0]
    while todo:
        a=todo.pop()
        for b in adj[a]-seen:seen.add(b);todo.append(b)
    if len(seen)!=len(c):raise ValueError("disconnected volume mesh")
    faces=[];own=[];pts=[];norm=[];tris=[]
    for uses in owners.values():
        if len(uses)!=1:continue
        face,owner=uses[0];q=x[list(face)];mid=q.mean(0)
        n=np.cross(q[1]-q[0],q[2]-q[0])+np.cross(q[2]-q[0],q[3]-q[0]);m=np.linalg.norm(n)
        if m<=0:raise ValueError("degenerate boundary face")
        n/=m
        if n@(mid-x[c[owner]].mean(0))<0:
            face=(face[0],face[3],face[2],face[1]);n=-n
        faces.append(face);own.append(owner);pts.append(mid);norm.append(n)
        tris.extend((face[:3],(face[0],face[2],face[3])))
    edges={}
    for tri in tris:
        for a,b in zip(tri,(*tri[1:],tri[0]),strict=True):
            key=tuple(sorted((a,b)));edges.setdefault(key,[]).append((a,b))
    if any(len(a)!=2 or a[0]!=a[1][::-1] for a in edges.values()):raise ValueError("surface is not closed and oriented")
    return HexGeometry(x,c,np.asarray(faces),np.asarray(own),np.asarray(pts),np.asarray(norm),np.asarray(tris),signed.sum(1))


def revolve_profile(z, inner, outer, *, sectors=32, radial=3):
    """Sweep positive annular profile with a periodic conforming hexahedral mesh."""
    z=np.asarray(z,dtype=float);r0=np.asarray(inner,dtype=float);r1=np.asarray(outer,dtype=float)
    if z.ndim!=1 or len(z)<2 or r0.shape!=z.shape or r1.shape!=z.shape or not np.all(np.diff(z)>0) or not np.all((r0>0)&(r1>r0)):
        raise ValueError("increasing stations with positive inner/outer profile radii required")
    if not isinstance(sectors,int) or sectors<8 or not isinstance(radial,int) or radial<1:raise ValueError("invalid sweep resolution")
    theta=np.arange(sectors)*2*np.pi/sectors
    r=r0[:,None]+(r1-r0)[:,None]*np.linspace(0,1,radial+1)
    grid=np.empty((len(z),radial+1,sectors,3));grid[...,0]=r[...,None]*np.cos(theta);grid[...,1]=r[...,None]*np.sin(theta);grid[...,2]=z[:,None,None]
    ids=np.arange(grid.size//3).reshape(grid.shape[:-1]);cells=[]
    for k in range(len(z)-1):
        for j in range(radial):
            for i in range(sectors):
                n=(i+1)%sectors
                cells.append([ids[k,j,i],ids[k,j+1,i],ids[k,j+1,n],ids[k,j,n],ids[k+1,j,i],ids[k+1,j+1,i],ids[k+1,j+1,n],ids[k+1,j,n]])
    mesh=validate_hex(grid.reshape(-1,3),cells)
    face_ids=mesh.surface_faces
    labels=np.full(len(face_ids),"",dtype="U12")
    for name,tagged in (("inside",ids[:,0,:]),("outside",ids[:,-1,:]),("bottom",ids[0]),("top",ids[-1])):
        mask=np.isin(face_ids,tagged.ravel()).all(axis=1)
        if np.any(labels[mask]!=""):raise ValueError("overlapping sweep boundary tags")
        labels[mask]=name
    if np.any(labels==""):raise ValueError("unassigned sweep boundary faces")
    return mesh,labels


def furnace_lining(g,*,sectors=32,radial=8):
    """Full faceted solid refractory shell: hearth, bosh, belly, stack, throat."""
    R=g["hearth_radius_m"];H=g["height_m"];t=g["lining_thickness_m"]
    levels=np.array([0,.18,.34,.45,.84,1.])*H
    radii=R*np.array([1,1,g["belly_ratio"],g["belly_ratio"],g["throat_ratio"],g["throat_ratio"]])
    z=np.concatenate([np.linspace(a,b,5,endpoint=False) for a,b in zip(levels[:-1],levels[1:],strict=True)]+[levels[-1:]])
    inner=np.interp(z,levels,radii)
    return revolve_profile(z,inner,inner+t,sectors=sectors,radial=radial)


def drill_tool_joint(g,*,sectors=32,radial=3):
    """Unthreaded tapered tool-joint upset transition at both pipe ends; actual bore."""
    L=g["length_m"];r=g["outer_radius_m"];b=g["inner_radius_m"];upset=g["upset_ratio"]
    z=np.array([0,.08,.16,.24,.40,.60,.76,.84,.92,1.])*L
    ro=r*np.array([upset,upset,1.0,1.0,1,1,1,1,upset,upset])
    return revolve_profile(z,np.full_like(z,b),ro,sectors=sectors,radial=radial)


def reservoir_geometry(g,*,shape=(12,8,5)):
    """Conforming corner-point geology with dipping undulating layer interfaces."""
    nx,ny,nz=shape;L=g["length_m"];W=g["width_m"];H=g["thickness_m"]
    u=np.linspace(0,1,nx+1);v=np.linspace(0,1,ny+1)
    X,Y=np.meshgrid(u,v,indexing="ij")
    top=g["dip_m"]*(X-.5)+g["dome_relief_m"]*(1-np.cos(2*np.pi*X)*np.cos(np.pi*Y))*.5
    thickness=H*(1+.12*np.sin(np.pi*X)*np.cos(2*np.pi*Y))
    fractions=np.array([0,.14,.32,.52,.74,1.])
    if nz!=5:raise ValueError("declared stratigraphic family has five layers")
    z=top[...,None]+thickness[...,None]*fractions
    grid=np.stack((np.broadcast_to(L*X[...,None],z.shape),np.broadcast_to(W*Y[...,None],z.shape),z),axis=-1)
    ids=np.arange(grid.size//3).reshape(grid.shape[:-1]);cells=[]
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cells.append([ids[i,j,k],ids[i+1,j,k],ids[i+1,j+1,k],ids[i,j+1,k],ids[i,j,k+1],ids[i+1,j,k+1],ids[i+1,j+1,k+1],ids[i,j+1,k+1]])
    return validate_hex(grid.reshape(-1,3),cells),grid


def curved_stiffened_panel(g):
    """Curved civilian plating bay with three integrated thickened stiffener bands."""
    L=g["length_m"];H=g["height_m"];R=g["curvature_radius_m"];t=g["plate_thickness_m"];h=g["rib_height_m"]
    ux=np.unique(np.r_[np.linspace(0,1,17),*[np.array([c-.05,c-.025,c+.025,c+.05]) for c in (.25,.5,.75)]])
    v=np.linspace(0,1,13);w=np.linspace(0,1,3)
    angle=(ux-.5)*L/R
    ridge=np.maximum.reduce([np.clip((.05-abs(ux-c))/.025,0,1) for c in (.25,.5,.75)])
    thickness=t+h*ridge
    offsets=-thickness[:,None]*(1-w[None,:])
    grid=np.empty((len(ux),len(v),len(w),3));grid[...,0]=((R-offsets)*np.sin(angle[:,None]))[:,None,:]
    grid[...,1]=H*v[None,:,None];grid[...,2]=(R-(R-offsets)*np.cos(angle[:,None]))[:,None,:]
    ids=np.arange(grid.size//3).reshape(grid.shape[:-1]);cells=[]
    for i in range(len(ux)-1):
        for j in range(len(v)-1):
            for k in range(len(w)-1):cells.append([ids[i,j,k],ids[i+1,j,k],ids[i+1,j+1,k],ids[i,j+1,k],ids[i,j,k+1],ids[i+1,j,k+1],ids[i+1,j+1,k+1],ids[i,j+1,k+1]])
    m=validate_hex(grid.reshape(-1,3),cells)
    wet=np.isin(m.surface_faces,ids[:,:,-1].ravel()).all(axis=1)
    perimeter=np.unique(np.r_[ids[0].ravel(),ids[-1].ravel(),ids[:,0,:].ravel(),ids[:,-1,:].ravel()])
    return m,wet,perimeter


def tapered_crash_box(g,*,axial=20,side=4,radial=2):
    """Conforming thin-walled tapered rectangular civil crash-box component.

    Actual hollow bore with thicker end section and narrower middle, no
    fictitious crush folds. The reference case specifies its impact constraints.
    """
    L=g["length_m"];W=g["width_m"];H=g["depth_m"];t=g["wall_thickness_m"];narrow=g["waist_ratio"]
    if min(L,W,H,t)<=0 or not .5<narrow<1 or min(W,H)*narrow<=2*t:
        raise ValueError("invalid hollow crash-box section")
    a=np.linspace(-.5,.5,side,endpoint=False)
    ring=np.vstack((np.c_[a,np.full_like(a,-.5)],np.c_[np.full_like(a,.5),a],
                    np.c_[-a,np.full_like(a,.5)],np.c_[np.full_like(a,-.5),-a]))
    x=np.linspace(0,L,axial+1)
    scale=np.interp(x/L,[0,.15,.35,.65,.85,1],[1,1,narrow,narrow,1,1])
    w=scale*W;h=scale*H;nr=radial;nt=len(ring)
    grid=np.empty((len(x),nr+1,nt,3));grid[...,0]=x[:,None,None]
    d=np.linspace(2*t,0,nr+1)
    grid[...,1]=(w[:,None]-d[None,:])[...,None]*ring[:,0]
    grid[...,2]=(h[:,None]-d[None,:])[...,None]*ring[:,1]
    ids=np.arange(grid.size//3).reshape(grid.shape[:-1]);cells=[]
    for k in range(len(x)-1):
        for j in range(nr):
            for i in range(nt):
                n=(i+1)%nt
                cells.append([ids[k,j,i],ids[k,j+1,i],ids[k,j+1,n],ids[k,j,n],ids[k+1,j,i],ids[k+1,j+1,i],ids[k+1,j+1,n],ids[k+1,j,n]])
    return validate_hex(grid.reshape(-1,3),cells)


def profiled_material_coupon(g, *, axial_refinement=1, cross_refinement=1, uniform_control=False):
    """Rectangular dogbone material coupon, reduced gauge and tapered shoulders.

    Piecewise-linear shoulders and solid volume cells (no cosmetic fillet).
    Actual grip-end and gauge dimensions are specified.
    """
    L=g["length_m"];W=g["grip_width_m"];H=g["depth_m"];ratio=g["gauge_ratio"]
    if min(L,W,H)<=0 or not (.4<ratio<.9 or (uniform_control and ratio==1.)):
        raise ValueError("invalid coupon geometry")
    if not isinstance(axial_refinement,int) or not isinstance(cross_refinement,int) or not 1<=axial_refinement<=4 or not 1<=cross_refinement<=4:
        raise ValueError("invalid coupon resolution")
    x=L*np.unique(np.r_[np.linspace(0,1,25),.18,.32,.68,.82])
    if axial_refinement>1:
        x=np.r_[np.concatenate([np.linspace(a,b,axial_refinement,endpoint=False) for a,b in zip(x[:-1],x[1:],strict=True)]),x[-1]]
    width=W*np.interp(x/L,[0,.18,.32,.68,.82,1],[1,1,ratio,ratio,1,1])
    v=np.linspace(-.5,.5,4*cross_refinement+1)
    w=np.linspace(-.5,.5,2*cross_refinement+1)
    grid=np.empty((len(x),len(v),len(w),3));grid[...,0]=x[:,None,None]
    grid[...,1]=(width[:,None]*v[None,:])[...,None];grid[...,2]=H*w[None,None,:]
    ids=np.arange(grid.size//3).reshape(grid.shape[:-1]);cells=[]
    for i in range(len(x)-1):
        for j in range(len(v)-1):
            for k in range(len(w)-1):
                cells.append([ids[i,j,k],ids[i+1,j,k],ids[i+1,j+1,k],ids[i,j+1,k],ids[i,j,k+1],ids[i+1,j,k+1],ids[i+1,j+1,k+1],ids[i,j+1,k+1]])
    return validate_hex(grid.reshape(-1,3),cells)
