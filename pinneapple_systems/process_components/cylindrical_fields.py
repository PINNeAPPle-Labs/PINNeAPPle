"""Revolve cell-centered axisymmetric fields into a conforming wedge/hex mesh."""
from math import pi

import numpy as np


def revolve_field(radial_edges, axial_edges, field, regions, sectors=24):
    r,z,t=np.asarray(radial_edges,float),np.asarray(axial_edges,float),np.asarray(field,float)
    if r.ndim!=1 or z.ndim!=1 or min(len(r),len(z))<2 or t.shape!=(len(r)-1,len(z)-1):
        raise ValueError("Invalid grid")
    if not np.all(np.isfinite(np.r_[r,z,t.ravel()])) or r[0]!=0 or np.any(np.diff(r)<=0) or np.any(np.diff(z)<=0):
        raise ValueError("Invalid coordinates")
    if not isinstance(sectors,int) or not 3<=sectors<=128 or len(regions)!=len(r)-1:
        raise ValueError("Invalid sectors or regions")
    if t.size*sectors>300000:
        raise ValueError("Mesh exceeds work limit")
    points=[]
    ids={}
    for k,zz in enumerate(z):
        ids[0,k,0]=len(points)
        points.append((0.,0.,zz))
        for i,rr in enumerate(r[1:],1):
            for j in range(sectors):
                angle=2*pi*j/sectors
                ids[i,k,j]=len(points)
                points.append((rr*np.cos(angle),rr*np.sin(angle),zz))
    def node(i,k,j):
        return ids[i,k,j%sectors if i else 0]
    cells=[]
    types=[]
    values=[]
    labels=[]
    for i in range(len(r)-1):
        for k in range(len(z)-1):
            for j in range(sectors):
                if i==0:
                    cell=[node(0,k,0),node(1,k,j),node(1,k,j+1),
                          node(0,k+1,0),node(1,k+1,j),node(1,k+1,j+1)]
                    typ=13
                else:
                    cell=[node(i,k,j),node(i+1,k,j),node(i+1,k,j+1),node(i,k,j+1),
                          node(i,k+1,j),node(i+1,k+1,j),node(i+1,k+1,j+1),node(i,k+1,j+1)]
                    typ=12
                cells.append(cell)
                types.append(typ)
                values.append(float(t[i,k]))
                labels.append(int(regions[i]))
    return dict(points=points,cells=cells,types=types,temperature=values,region=labels)


def legacy_vtk(mesh):
    lines=["# vtk DataFile Version 3.0","Axisymmetric field reconstruction","ASCII","DATASET UNSTRUCTURED_GRID",
           f"POINTS {len(mesh['points'])} double"]
    lines.extend(" ".join(map(str,p)) for p in mesh["points"])
    cells=mesh["cells"]
    lines.append(f"CELLS {len(cells)} {sum(len(c)+1 for c in cells)}")
    lines.extend(str(len(c))+" "+" ".join(map(str,c)) for c in cells)
    lines.append(f"CELL_TYPES {len(cells)}")
    lines.extend(map(str,mesh["types"]))
    lines.extend([f"CELL_DATA {len(cells)}","SCALARS temperature_c double 1","LOOKUP_TABLE default"])
    lines.extend(map(str,mesh["temperature"]))
    lines.extend(["SCALARS region int 1","LOOKUP_TABLE default"])
    lines.extend(map(str,mesh["region"]))
    return "\n".join(lines)+"\n"
