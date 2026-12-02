"""Conformal O-grid mesh for concentric three-region CHT.

OpenFOAM blockMesh dictionary only; splitMeshRegions and solver setup remain separate.
"""
from math import cos, isfinite, pi, sin


def concentric_block_mesh(radii, length, axial_cells=80, quadrant_cells=8, radial_cells=(8,4,8)):
    ri, ro, rs = map(float,radii)
    if not all(map(isfinite,(ri,ro,rs,length))) or not 0<ri<ro<rs or length<=0:
        raise ValueError("Invalid geometry")
    if len(radial_cells)!=3 or any(type(n) is not int or not 1<=n<=64 for n in radial_cells):
        raise ValueError("Invalid radial resolution")
    if type(axial_cells) is not int or not 4<=axial_cells<=200 or type(quadrant_cells) is not int or not 2<=quadrant_cells<=32:
        raise ValueError("Invalid resolution")
    vertices=[]
    for z in (0,length):
        for radius in (ri*.45,ri,ro,rs):
            for i in range(4):
                a=pi/4+i*pi/2
                vertices.append((radius*cos(a),radius*sin(a),z))
    blocks=[]
    def block(face,zone,nx,ny):
        blocks.append((face+[v+16 for v in face],zone,nx,ny))
    block([0,1,2,3],"hot",quadrant_cells,quadrant_cells)
    for layer,zone in enumerate(("hot","wall","cold")):
        for i in range(4):
            j=(i+1)%4
            block([4*layer+i,4*(layer+1)+i,4*(layer+1)+j,4*layer+j],zone,radial_cells[layer],quadrant_cells)
    patches={k:[] for k in ("hotInlet","hotOutlet","coldInlet","coldOutlet","solidEnds","outerWall")}
    for face,zone,_,_ in blocks:
        bottom=face[:4][::-1]
        top=face[4:]
        if zone=="hot":
            patches["hotInlet"].append(bottom)
            patches["hotOutlet"].append(top)
        elif zone=="cold":
            patches["coldOutlet"].append(bottom)
            patches["coldInlet"].append(top)
        else:
            patches["solidEnds"].extend((bottom,top))
    for i in range(4):
        j=(i+1)%4
        patches["outerWall"].append([12+i,12+j,28+j,28+i])
    def vec(v): return "("+" ".join(format(x,".16g") for x in v)+")"
    lines=["FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }","convertToMeters 1;","vertices ("]
    lines.extend(vec(v) for v in vertices)
    lines.extend([");","blocks ("])
    for face,zone,nx,ny in blocks:
        lines.append("hex "+vec(face)+f" {zone} ({nx} {ny} {axial_cells}) simpleGrading (1 1 1)")
    lines.extend([");","edges ("])
    for offset,z in ((0,0),(16,length)):
        for layer,radius in enumerate((ri,ro,rs),1):
            for i in range(4):
                a=pi/2+i*pi/2
                lines.append(f"arc {offset+4*layer+i} {offset+4*layer+(i+1)%4} "+vec((radius*cos(a),radius*sin(a),z)))
    lines.extend([");","boundary ("])
    for name,faces in patches.items():
        kind="wall" if name in ("solidEnds","outerWall") else "patch"
        lines.append(f"{name} {{ type {kind}; faces (")
        lines.extend(vec(face) for face in faces)
        lines.append("); }")
    lines.extend([");","mergePatchPairs ();"])
    return {"blockMeshDict":"\n".join(lines)+"\n","cell_count":sum(nx*ny*axial_cells for _,_,nx,ny in blocks),"zones":["hot","wall","cold"],"status":"mesh_dictionary_generated","qualification":"not_qualified"}
