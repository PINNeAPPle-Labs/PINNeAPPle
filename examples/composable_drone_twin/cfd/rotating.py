"""OpenFOAM v2312 rotating-case configuration for a PREMESHED assembly.
Requires four disjoint rotor cellZones and named blade patches. AMI additionally
requires independently meshed, paired cyclicAMI interfaces. No automatic AMI
topology generation is claimed.
"""
import argparse, math, re
from pathlib import Path
CENTERS=[(.23,.23,.04),(-.23,.23,.04),(-.23,-.23,.04),(.23,-.23,.04)]
def vec(x):return '('+' '.join(str(v) for v in x)+')'
def put(root,name,body):
    p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text('FoamFile {version 2.0; format ascii; class dictionary; object '+p.name+';}\n'+body+'\n')
def configure(root,mode,rpm):
    root=Path(root)
    if len(rpm)!=4 or any(not math.isfinite(x) or x<=0 for x in rpm):raise ValueError("four positive RPM magnitudes required")
    mesh=root/'constant/polyMesh'
    zones=(mesh/'cellZones').read_text()
    boundary=(mesh/'boundary').read_text()
    for i in range(4):
        for name,src in [(f'rotor{i}',zones),(f'blade{i}',boundary)]:
            if not re.search(r'\b'+name+r'\s*\{',src):raise ValueError('Missing mesh entity '+name)
        if mode=='ami':
            for side in ('inner','outer'):
                name=f'ami{i}_{side}'
                m=re.search(r'\b'+name+r'\s*\{([^}]+)\}',boundary)
                other=f'ami{i}_'+('outer' if side=='inner' else 'inner')
                if not m or not re.search(r'type\s+cyclicAMI\s*;',m[1]) or not re.search(r'neighbourPatch\s+'+other+r'\s*;',m[1]):raise ValueError('Invalid AMI pair '+name)
    w=[r*math.pi/30*(-1 if i%2 else 1) for i,r in enumerate(rpm)]
    mrf=[];motion=[];forces=[]
    for i,(c,o) in enumerate(zip(CENTERS,w)):
        mrf.append(f'rotor{i} {{ cellZone rotor{i}; active yes; nonRotatingPatches (); origin {vec(c)}; axis (0 0 1); omega {o}; }}')
        motion.append(f'rotor{i} {{ motionSolver solidBody; cellZone rotor{i}; solidBodyMotionFunction rotatingMotion; rotatingMotionCoeffs {{ origin {vec(c)}; axis (0 0 1); omega {o}; }} }}')
        forces.append(f'loads{i} {{ type forces; libs (forces); patches (blade{i}); rho rhoInf; rhoInf 1.225; CofR {vec(c)}; writeControl timeStep; writeInterval 1; }}')
    put(root,'constant/MRFProperties','\n'.join(mrf) if mode=='mrf' else '')
    put(root,'constant/dynamicMeshDict','dynamicFvMesh staticFvMesh;' if mode=='mrf' else 'dynamicFvMesh dynamicMotionSolverListFvMesh; motionSolverLibs (fvMotionSolvers); solvers (\n'+'\n'.join(motion)+'\n);')
    dt=min(1e-4,math.radians(1)/max(map(abs,w)))
    end=20*2*math.pi/min(map(abs,w))
    solver='simpleFoam' if mode=='mrf' else 'pimpleFoam'
    put(root,'system/controlDict',f'application {solver}; startFrom startTime; startTime 0; stopAt endTime; endTime {2000 if mode=="mrf" else end}; deltaT {1 if mode=="mrf" else dt}; writeControl timeStep; writeInterval {100 if mode=="mrf" else 20}; adjustTimeStep {"no" if mode=="mrf" else "yes"}; maxCo 0.5; maxDeltaT {dt}; functions {{'+ '\n'.join(forces)+'}')
    # Fields and turbulence dictionaries belong to the supplied mesh case.
    # AMI blade U must be movingWallVelocity; MRF blade U noSlip.
    for name in ['0/U','0/p','0/k','0/omega','0/nut','system/fvSchemes','system/fvSolution','constant/turbulenceProperties','constant/transportProperties']:
        if not (root/name).is_file():raise FileNotFoundError(root/name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',type=Path);p.add_argument('--mode',choices=['mrf','ami'],required=True);p.add_argument('--rpm',nargs=4,type=float,required=True);a=p.parse_args();configure(a.case,a.mode,a.rpm)
