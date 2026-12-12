"""Generate a stationary full-assembly external-flow OpenFOAM v2312 case.
Not rotating CFD: MRF/sliding mesh and mesh convergence are separate gates.
Requires a watertight assembled STL in metres supplied by the operator.
"""
import argparse, shutil
from pathlib import Path
def header(cls,obj):return f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"
def main():
    p=argparse.ArgumentParser();p.add_argument("stl",type=Path);p.add_argument("--case",type=Path,default=Path("artifacts/cfd"));a=p.parse_args()
    if not a.stl.is_file():raise FileNotFoundError(a.stl)
    root=a.case
    def put(path,cls,body):
        f=root/path;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(header(cls,f.name)+body+"\n")
    (root/"constant/triSurface").mkdir(parents=True,exist_ok=True);shutil.copyfile(a.stl,root/"constant/triSurface/drone.stl")
    put("system/blockMeshDict","dictionary", """convertToMeters 1;
vertices ((-2 -2 -2)(4 -2 -2)(4 2 -2)(-2 2 -2)(-2 -2 2)(4 -2 2)(4 2 2)(-2 2 2));
blocks (hex (0 1 2 3 4 5 6 7) (60 40 40) simpleGrading (1 1 1));
edges ();
boundary (inlet {type patch; faces ((0 4 7 3));} outlet {type patch; faces ((1 2 6 5));} farfield {type symmetryPlane; faces ((0 1 5 4)(3 7 6 2)(0 3 2 1)(4 5 6 7));});
mergePatchPairs ();""".replace("type symmetryPlane","type symmetry"))
    put("system/snappyHexMeshDict","dictionary", """castellatedMesh true; snap true; addLayers false;
geometry {drone.stl {type triSurfaceMesh; name drone;}}
castellatedMeshControls {maxLocalCells 2000000; maxGlobalCells 8000000; minRefinementCells 0; nCellsBetweenLevels 3; features (); refinementSurfaces {drone {level (4 5); patchInfo {type wall;}}} resolveFeatureAngle 30; refinementRegions {}; locationInMesh (2 0 0); allowFreeStandingZoneFaces true;}
snapControls {nSmoothPatch 5; tolerance 2; nSolveIter 50; nRelaxIter 5;}
addLayersControls {}
meshQualityControls {maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.02; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;}
mergeTolerance 1e-6;""")
    put("system/controlDict","dictionary","application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1000; deltaT 1; writeControl timeStep; writeInterval 100;")
    put("system/fvSchemes","dictionary","ddtSchemes {default steadyState;} gradSchemes {default Gauss linear;} divSchemes {default none; div(phi,U) bounded Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear;} laplacianSchemes {default Gauss linear corrected;} interpolationSchemes {default linear;} snGradSchemes {default corrected;}")
    put("system/fvSolution","dictionary","solvers {p {solver GAMG; tolerance 1e-7; relTol 0.05;} U {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1;}} SIMPLE {nNonOrthogonalCorrectors 2; residualControl {p 1e-5; U 1e-6;}} relaxationFactors {fields {p 0.3;} equations {U 0.7;}}")
    put("constant/transportProperties","dictionary","transportModel Newtonian; nu [0 2 -1 0 0 0 0] 1.5e-5;")
    put("constant/turbulenceProperties","dictionary","simulationType laminar;")
    put("0/U","volVectorField","dimensions [0 1 -1 0 0 0 0]; internalField uniform (5 0 0); boundaryField {inlet {type fixedValue; value uniform (5 0 0);} outlet {type zeroGradient;} farfield {type symmetry;} drone {type noSlip;}}")
    put("0/p","volScalarField","dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField {inlet {type zeroGradient;} outlet {type fixedValue; value uniform 0;} farfield {type symmetry;} drone {type zeroGradient;}}")
if __name__=="__main__":main()
