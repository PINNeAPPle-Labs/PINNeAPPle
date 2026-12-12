#!/usr/bin/env bash
set -euo pipefail
cd "${1:-artifacts/cfd}"
surfaceCheck constant/triSurface/drone.stl > log.surfaceCheck
blockMesh > log.blockMesh
snappyHexMesh -overwrite > log.snappyHexMesh
checkMesh -allTopology -allGeometry > log.checkMesh
grep -q 'Mesh OK' log.checkMesh
simpleFoam > log.simpleFoam
foamToVTK > log.foamToVTK
