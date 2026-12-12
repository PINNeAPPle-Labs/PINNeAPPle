#!/usr/bin/env bash
set -euo pipefail
case_dir="$1"; mode="$2"; shift 2
python "$(dirname "$0")/rotating.py" "$case_dir" --mode "$mode" --rpm "$@"
cd "$case_dir"
checkMesh -allTopology -allGeometry > log.checkMesh
grep -q 'Mesh OK' log.checkMesh
if [[ "$mode" == mrf ]]; then simpleFoam > log.simpleFoam; else pimpleFoam > log.pimpleFoam; fi
foamToVTK > log.foamToVTK
