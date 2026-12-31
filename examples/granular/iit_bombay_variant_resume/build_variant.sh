#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)
export PATH="$ROOT/lmp-env/bin:$PATH" LD_LIBRARY_PATH="$ROOT/lmp-env/lib" UCX_TLS=self
H=$(lmp-env/bin/python -c 'import pathlib,lammps; print(pathlib.Path(lammps.__file__).parent / "include/lammps")')
L=$(dirname "$(dirname "$H")")
mpicxx -O2 -std=c++17 -fPIC -shared -Wall -Wextra -I"$H" -Ivariant_plugin variant_plugin/top_return_reflect.cpp -L"$L" -llammps -Wl,-rpath,"$L" -o variant_plugin/topreturnplugin.so
sha256sum variant_plugin/top_return_reflect.cpp variant_plugin/topreturnplugin.so
