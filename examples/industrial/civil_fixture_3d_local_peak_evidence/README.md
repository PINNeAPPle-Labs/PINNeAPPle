# Civil fixture local stress mesh evidence
Nine actual local mesh fields, physical-probe results, same-CAD geometry and reference mesh, and reproduction code. These research-only results preserve unresolved peak classification. See manifest for SHA256, and the Core `civil_fixture_3d` research catalog for trained models and main dataset. Historical raw/residual prediction fields included in the model asset directory. No optical-instrument or unrelated geometry in this archive.

Reproduction: unpack the three trusted `frozen_geometry_and_probes.zip` archives into separate input directories (each contains `design.step`, `report.json`, `baseline/fields.npz`, `baseline/report.json`). Install PINNeAPPle and optional native FEM dependencies Gmsh, CadQuery, SciPy/PyPardiso. Run from this example directory:

```sh
python run_local.py --mount /path/to/mount --angle /path/to/angle --flange /path/to/flange --out /path/to/new_results
cd /path/to/new_results
python /path/to/example/evaluate_common_probes.py
```

The nine fields supplied here are original executed evidence; the script path parameters were adapted for portable replay only, not an additional solver run.
