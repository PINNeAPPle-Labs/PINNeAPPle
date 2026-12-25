# Civil particle-process demonstrations

This is an independently runnable, restricted subset of the original particle-method demos. It includes only the ordinary water-column release and ideal-sphere receiving-bin examples from the original `process_demos.py` (source revision `509aab3e464814e12b2dd4e41be6fe2fcebab13f`, blob `2214d5787a6b72814b593e1b524033e30d836f8f`); formatting changes do not change simulation logic. No mixed runner or mixed result assets are included.

Run `PYTHONPATH=src python examples/civil_particle_processes/process_demos.py --out OUT`.
The script generates JSON diagnostics, NPZ snapshots and a PNG of actual results. It uses existing native numerical solver implementations, without changing them.

Replay on main `490880b18b956a6bbb6e01c34acca2a8fd404b32`: 30 water particles and 12 ideal beads, both finite, water contained; water density 745.535–1079.060 kg/m³ indicates the coarse WCSPH approximation. The bead run samples contacts; no measured industrial bulk-solid behavior is inferred. The one integration regression checks actual output integrity and elementary qualitative behavior. These are illustrative numerical demos, not independent physical validation, convergence studies, certified design data, or trained models.
