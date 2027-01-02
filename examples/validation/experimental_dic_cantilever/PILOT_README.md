# Manufacturing limited research pilot: independent DIC replay

This is a **limited research screening PASS** (21/21 frozen numerical and experimental discrepancy gates), **not certification, industrial deployment qualification, or a general manufacturing solver approval**. Existing 2022 DIC comparison was known; the new protocol was frozen at `4f9913b1368757ea8a6c50163842823686a7c2d6` before nine fresh replay solves. It is not blind preregistration.

Source: Loh et al., Electronics 11(18), 2826 (2022), DOI [10.3390/electronics11182826](https://doi.org/10.3390/electronics11182826), CC BY 4.0, Table 4. Static tip DIC observations are compared with independent modal-derived Young's modulus inputs from the same specimens; no fit to static target. Geometry/load are from the cited study and existing benchmark. This is one geometry, three material specimens; no repeat-level observations or measurement uncertainty were available. No claims of measured spatial field or stress validation.

| Material | experimental static tip mm | fresh native P2 FEM mm | signed difference |
|--|--:|--:|--:|
| Steel |14.162|13.267549|−6.316%|
| Aluminum |37.214|38.783408|+4.217%|
| Brass |30.251|28.672508|−5.218%|

Mean absolute relative error 5.25036%; mean absolute displacement error 1.34745 mm. Finest-pair max relative tip change 0.02178%; max free residual 1.34235e-8, force balance 1.08302e-7, moment balance 5.00701e-8, work balance 5.45033e-5, quadrature energy 5.44089e-5. Nine actual solves: 4,608, 6,912, 20,736 tets × three materials. Exact unmodified source files from Core b0ec0a401955824f86c70a0f0ae68a35db3b9376, dependency-light namespace imports in Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. This execution did not prove the Studio worker or full public package import. No new external solver execution or synthetic substitute.

The archived raw evidence ZIP contains three finest native arrays, full numerical results, the frozen protocol, generated steel exterior mesh, native displacement GLB and true Blender 4.3.2 PNG, and scripts. Archive SHA-256: `f70b1dd3c98faf7d47b9dae792a07133f13141ad2d324fca21a10677d327230d`; file size 154730248 bytes. Raw archive retained in authorized private workspace/library, not posted publicly. The render uses 11,714 exterior P2 nodes and 23,424 triangles, actual displacement at scale 1×, downward displacement in mm and physical scale bar; it represents computed field only.

Reproduction from this example directory (with exact Core source on PYTHONPATH and usual dependencies):
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot_replay.py results
python pilot_prepare_visual.py
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python pilot_render_blender.py
python pilot_annotate.py
PINNEAPPLE_CORE_SRC=/path/to/PINNeAPPle/src python pilot_check.py
```

`pilot_records/` contains compact actual measured/predicted rows, numerical checks and source/artifact hash receipts. No raw data or image copied from the paper. Fixed boundary/contact and static linear assumptions remain, especially for aluminum deflection ~6.5% span. No operational recommendation or arbitrary input geometry claim.
