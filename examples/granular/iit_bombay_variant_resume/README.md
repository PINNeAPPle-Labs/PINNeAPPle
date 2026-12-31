# IIT Bombay 25 mm granular hopper — paused alternative-boundary sensitivity
**Research only; REVIEW / no steady-state experimental result.** Follow-up to [#4179](https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/4179) and [continuation issue #4206](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/4206). Experimental dataset research [#4205](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/4205).

The user stopped the calculation after the 1,189,000 logged timestep. The last complete recoverable **native LAMMPS 1,175,000 checkpoint** is supplied as research simulation state (data, not code). 14,000 subsequently logged steps are not recoverable. 120,000 grains, mass 1.0228007182455716 kg, 0.6756 s of the fresh 2 s transient warmup; 1,103,667 warmup and 500,000 measurement steps remain. No measurement has run. 56 logged specular reflections, 12,447 sampled downward wraps and no sampled reverse; no particle loss; strict geometry guards remained active. The native restart and a zero-step independent setup probe matched all ten per-grain fields exactly.

Reference: Yogi & Khakhar, JFM 1027 A14, [DOI 10.1017/jfm.2025.11066](https://doi.org/10.1017/jfm.2025.11066), §3, p. A14-10. The article describes periodic y with particles exiting the bottom fed back to the top, but no reverse crossing mechanism. Original run halted deterministically because an upward grain wrapped from top into the narrow outlet outside the wedge. The new ideal, specular **particle center-plane** top-return reflection is explicitly a boundary sensitivity alternative not described in the article. Material properties, friction, gravity, contact history, dt, geometry and normal downward native recycle remained unchanged. External reflection impulse is logged; instantaneous translational KE difference is zero, but global dynamics and stationarity are not certified. The 0.229 kg/s value at 25 mm is an author calibration reference, not an independent validation. No retuning.

## Reassemble the native checkpoint data
The 14 binary parts in `checkpoint_parts/` are contiguous slices of one gzip stream, not executables or software. Per-part SHA-256 and Git blob SHA1, and whole compressed/decompressed SHA-256, appear in `checkpoint-manifest.json`. Compressed bytes: 20,608,629. Native restart SHA-256: `b26927c64ecc28e722969ef0437cddb428cc3f4f90531e1088275e53a7fc4567`. These parts are reproducible research outputs, not model binaries or a portable application. Use only on a verified matching LAMMPS runtime.

## Installation and no-advance verification
Tested Linux x86_64 / Python 3.12, LAMMPS 22 Jul 2025 update 4, MPICH 5.0.3. Install the PINNeAPPle code from #4179 (or a version with its module) and pinned optional packages in this folder. This optional external-solver workflow needs an independently supplied **separately licensed GPL LAMMPS plug-in** named `top/return/reflect`. Native plugin source/header/binary are not committed to this Apache-2.0 repository; the checkpoint and independent Python wrappers are not linked software. The maintainer's separately licensed recovery archive contains exact source and GPL license. Copy only the external plugin's source and official ABI header into `variant_plugin/` locally, review its GPL license, and compile its matching ABI with `build_variant.sh`. Do not distribute its binary in this repository. Do not replace it with a generic cap, suppress native guards, or claim exact article reproduction.

```bash
python3 -m venv lmp-env
lmp-env/bin/pip install -r requirements-recovery.txt
# Ensure installed PINNeAPPle includes pinneapple_simulation.granular.iit_bombay_hopper.
ROOT=$(pwd)
export PATH="$ROOT/lmp-env/bin:$PATH" LD_LIBRARY_PATH="$ROOT/lmp-env/lib"
export UCX_TLS=self OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python materialize_checkpoint.py --out run25
# Verify source SHA and rebuild separately licensed plug-in before continuation:
./build_variant.sh
python variant_resume.py run25 warmup 1175000 warmup_A.restart --confirm-stopped --probe-only
```

The materializer checks all data part checksums, native header, IDs, mass and geometry and writes arrays from the actual checkpoint. It performs only a native restart read and state dump; no step is advanced. The restore probe performs `run 0`, verifies exact initial fields, and never advances. Only after confirming no old process is active, remove `--probe-only` to generate continuation deck into a **new** folder, not launch it. See `README_VARIANT.md` for bounded runtime, backup and finalization; note scripts use explicit `run 0` state check, and actual measurement is still pending. Stop if any native guards fail, retain diagnostic evidence. No commercial qualification.
