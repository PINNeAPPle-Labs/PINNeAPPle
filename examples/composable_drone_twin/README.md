# CHORDIQ Drone Twin — experimental prototype
Refs #3224 and #3217. This is a virtual system model, not an asset-synchronized or validated flight twin.

## Run
Python 3.10+: from this directory run `python -m unittest -v`.
Serve the browser demo with `python -m http.server 8000` and open http://localhost:8000. The browser imports Three.js from a pinned CDN; internet access is required.

## Scope
Four independent rotor instances, battery energy bookkeeping, motor response and vertical rigid-body dynamics. The browser implements a matching conceptual model; parity testing is pending. Geometry is procedural and illustrative, not manufacturing CAD. No aerodynamic CFD fields are claimed. Parameters are synthetic, not measured.

## Next gates
- Full 6-DOF rigid body and motor/ESC electrical models.
- Licensed CAD and calibrated rotor reference data.
- Train PINNeAPPle surrogate against reference data; save model, dataset and model card.
- VeriPhysics integration, conservation checks, numerical convergence and independent validation.
- Studio integration, browser/Python parity, visual QA and marketing capture.
