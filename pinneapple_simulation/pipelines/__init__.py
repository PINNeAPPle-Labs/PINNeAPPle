"""End-to-end pipelines that chain external tools (CAD, mesher, solver) into one checked, reproducible run.

* :mod:`.freecad_openfoam`: a parametric FreeCAD model to an OpenFOAM result, sweeps and surrogates.
* :mod:`.usd_structural_surrogate`: an OpenUSD asset measured into a design family, solved by CalculiX and
  learned by a 3-D FNO, with the checks and the dashboard that go with it.
* :mod:`.openfoam_dataset`: an OpenFOAM case to a checked dataset -- the environment pinned, the mesh and the
  boundary conditions checked before the solver runs, the run bounded, and the arrays written as a
  ``PhysicsDataBundle`` with its provenance and its checks (#2003).
"""
