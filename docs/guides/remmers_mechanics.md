# PyFEM and Dawn through the external solver contract

Install [Joris Remmers' PyFEM](https://github.com/jjcremmers/PyFEM) from its
checkout (`python -m pip install /path/to/PyFEM`). A different project also
uses the name pyfem on PyPI. For [Dawn](https://github.com/jjcremmers/dawn)
follow the upstream Linux x86-64 or WSL instructions. Keep bin and lib together.
Dawn ships a compiled release. Neither solver is bundled here. The Python
environment that reads results needs vtk and numpy.

Place the correct executables on PATH or pass an absolute executable path.
Use only trusted native inputs. Each solver uses its own .pro syntax. Stage
one case and all its dependencies in a fresh directory. Configure MeshWriter
(PyFEM) or VTKWriter (Dawn) with the case stem as prefix.

```python
from pathlib import Path
from pinneapple_simulation.external_solvers import SolverCase, get_solver

def solve_native(backend, filename):
    deck = Path(filename).resolve()
    solver = get_solver(backend, workdir=deck.parent)
    solver.check_environment().raise_if_missing()
    solver.prepare(SolverCase(physics="opaque", source=str(deck)))
    solver.run()
    status = solver.wait(timeout=120)
    if not status.ok:
        raise RuntimeError(status)
    return solver.results()

# Use one of these with a freshly staged case
# result = solve_native("pyfem", "patch/PatchTest4.pro")
# result = solve_native("dawn", "installation/test.pro")
```

Results expose final numeric point fields, including displacement under the same
key for both codes. Coordinates use x, y, z. Native units are unchanged.
provenance["steps"] lists time/path pairs. For intermediate frames call
pinneapple_simulation.external_solvers.remmers.read_step(path). Only local
single-part VTUs and strictly increasing PVD times are supported. The reader
does not export cell fields or convert arbitrary meshes between solvers.

## Reproduction

With both executables on PATH set PYFEM_ROOT and DAWN_ROOT to the corresponding
checkout directories. Run `python -m unittest discover -s tests -p test_remmers_backends.py -v`.
The optional integration test copies the official ch02/PatchTest4 and installation/test
decks to separate temporary folders. Both 2026.12 releases produced 8 nodes and
5 cells. The test checks uniform S11 and S22 of 4000/3 and S12 of 400 in native
units and compares coordinates, displacements and stresses at matching nodes.
This linear patch test does not validate nonlinear, contact, DEM or parallel runs.
