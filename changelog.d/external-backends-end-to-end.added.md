The three external backends now run end to end on a machine where none of them is importable in the gate
interpreter, and the runs are recorded rather than described.

**FEniCSx.** DOLFINx is not pip-installable into an arbitrary environment on macOS — it needs PETSc, MPI and VTK
built together — so in practice it lives in a conda environment of its own. The repository could only *detect* such
an environment and then had to say no execution path existed. `pinneapple_simulation.external_solvers.fenics.remote`
closes that: the child process imports the same `FEnicsBridge` this process would have imported, builds the same
specification and solves it, and only the interpreter differs. The payload is JSON and the answer comes back as
`.npz` because a `ProblemSpec` carries callables and is not picklable, while the bridge's own specification — a kind,
a rectangle, a parameter dict, and conditions that are a type, a side and a value — is exactly JSON. The environment
is asked by running it: that `dolfinx` imports *and* that `torch` does, because the bridge is a `torch.nn.Module`.
`pp-solvers` on this machine has dolfinx and no torch and is therefore not a candidate; `pp-fenicsx` has both.

**CalculiX.** `ccx_executable()` resolves `PINNEAPPLE_CCX`, then `PATH`, then the local prefixes, so a solver
installed but not exported is no longer reported missing. The override is authoritative: a caller that pinned a
binary asked about that binary, and falling through to another one would answer a different question.

**The bridge itself.** `_build_mesh` read `domain_bounds` as a bare `(x0, y0, x1, y1)` tuple, but the specification
this repository actually solves from carries a mapping from each coordinate to its own `(low, high)` — so the bridge
raised `KeyError: 0` on the first preset it was ever handed. `_rectangle` reads both, ordered by the spec's own
`coords` rather than assuming `x` then `y`.

`scripts/program/backend_runs.py` runs one neutral case per backend through the contract and writes
`docs/program/backend_runs.json`: OpenFOAM v2606 (icoFoam cavity, 100 steps, Courant 0.159, p and U read back),
CalculiX 2.23 (621 nodes, tip displacement 1.907e-4 m, within 2% of Timoshenko beam theory) and FEniCSx 0.10.0
(289 dofs, steady conduction). A backend that cannot run is recorded `blocked` with the environment probe's own
words and no numbers, and `tests/test_program_backend_runs.py` holds both ends of that.
