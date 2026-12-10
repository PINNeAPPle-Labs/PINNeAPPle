# The dataset factory

`pinneapple_data.factory` turns a *design space* into a reproducible plan: the sampled designs, the solver each case
is going to, and a versioned manifest that carries the SHA-256 of everything it touched. It is the part of a campaign
that costs seconds and decides what the next hours of solver time are spent on.

```bash
python -m pinneapple_data.factory matrix          # what each solver really holds, and what is installed here
python -m pinneapple_data.factory spaces          # the design spaces we ship, and their licences
python -m pinneapple_data.factory recommend --physics cfd --dimension 3 --transient
python -m pinneapple_data.factory plan --space pipe --n 100 --seed 7 --out runs/pipe
python -m pinneapple_data.factory verify runs/pipe
```

## The design space

A design is a mapping of parameter values; a valid design is one no constraint refuses. Two designs that hash the same
are the same geometry — the hash rounds the values to [`HASH_DIGITS`](../api/) significant digits — so deduplication is
a hash check rather than a distance heuristic.

```python
from pinneapple_data.factory import Bounds, Constraint, DesignSpace, Parameter

space = DesignSpace(
    [Parameter("diameter", Bounds(0.010, 0.100), unit="m"),
     Parameter("length", Bounds(0.5, 20.0), unit="m"),
     Parameter("velocity", Bounds(0.05, 5.0), unit="m/s"),
     Parameter("viscosity", Bounds(1e-6, 1e-3, scale="log"), unit="m2/s")],
    constraints=[Constraint(lambda d: d["length"] >= 20 * d["diameter"],
                            "an inlet length shorter than twenty diameters is not a developed flow")],
)
sample = space.sample(100, seed=7)      # 100 valid, distinct designs
sample.rejected                         # how many candidates each constraint refused, and by which
sample.rejection_rate                   # a space that refuses most of itself has the wrong constraints
```

The sampler is SciPy's scrambled Sobol' (or Latin hypercube), seeded: the same seed gives the same designs on any
machine, which is what makes the run reproducible from the manifest alone. An integer parameter is rounded and then
held inside its bounds, because rounding can push a value out.

A sample that cannot reach `n` raises with the counts — how many were refused, by which constraint, how many were
duplicates — instead of returning a shorter list that would quietly become a shorter dataset.

## The solver choice

`recommend(need)` ranks every solver of the matrix against a request and explains each row. The ranking is
deterministic: no model, no sampling. Each candidate is checked for **blockers** (it cannot answer at all) and then
**scored** by declared preferences (the fidelity it buys, the time it costs, whether it is installed).

```python
from pinneapple_data.factory import Need, recommend

rec = recommend(Need(physics="cfd", dimension=3, transient=True, fidelity="high"))
rec.chosen        # the highest-scoring eligible solver
rec.fallback      # the next one, cheapest first -- what to reach for when the first is not there
print(rec.explain())
```

A fidelity below what was asked is a **blocker**, not a discount: an analytical answer where a resolved field was
wanted is the wrong answer, not a cheaper one. A request nothing can answer comes back with every refusal named:

```
no backend can run this case (openfoam: it does not hold 'quantum-chromodynamics' ...)
```

The matrix (`MATRIX`) is a claim about each solver — the physics, the dimensions, the regime, the licence, the cost —
and `matrix_table()` prints it with the availability of the machine it runs on.

## The manifest

```python
from pinneapple_data.factory import Manifest

m = Manifest(factory="laminar-pipe", root="runs/pipe")
m.add_path("runs/pipe/designs.csv", kind="output", note="the sampled designs")
m.write()               # runs/pipe/manifest.json
m.verify()              # [] -- or every file that is missing, moved or hashes differently
m.digest()              # a hash of the whole record
```

The schema is versioned (`pinneapple.dataset_factory/1`) and a manifest of another version is refused rather than read
with guessed meaning. `verify(folder)` (and `python -m pinneapple_data.factory verify`) re-hashes every file the
manifest names.

## Licences travel with the space

A design space is data, and data has a licence. Each shipped space declares it, and `check_use(space, commercial=...)`
refuses a use the licence does not allow **before** a design is drawn:

| space | licence | commercial | what it is |
|---|---|---|---|
| `pipe` | Apache-2.0 | yes | diameter, length, velocity, viscosity: what the laminar and Darcy analyses take |
| `fin` | Apache-2.0 | yes | a plate fin array constrained so the fins neither touch nor become a wall |
| `perforated_disc` | CC-BY-NC-4.0 | **no** | the geometry family of `kiokoio/kioko-discs`, sampled over our own bounds |

`python -m pinneapple_data.factory plan --space perforated_disc --commercial` exits 1 with the licence and the
attribution in the message.

## What this does not do

It does not run a solver, generate CAD or mesh anything. `plan` decides *what* will be run and records it; the meshing
adapters and the mesh-independence study are the next step of the factory, and the solver execution is the contract in
[`solver_contract.md`](solver_contract.md).
