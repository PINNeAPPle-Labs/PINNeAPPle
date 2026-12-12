# Parametric geometries: relations, reproducible variations and export

The geometry library gives you a parametric body in metres, from a name and a few physical parameters:

```python
import pinneapple as pp

pp.geometries.list()                                                   # 17 entries
pp.geometries.info("pin_fin_heatsink")                                 # parameters with ranges, relations, sources
g = pp.geometries.build("pin_fin_heatsink", pin_diameter=0.0035)       # -> Geometry (closed bodies, materials)
pp.geometries.params_hash("pin_fin_heatsink", g.params, "light")       # the recipe, as a 16-character hash
g.digest()                                                             # the body it built, as a 16-character hash
```

`build(name, lod, **params)` returns a `Geometry`; the parameters of the entry are in `info(name)["parameters"]`,
each with a default, a unit, an admissible **range** and a one-line doc. [Geometry library](geometry_library.md)
covers the entries themselves and their files; this page covers what a *variation* promises and what it does not:
the relations between parameters, the reproducibility of the result, and the export.

## The data contract

| thing | what it is |
|---|---|
| `pp.geometries.list()` / `categories()` | the names, and the names by category |
| `pp.geometries.info(name)` | a dict: `name`, `title`, `category`, `description`, `units` (`"m"`), `frame`, `dimensions` (`value_m` + relative `tolerance`), `parameters`, `constraints`, `sources` (with `estimate` flags), `estimates`, `physics`, `tags`, `lods`, `legacy`, `known_issues` |
| `pp.geometries.build(name, lod="light", **params)` | a `Geometry`: `bodies` (each a closed, outward-oriented `Body` with `vertices`, `faces`, `materials`), `params` (defaults filled in and checked), `lod`, `spec` |
| level of detail | `"light"` (the committed files, ≤ ~36 000 triangles) and `"fine"` (denser sampling, on the Hub). The multiplier and the triangle budget are in `info(name)["lods"]` |
| `g.dimensions()`, `g.volume()`, `g.area()`, `g.check()` | measured bounding box, enclosed volume, surface area, and a per-body quality report (watertight, outward, degenerate faces) |
| `g.export(path)`, `g.render(path)` | STL / OBJ / glTF / USD / STEP, and a software-rendered thumbnail |
| `pp.geometries.load(name, format, lod)` | the pre-generated file (repository, cache, Hub; SHA-256 checked), falling back to `build()` |

Every entry is documented in the same place: `pp.geometries.info` is built from the entry object
(`GeometrySpec`) in `pinneapple_design/geometry_library/entries/`, and `pinneapple_design/geometry_library/manifest.json`
records, per geometry, the SHA-256 of every published file, the triangle count, the dimensions, the recipe hash and
the relations the entry promises. `python scripts/geometry_library.py manifest` rewrites it; a test keeps the two in
step (`tests/test_geometry_constraints.py`).

## Relations between parameters

A range checks one value at a time: `pin_diameter ∈ [0.001, 0.008] m` and `pitch ∈ [0.003, 0.015] m` both say yes to
an 8 mm pin on a 3 mm pitch, and the geometry then merges the whole array into one lump. That is what a `Constraint`
is for — a documented relation between two or more parameters of the entry:

```python
import pinneapple as pp

info = pp.geometries.info("centrifugal_impeller")
for c in info["constraints"]:
    print(c["name"], c["params"], "->", c["doc"])
# eye_inside_the_outlet ['eye_diameter', 'outlet_diameter'] -> the suction eye must stay smaller than the outlet ...
# keyway_fits_the_bore ['keyway_width', 'keyway_depth', 'bore_diameter'] -> the keyway must stay inside the bore ...
```

The relations are checked **before the builder is called**, so a combination the entry refuses never reaches the
geometry kernel, and the message names the constraint, the parameters and the values you passed:

```python
>>> pp.geometries.build("centrifugal_impeller", eye_diameter=0.5, outlet_diameter=0.15)
ValueError: centrifugal_impeller: constraint 'eye_inside_the_outlet' violated: the suction eye must stay smaller
than the outlet diameter, or the front shroud has no annulus left to close the impeller
(got eye_diameter=0.5 m, outlet_diameter=0.15 m)
```

The order of the checks is fixed and worth knowing, because each one answers a different question:

1. an unknown parameter name is a `TypeError` (a typo, not a design decision);
2. a value outside its own range is a `ValueError` from `Param.check` (`... outside the documented range ...`);
3. a broken relation is a `ValueError` naming every relation broken at once, semicolon-separated.

You can ask beforehand, without building anything:

```python
spec = pp.geometries.get_spec("quadrotor_drone")          # the entry object itself
spec.violations({"arm_diagonal": 0.35, "prop_diameter": 0.30})   # [] when every relation holds
spec.resolve({"prop_diameter": 0.28})                     # defaults + checked overrides, or ValueError
spec.units()                                              # {"arm_diagonal": "m", ...} for your own messages
```

The relations currently documented, and a combination each one refuses (every value *inside* its own range, which
is the point: the ranges alone would have accepted it):

| entry | relation | what it keeps true | refused |
|---|---|---|---|
| `pin_fin_heatsink` | `pins_clear_the_pitch` | the pin footprint (diameter, times `pin_aspect` for elliptic pins) stays below the pitch, so pins do not merge | `pin_diameter=0.008, pitch=0.003` |
| `pin_fin_heatsink` | `source_pad_under_the_base` | the copper pad fits under the base plate | `source_size=0.10, base_length=0.02` |
| `centrifugal_impeller` | `eye_inside_the_outlet` | the suction eye leaves a shroud annulus inside D2 | `eye_diameter=0.5, outlet_diameter=0.15` |
| `centrifugal_impeller` | `keyway_fits_the_bore` | the DIN 6885 keyway stays inside the bore (width < d, depth < d/2) | `keyway_width=0.030, bore_diameter=0.015` |
| `quadrotor_drone` | `rotors_do_not_intersect` | neighbouring propellers clear each other: `prop_diameter ≤ arm_diagonal / √2` | `arm_diagonal=0.35, prop_diameter=0.254` |
| `f1_car` | `front_flap_opens_the_slot` | the flap is more deflected than the plane it hangs from | `front_wing_aoa=10, front_flap_aoa=10` |
| `f1_car` | `rear_flap_opens_the_slot` | the same at the rear (the ranges already keep it: a promise, not a filter) | — |
| `caarc_building` | `ground_disc_covers_the_block` | the turntable carries at least one 55 m lot of surroundings around the tower | `ground_radius=100, width=100, depth=100` |

A relation is a predicate on the final values, not a solver: it says yes or no, it never repairs a combination and it
never changes a parameter for you. When a design study wants to *search* the admissible region, use
`spec.violations(candidate)` as the feasibility test of each candidate (`pp.design_optimizer` takes a
`Constraint` of its own — that one bounds an *output*, this one bounds an *input combination*).

## Adding a relation to an entry

```python
from pinneapple_design.geometry_library import Constraint, GeometrySpec, Param, register

def rib_thinner_than_the_plate(rib_thickness, plate_thickness):
    """A rib thicker than the plate it stands on is a different part, not a variation."""
    return rib_thickness < plate_thickness

register(GeometrySpec(
    name="plate_with_rib", title="A plate with a rib", category="civil", description="...", builder=my_builder,   # fn(p, res) -> list[Body]
    params=[Param("plate_thickness", 0.010, "m", (0.002, 0.050), "plate thickness"),
            Param("rib_thickness", 0.004, "m", (0.001, 0.040), "rib thickness")],
    dimensions={"length_x": (0.10, 0.01)}, frame="metres", sources=[...], physics=[...],
    constraints=[Constraint("rib_thinner_than_the_plate", ("rib_thickness", "plate_thickness"),
                            rib_thinner_than_the_plate, "the rib must be thinner than the plate it stands on")],
))
```

Four rules, all enforced at `register` time (so a mistake fails at import, not at a caller's `build`):

- the callable takes the values **in the order of** `params` and returns `True` when the combination is admissible;
- every name in `params` exists in the entry's `params` (`register` refuses a typo), and `doc` is mandatory — it is
  the first half of the error message, and it is what `info()` and the gallery publish;
- the entry's **defaults** must satisfy its own relations;
- keep the callable at module level (or use `operator.lt`, `operator.le`, ...): a `lambda` is not picklable, and the
  relations are shipped to worker processes with the spec (`tests/test_geometry_constraints.py` pickles every one).

Then run `python scripts/geometry_library.py docs` (regenerates the gallery page with the new relation) and
`python scripts/geometry_library.py manifest` (records it in `manifest.json`), and add the refused combination to the
`VIOLATIONS` table of `tests/test_geometry_constraints.py` so the relation cannot quietly become decorative.

## Reproducible variations

Two hashes pin a build, and they answer different questions:

```python
import pinneapple as pp

a = pp.geometries.build("pin_fin_heatsink", pin_diameter=0.0035)
b = pp.geometries.build("pin_fin_heatsink", pin_diameter=0.0035)
assert a.params_hash == b.params_hash == pp.geometries.params_hash("pin_fin_heatsink", a.params, "light")
assert a.digest() == b.digest()          # 16 hex characters over the quantised geometry
assert a.digest() != pp.geometries.build("pin_fin_heatsink").digest()      # 3 mm pins are another body
```

- `pp.geometries.params_hash(name, params, lod)`: SHA-256 (16 hex) of the recipe — the name, the level of detail
  and the parameter dictionary, JSON-serialised with sorted keys. It is what `manifest.json` records per geometry, so
  a build either matches the stored files or does not.
- `Geometry.digest()`: SHA-256 (16 hex) of the body names, the quantised vertices and the faces, in body order. This
  is the geometry, not the recipe: two different recipes that land on the same body agree here.

`build` snaps every vertex to a 0.1 µm grid (`pinneapple_design.geometry_library.core.QUANTUM = 1e-7` m, far below the smallest feature in the
library) and turns `-0` into `+0`, so last-bit differences between NumPy, SciPy or BLAS builds do not
change the bytes. The guarantee the tests hold:

| claim | test |
|---|---|
| same parameters and LOD, twice in one process → same `params_hash` and same digest | `test_the_same_parameters_and_lod_give_the_same_hash_and_geometry` |
| a different parameter, or another LOD, → another hash and another digest | `test_a_different_parameter_gives_a_different_hash_and_geometry` |
| a second process builds the same digest | `test_another_process_builds_the_same_geometry` |
| a variation the relations allow is itself reproducible | `test_a_variation_that_the_relations_allow_is_reproducible` |
| the defaults reproduce the recipe recorded in `manifest.json` | `test_the_defaults_reproduce_the_stored_recipe` |

What that does **not** claim: the digest is not stable across *different parameters* (obviously) nor across LODs
(`light` and `fine` sample the same profile at different densities), and it is not a content hash of the exported
file — an STL written by a different tool, or with a different float precision, has its own SHA-256 and that is what
`manifest.json` records.

## Export

```python
g = pp.geometries.build("caarc_building", surroundings=False, lod="light")
g.check()                                        # watertight / outward per body, triangle count, bounding box
g.export("caarc.stl")                            # binary STL, one solid per body
g.export("caarc.glb")                            # glTF with the entry's PBR materials
g.export("caarc.obj"); g.export("caarc.usda")
g.export("caarc.step")                           # faceted B-rep: one solid per closed body
g.solid()                                        # one fused watertight surface for meshing (needs manifold3d)
g.render("caarc.png")                            # software renderer, no GPU
```

The format follows the extension (or `fmt`). Export writes what `build` returned — the same parameters and LOD give
the same bytes, which is what the committed files and the Hub copies are checked against
(`store.sha256`, `manifest.json`).

## Cost

Checked on one machine (Apple M-series, Python 3.11, NumPy 2.4): the relation check is a handful of Python calls —
`spec.violations(params)` takes about **6 µs**, `spec.resolve(params)` about **13 µs** — against a light build of
**0.08–0.25 s** for the compact entries (`centrifugal_impeller`, `quadrotor_drone`, `caarc_building`,
`pin_fin_heatsink`) and about **3.6 s** for `f1_car`, which lofts a whole car body. The relations are therefore free
next to the geometry, and safe to call in a design loop before any build.

## Limitations

- **A predicate, not a constraint solver.** Relations are evaluated on the resolved values, one combination at a
  time. Nothing propagates a parameter, nothing repairs a design, nothing tells you the *nearest* admissible
  combination, and there is no gradient — do not hand this to a gradient-based optimiser as a constraint.
- **Only what the entry states is checked.** A relation protects the promises an entry's author wrote down (and that
  a test proves reachable). It cannot know that a builder silently ignores a parameter, or that two bodies overlap for
  a combination nobody thought about; `Geometry.check()` and the self-intersection test in
  `tests/test_geometry_library.py` cover the geometry side, not the parameter side.
- **No units in the relation.** `Constraint` compares bare numbers (the entry's parameters are in metres, degrees or
  unitless by convention, and `info()` reports the unit); a relation that mixes a length and an angle is the author's
  mistake and nothing catches it.
- **Checked at build time only.** The defaults are validated at import (register), and every `build`/`resolve` call
  re-validates; a parameter dictionary copied into a JSON file is just data until it goes through `resolve`.
- **`callable` means "callable"**: the check runs whatever you passed. It must be deterministic and side-effect free —
  a check that reads the clock, a random number generator or the file system makes a build unreproducible, and the
  picklability test only proves the object *travels*, not that it is pure.
- **No CAD kernel on this machine.** Without `cadquery`/`manifold3d` installed the pure-NumPy path still builds,
  checks, digests and exports STL/OBJ; `Geometry.solid()` (the boolean union, which needs `manifold3d`) and any
  CadQuery-backed entry raise instead of returning a wrong shape, and `STEP` is the faceted B-rep described above,
  not an analytic solid. `pip install "pinneapple[geometry]"` brings the kernel.
- **The relation is not part of the cache key of the stored files.** `manifest.json` records the relations so a caller
  can read what an entry promises; changing a relation does not by itself change a geometry, so it does not
  invalidate the committed files — it changes what `build` will accept.

## See also

- [Geometry library](geometry_library.md): the entries, their sources, the level-of-detail files and the loader.
- [Morphing a surface mesh](geometry_morphing.md): a design space on an *existing* body, when the variation is a
  deformation instead of a parameter.
- `tests/test_geometry_constraints.py`: every claim on this page, as an assertion (the relations of every entry, the
  refusal before the builder runs, the pickling, the hashes in-process and across processes).
