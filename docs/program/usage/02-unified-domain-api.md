# 02 — Unified Domain API

`pp.domain` gives you the region a problem is posed on, the frame its operators are written in, and the surface two
subdomains meet across. It is a door onto `pinneapple_core`, not a second implementation: `pp.domain.Domain is
pinneapple_core.domain.Domain`, so an object built through the public namespace passes every `isinstance` check
inside the solvers. Reach for it when you are about to mesh, sample or solve, and want the object you hand the
solver to be the one the solver checks for.

## Template

```python
import numpy as np

import pinneapple as pp
from pinneapple_core.domain import Domain as CoreDomain
from pinneapple_core.interfaces import check

# the door, not a copy
region = pp.domain.Domain([0.0, 0.0], [1.0, 1.0])
print("same class:", pp.domain.Domain is CoreDomain, "| inside:", region.contains([[0.5, 0.5]])[0],
      "| volume:", region.volume())

# named boundary parts: a boundary condition names a tag, not a set of coordinates
walls = pp.geometry.Geometry(region, boundaries={"inlet": lambda p: p[:, 0] < 1e-9,
                                                 "outlet": lambda p: p[:, 0] > 1.0 - 1e-9})
print("tags:", list(walls.tag(np.array([[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]]))))

# the frame the operator is written in: the scale factors are a function of the point, not a constant
pipe = pp.domain.CoordinateSystem.cylindrical(name="pipe")
print("frame:", pipe.coordinates, [round(float(h), 6) for h in pipe.scale_factors([2.0, 0.0, 0.0])],
      pipe.to_cartesian([[1.0, 0.0, 0.0]]).tolist())

# the surface between two subdomains, and the passes that refuse a no-op
face = pp.domain.Interface("fluid", "solid", fields=("T",), kind="flux",
                           tags={"fluid": "wall", "solid": "hot"})
print("interface:", face.describe(), "| problems:", check([face], ["fluid", "solid"]))
print("unjoined side:", check([face], ["fluid"]))
try:
    pp.domain.Interface("fluid", "fluid", fields=("T",))
except ValueError as refusal:
    print("refused:", refusal)
```

**What to expect.**

```
same class: True | inside: True | volume: 1.0
tags: ['inlet', '', 'outlet']
frame: ('r', 'theta', 'z') [1.0, 2.0, 1.0] [[1.0, 0.0, 0.0]]
interface: fluid <-> solid over T (flux; fluid:wall, solid:hot) | problems: []
unjoined side: ["interface 'fluid' <-> 'solid' names subdomain 'solid', which the problem does not declare (it has ['fluid'])"]
refused: an interface joins two different subdomains; both sides are 'fluid'. A surface inside one region is a boundary condition, not an interface.
```

The empty string in the printed tag list is a point in the interior; the cylinder's scale factors at `r = 2` are
`(1, 2, 1)` — the `2` is the one a Cartesian operator silently loses. `Interface` refuses at construction the three
ways a coupling becomes a no-op: the same subdomain on both sides, no field exchanged, a tag naming a side that is
not in the interface. `check` is the pass over a whole problem (a side the problem never declares, one field with two
conditions on one surface); it lives in `pinneapple_core.interfaces` — `pp.domain` exports `Domain`,
`CoordinateSystem` and `Interface`, and not `check`.

## Where it lives

- `pinneapple/domain.py` — the namespace (`Domain`, `CoordinateSystem`, `Interface`, resolved lazily).
- `pinneapple/geometry.py` — `Geometry` (a `Domain` with named boundary parts) and the CSG primitives.
- `pinneapple_core/domain.py`, `pinneapple_core/geometry.py` — the region and its tags.
- `pinneapple_core/coordinate_systems.py` — the three orthogonal frames, `to_cartesian`/`from_cartesian`,
  `scale_factors`, `jacobian_determinant`.
- `pinneapple_core/interfaces.py` — `Interface`, `check`, the three condition kinds.
- Tests: `tests/test_unified_namespaces.py`, `tests/test_domain_frames.py`.
