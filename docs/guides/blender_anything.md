# From marked images to PINNeAPPle geometry

Use [Blender Anything](https://github.com/TiElixir/blender-anything) to extract frames
and annotate a scene. The bridge starts at the annotated config or solved JSON.
Blender and raw video processing stay upstream.

```python
from pathlib import Path
from pinneapple_design.geometry.blender_anything import solve_scene, load_scene

repo = Path("blender-anything")
scene = solve_scene(repo / "examples/courtyard/scene.json", checkout=repo)
print(scene.report)
print(scene.names, scene.xyz.shape, scene.stderr.shape)
print(scene.solution["median_px"], scene.solution["surfaces"])
```

Only pass a trusted checkout. This executes its solve_scene.py in the current
Python environment. Alternatively use `scene = load_scene("solution.json")`
without executing upstream code. Save the original solver log separately in
that case, as scale warnings may only appear there. Coordinates and component
standard errors share the same point order and original units.

For a **room** solve with a strictly convex counterclockwise floor plan
(the courtyard is an outdoor scene), check scale against an independent
measurement before setting meters_per_unit. For coordinates verified in meters:

```python
room = load_scene("room_solution.json")
mesh = room.room_mesh(meters_per_unit=1.0)
boundary_xyz = mesh.sample_surface(2048)
```

The shell models only floor, ceiling and vertical walls. It fills openings
and excludes furniture. Inspect camera coverage, residuals and uncertainty.
Check dimensions, openings, boundary conditions and volume meshing separately
before simulation. Reprojection error alone cannot establish metric accuracy.
