# A portable 3D dashboard

Use the same time samples for the rendered frames and each rigid body's poses.
The example below uses a tetrahedron and two placeholder frames. For a production
dashboard, supply RGB frames or image paths from your renderer, including Blender
Cycles. The live view uses Three.js and requires WebGL.

```python
import numpy as np
from pinneapple_tools.visualization.dashboard import Dashboard
from pinneapple_tools.visualization.dashboard.html import scene3d_payload

vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
part = (vertices, faces, [0.35, 0.68, 0.86])
positions = [[0, 0, 0], [0.5, 0, 0]]
rotations = [[1, 0, 0, 0]] * 2  # w, x, y, z
frames = [np.zeros((360, 640, 3), dtype=np.uint8)] * 2
db = Dashboard("Part inspection", [0, 1], frames)
db.scene3d = scene3d_payload(
    {"part": [part]}, {"part": (positions, rotations)}, studio=True
)
db.to_html("part.html")
```

Open the HTML file in a modern browser and select **Live 3D**. Drag to orbit,
scroll to zoom and click **Fit view** to frame all bodies at the current time.
Terrain is excluded from framing. The initial fit uses the first frame.
Studio mode adds fill and rim lights and ACES tone mapping, which can change
perceived colors. Use the original field values for quantitative comparisons.
Omit `studio=True` to keep the original camera and lighting.

The export embeds the theme, viewer modules and media. You can move the single
HTML file without copying JavaScript files. Regenerate older exports to apply the fix.
