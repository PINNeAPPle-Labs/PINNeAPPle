# Validate against a reference

Compare a known Laplace solution and a field with the wrong Dirichlet boundary. An approval applies to the
specified checks and domain; missing checks do not establish validity.

~~~python
import numpy as np
import pinneapple as pp

x = y = np.linspace(0, 1, 41)
X, Y = np.meshgrid(x, y, indexing="ij")
u = np.sin(np.pi * X) * np.sinh(np.pi * Y) / np.sinh(np.pi)
bcs = {"x_min": 0.0, "x_max": 0.0, "y_min": 0.0, "y_max": lambda p: np.sin(np.pi * p[:, 0])}
grid = {"x": x, "y": y}
ok = pp.trust_card(grid, u, pde="laplace", dirichlet=bcs,
                   train_bounds={"x": (0, 1), "y": (0, 1)})
bad = pp.trust_card(grid, 1.2 * u, pde="laplace", dirichlet={"y_max": bcs["y_max"]})
assert (ok.decision, bad.decision) == ("APPROVED", "REJECT")
~~~
