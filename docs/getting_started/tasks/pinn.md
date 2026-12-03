# Solve a PDE with a PINN

This Burgers preset supplies the domain, boundary conditions and initial condition. The short training budget
exercises the interface; compare against a reference before using the field.

~~~python
import numpy as np
import pinneapple as pp

points = np.array([[-0.5, 0.25], [0.5, 0.25]], dtype=np.float32)
fit = pp.solve("burgers_1d", method="pinn", epochs=2)
reference = pp.solve("burgers_1d", method="analytic")
u, exact = fit.predict(points), reference.predict(points)
assert u.shape == exact.shape == (2, 1)
assert np.isfinite(u).all() and np.isfinite(exact).all()
print("PINN minus reference:", (u - exact).ravel())
~~~
