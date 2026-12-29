"""Independent mesh check for the native FEM core under uniform body force."""

import numpy as np

from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh


def convergence():
    # Unit length, zero Poisson coupling, free right end. E u'' = -b.
    errors = []
    for n in (4, 8, 16, 32):
        mesh = box_mesh(1, 0.1, 0.1, n, 2, 2)
        fem = SolidFEM(mesh, E=1e9, nu=0.0, incompatible=False)
        result = fem.fix(mesh.nodes_on(x=0)).load_body([1e6, 0, 0]).solve()
        x = mesh.nodes[mesh.elements, 0].mean(1)
        computed = result.u[mesh.elements, 0].mean(1)
        exact = 1e-3 * (x - 0.5 * x**2)
        errors.append(float(np.sqrt(np.mean((computed - exact)**2))))
    return errors, np.log2(np.array(errors[:-1]) / errors[1:])


if __name__ == "__main__":
    errors, order = convergence()
    print("Midpoint RMSE [m]", errors, "observed order", order)
    if not np.allclose(order, 2, atol=0.02):
        raise SystemExit("Unexpected convergence order")
