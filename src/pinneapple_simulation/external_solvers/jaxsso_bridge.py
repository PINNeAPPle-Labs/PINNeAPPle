"""Opt-in JaxSSO 1.1.1 structural frame adapter.

The MIT upstream package owns the actual finite-element assembly and solve.
Native PyTree input/output stays differentiable; the validated host result and
PhysicalSample conversion are explicit boundaries, not differentiable calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np

JAXSSO_VERSION = "1.1.1"


def _runtime():
    try:
        import jax

        jax.config.update("jax_enable_x64", True)
        import JaxSSO.functional as ff
    except ImportError as exc:
        raise ImportError(
            "Optional JaxSSO runtime required: pip install 'jaxsso==1.1.1' 'jax[cpu]==0.8.2'"
        ) from exc
    if version("jaxsso") != JAXSSO_VERSION:
        raise RuntimeError(f"JaxSSO bridge verified on {JAXSSO_VERSION}, found {version('jaxsso')}")
    return ff


def _frame_arrays(nodes, elements, properties, fixed_dofs, loads):
    nodes = np.asarray(nodes, dtype=float)
    if (
        nodes.ndim != 2
        or nodes.shape[1] != 3
        or not 2 <= len(nodes) <= 100
        or not np.isfinite(nodes).all()
    ):
        raise ValueError("nodes must be 2–100 finite spatial coordinates (N,3)")
    raw = np.asarray(elements)
    if (
        raw.ndim != 2
        or raw.shape[1] != 2
        or not len(raw)
        or len(raw) > 300
        or not np.issubdtype(raw.dtype, np.integer)
    ):
        raise ValueError("elements must be a nonempty integer (M,2) beam connectivity")
    conn = raw.astype(np.int32)
    if np.any(conn < 0) or np.any(conn >= len(nodes)) or np.any(conn[:, 0] == conn[:, 1]):
        raise ValueError("invalid beam connectivity")
    if len(np.unique(np.sort(conn, axis=1), axis=0)) != len(conn):
        raise ValueError("duplicate beam elements are unsupported")
    if len(np.unique(conn)) != len(nodes) or np.any(
        np.linalg.norm(nodes[conn[:, 0]] - nodes[conn[:, 1]], axis=1) <= 0
    ):
        raise ValueError("unconnected node or zero-length beam")
    props = np.asarray(properties, dtype=float)
    if props.shape != (len(conn), 6) or not np.isfinite(props).all() or np.any(props <= 0):
        raise ValueError("properties must have positive finite rows (E,G,Iy,Iz,J,A)")
    fixed = np.asarray(fixed_dofs)
    if fixed.ndim != 1 or not len(fixed) or not np.issubdtype(fixed.dtype, np.integer):
        raise ValueError("fixed_dofs must contain integer zero-displacement indices")
    if (
        np.any(fixed < 0)
        or np.any(fixed >= 6 * len(nodes))
        or len(np.unique(fixed)) != len(fixed)
        or len(fixed) >= 6 * len(nodes)
    ):
        raise ValueError("invalid or duplicate constrained DOFs")
    load = np.asarray(loads, dtype=float)
    if load.shape != (len(nodes), 6) or not np.isfinite(load).all():
        raise ValueError("loads must be finite (N,6) nodal forces and moments")
    return nodes, conn, props, np.sort(fixed).astype(np.int32), load


def jaxsso_frame_model(nodes, elements, properties, fixed_dofs, loads):
    """Native upstream (FEMesh, FEParams) for small 3D linear beam frames.

    Properties are per-beam E,G,Iy,Iz,J,A in SI; DOF order per node is
    ux,uy,uz,rx,ry,rz. Loads are per-node Fx,Fy,Fz,Mx,My,Mz. Fixed DOFs
    prescribe zero. Explicit host validation happens once, before the
    returned upstream PyTree can be passed to jax.grad or fe_solve.
    """
    ff = _runtime()
    n, c, p, b, f = _frame_arrays(nodes, elements, properties, fixed_dofs, loads)
    return ff.from_arrays(n, b, cnct_beamcols=c, prop_beamcols=p, nodal_loads=f.reshape(-1))


@dataclass(frozen=True)
class BeamLineGeometry:
    nodes: np.ndarray
    connectivity: np.ndarray


@dataclass(frozen=True)
class JaxSSOFrameResult:
    nodes: np.ndarray
    elements: np.ndarray
    properties: np.ndarray
    fixed_dofs: np.ndarray
    loads: np.ndarray
    displacement_rotation: Any
    reactions: np.ndarray
    diagnostics: dict[str, Any]

    def to_physical_sample(self):
        """Export named nodal fields with topology; no fake solid-volume stresses."""
        from pinneapple_data.physical_sample import PhysicalSample

        u = np.asarray(self.displacement_rotation)
        if u.shape != (len(self.nodes), 6) or not np.isfinite(u).all():
            raise ValueError("invalid frame output")
        coords = ("x", "y", "z")
        dofs = ("ux", "uy", "uz", "rx", "ry", "rz")
        load_names = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
        reaction_names = ("Rfx", "Rfy", "Rfz", "Rmx", "Rmy", "Rmz")
        state = {name: self.nodes[:, i] for i, name in enumerate(coords)}
        state.update({name: u[:, i] for i, name in enumerate(dofs)})
        state.update({name: self.loads[:, i] for i, name in enumerate(load_names)})
        state.update({name: self.reactions[:, i] for i, name in enumerate(reaction_names)})
        units = {
            **dict.fromkeys(coords, "m"),
            **dict.fromkeys(dofs[:3], "m"),
            **dict.fromkeys(dofs[3:], "rad"),
            **dict.fromkeys(load_names[:3] + reaction_names[:3], "N"),
            **dict.fromkeys(load_names[3:] + reaction_names[3:], "N m"),
        }
        return PhysicalSample(
            state=state,
            geometry=BeamLineGeometry(self.nodes, self.elements),
            schema={
                "equation": "linear static Euler-Bernoulli beam-column finite elements",
                "units": units,
            },
            domain={"type": "mesh", "topology": "beam line segments"},
            provenance={
                "backend": "JaxSSO",
                "backend_version": JAXSSO_VERSION,
                "scope": "numerical structural experiment; no production validation",
            },
            extras={
                "beam_properties": self.properties,
                "beam_property_names": ("E", "G", "Iy", "Iz", "J", "A"),
                "fixed_dofs": self.fixed_dofs,
                "diagnostics": self.diagnostics,
            },
        )


def run_jaxsso_frame(nodes, elements, properties, fixed_dofs, loads):
    """Solve and check a small civil/academic beam frame with actual JaxSSO.

    The optional upstream dense partitioned solver is used. The returned
    fields are native JAX displacement/rotation; residual/force/moment
    equilibrium are independently assembled from actual upstream K and f.
    """
    ff = _runtime()
    import jax

    n, c, p, b, f = _frame_arrays(nodes, elements, properties, fixed_dofs, loads)
    mesh, params = ff.from_arrays(n, b, cnct_beamcols=c, prop_beamcols=p, nodal_loads=f.reshape(-1))
    free_matrix, _ = ff.assemble_system(mesh, params)
    Kff = np.asarray(free_matrix.todense())
    if not np.isfinite(Kff).all() or not np.allclose(Kff, Kff.T, rtol=1e-12, atol=1e-8):
        raise RuntimeError("invalid free stiffness matrix")
    try:
        np.linalg.cholesky(Kff)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("frame is underconstrained or not positive definite") from exc
    # Check scaled conditioning to detect nearly singular systems without
    # conflating force and rotational units in an unscaled matrix test.
    diagonal = np.sqrt(np.diag(Kff))
    cond = float(np.linalg.cond(Kff / diagonal[:, None] / diagonal[None, :]))
    if not np.isfinite(cond) or cond > 1e12:
        raise RuntimeError("free frame stiffness is ill-conditioned")
    u = ff.fe_solve(mesh, params, which_solver="dense")
    K = ff.assemble_k(mesh, params)
    residual = np.asarray(K @ u) - f.reshape(-1)
    if not np.isfinite(np.asarray(u)).all() or not np.isfinite(residual).all():
        raise RuntimeError("JaxSSO produced nonfinite displacement or force residual")
    free = np.setdiff1d(np.arange(u.size), b)
    # Convert moments to equivalent forces with a declared characteristic
    # length for a dimensionless combined residual.
    length_scale = float(np.max(np.linalg.norm(n[c[:, 1]] - n[c[:, 0]], axis=1)))
    dof_scale = np.tile(
        [1.0, 1.0, 1.0, 1 / length_scale, 1 / length_scale, 1 / length_scale], len(n)
    )
    scale = max(
        float(np.linalg.norm((f.reshape(-1) * dof_scale)[free])),
        float(np.linalg.norm(f.reshape(-1) * dof_scale)),
        1e-30,
    )
    rel = float(np.linalg.norm((residual * dof_scale)[free]) / scale)
    reactions = np.zeros_like(residual)
    reactions[b] = residual[b]
    reactions = reactions.reshape(-1, 6)
    total = f + reactions
    force_imbalance = total[:, :3].sum(axis=0)
    moment_imbalance = (total[:, 3:] + np.cross(n, total[:, :3])).sum(axis=0)
    global_span = max(float(np.linalg.norm(np.ptp(n, axis=0))), length_scale)
    force_scale = max(
        float(
            np.linalg.norm(f[:, :3], axis=1).sum()
            + np.linalg.norm(f[:, 3:], axis=1).sum() / global_span
        ),
        1e-30,
    )
    moment_scale = max(
        float(
            np.linalg.norm(f[:, 3:], axis=1).sum()
            + np.linalg.norm(np.cross(n, f[:, :3]), axis=1).sum()
        ),
        force_scale * global_span,
        1e-30,
    )
    rel_force = float(np.linalg.norm(force_imbalance) / force_scale)
    rel_moment = float(np.linalg.norm(moment_imbalance) / moment_scale)
    fixed_max = float(np.max(np.abs(np.asarray(u)[b])))
    if max(rel, rel_force, rel_moment) > 1e-7 or fixed_max > 1e-10:
        raise RuntimeError("JaxSSO frame failed free residual, equilibrium, or supports")
    energy = float(0.5 * np.dot(np.asarray(u), np.asarray(K @ u)))
    work = float(np.dot(np.asarray(u), f.reshape(-1)))
    if not np.isfinite(energy + work) or abs(2 * energy - work) > 1e-7 * max(abs(work), 1e-30):
        raise RuntimeError("JaxSSO frame failed elastic work-energy consistency")
    diag = {
        "free_dof_relative_residual": rel,
        "relative_force_imbalance": rel_force,
        "relative_moment_imbalance": rel_moment,
        "fixed_max_abs": fixed_max,
        "strain_energy_j": energy,
        "external_work_j": work,
        "scaled_free_condition_number": cond,
        "jax_version": jax.__version__,
        "solver": "JaxSSO partitioned dense",
    }
    return JaxSSOFrameResult(n, c, p, b, f, u.reshape((-1, 6)), reactions, diag)


def cantilever_arrays(
    *, elements=4, length=1.0, radius=0.05, young=210e9, poisson=0.3, tip_force_y=100.0
):
    """Civil circular cantilever benchmark, positive/negative transverse end force."""
    if isinstance(elements, bool) or int(elements) != elements or not 1 <= elements <= 30:
        raise ValueError("element count must be integer in [1,30]")
    if (
        not np.isfinite((length, radius, young, poisson, tip_force_y)).all()
        or min(length, radius, young) <= 0
        or not -1 < poisson < 0.5
    ):
        raise ValueError("invalid material or geometry")
    if length / radius < 20:
        raise ValueError("cantilever benchmark requires slender L/r >= 20")
    if tip_force_y == 0:
        raise ValueError("nonzero end load required for relative benchmark")
    area = np.pi * radius**2
    inertia = np.pi * radius**4 / 4
    if abs(tip_force_y) * length**2 / (3 * young * inertia) > 0.01:
        raise ValueError("small transverse deflection benchmark requires |tip|/L <= 0.01")
    elements = int(elements)
    n = np.zeros((elements + 1, 3))
    n[:, 0] = np.linspace(0, length, elements + 1)
    c = np.column_stack((np.arange(elements), np.arange(1, elements + 1)))
    props = np.tile(
        [young, young / (2 * (1 + poisson)), inertia, inertia, 2 * inertia, area], (elements, 1)
    )
    f = np.zeros((elements + 1, 6))
    f[-1, 1] = tip_force_y
    return n, c, props, np.arange(6), f


def run_jaxsso_cantilever(**kwargs):
    """Solve a small slender circular cantilever, with native beam-column elements."""
    return run_jaxsso_frame(*cantilever_arrays(**kwargs))
