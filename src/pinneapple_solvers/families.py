"""Every discretisation family in one table, with the implementation behind it and what the catalogue says.

The program asks that FEM/FVM/FDM/BEM/SPH/LBM/spectral/meshless, ODE/DAE, eigenvalue and symbolic methods be
*reachable through one namespace with their catalogue status*. Two things make that a real requirement rather than
a list in a document:

**Reachable** means an entry point exists and resolves -- a registered solver class, or a named function -- and
asking for a family whose entry point is missing raises instead of returning ``None``. A family with no
implementation is *declared absent*, with the reason, so a reader learns "there is no BEM here" rather than
assuming one of the twenty things in ``numerical_solvers`` is it.

**Catalogue status** is read from :mod:`pinneapple_catalog`, the only place in this project that decides the word
*validated*. A family backed by catalogued methods reports the weakest status among them (one untested member makes
the family untested); a family with no catalogue entry says **not catalogued** rather than borrowing the word from a
neighbour. That is deliberately the unflattering answer: the eigenvalue solvers here are exercised by their own
tests, and no reference case in the catalogue certifies them.

    >>> from pinneapple_solvers.families import families, describe
    >>> "lbm" in families()
    True
    >>> describe("bem")["status"]
    'absent'
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Family", "FamilyAbsent", "FamilyUnknown", "families", "family", "describe", "table", "STATUS_ORDER"]

#: From the strongest claim to the weakest. A family takes the weakest status of the methods behind it.
STATUS_ORDER = ("validated", "tested", "untested", "not catalogued", "absent")


class FamilyUnknown(KeyError):
    """The name is not one this table declares."""


class FamilyAbsent(RuntimeError):
    """The family is declared and has no implementation here."""


@dataclass(frozen=True)
class Family:
    """One discretisation family: what it is called, what backs it, and what that is worth.

    ``solvers`` are registered names in ``pinneapple_simulation.numerical_solvers``; ``entry`` is a
    ``"module:attribute"`` for the families that are not registered solvers (the ODE integrators, the eigenvalue
    routines, the symbolic compiler). A family has one or the other, and :attr:`absent` when it has neither.
    """

    name: str
    kind: str                                   # "pde" | "ode" | "eigen" | "symbolic"
    solvers: tuple[str, ...] = ()
    entry: str = ""
    catalogue: tuple[str, ...] = ()
    note: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def absent(self) -> bool:
        """Declared and not implemented: the answer a reader needs instead of a guess."""
        return not self.entry and not self.solvers

    @property
    def reachable(self) -> bool:
        """Whether an entry point resolves right now, measured rather than asserted by the table."""
        try:
            self.implementation()
        except Exception:
            return False
        return True

    def implementation(self) -> Any:
        """The callable or the solver class this family is reached through."""
        if self.entry:
            module, _, attribute = self.entry.partition(":")
            target = importlib.import_module(module)
            for part in attribute.split("."):
                target = getattr(target, part)
            return target
        if self.solvers:
            from pinneapple_simulation.numerical_solvers.registry import (
                SolverRegistry,
                register_all,
            )

            register_all()                       # imports the modules whose decorators fill the registry
            for name in self.solvers:
                try:
                    return SolverRegistry.spec(name).cls
                except Exception:
                    continue
            raise FamilyAbsent(f"none of {self.solvers} is registered here (the module that defines it did not import)")
        raise FamilyAbsent(f"{self.name} is declared absent: {self.note or 'no implementation in this library'}")

    # ── what the catalogue says ────────────────────────────────────────────────────────────────────
    def status(self) -> str:
        """The weakest status among the catalogue methods behind this family, or ``absent``."""
        if self.absent:
            return "absent"
        if not self.catalogue:
            return "not catalogued"
        from pinneapple_catalog.methods import method_status

        known = method_status()
        recorded = [known[mid]["status"] for mid in self.catalogue if mid in known and known[mid].get("status")]
        if not recorded:
            return "not catalogued"
        return max(recorded, key=STATUS_ORDER.index)

    def describe(self) -> dict[str, Any]:
        """Everything this table knows about the family, including whether the entry point actually resolves."""
        reachable, error = False, ""
        try:
            target = self.implementation()
            reachable = True
            entry = getattr(target, "__name__", type(target).__name__)
        except Exception as exc:
            entry, error = (self.entry or ", ".join(self.solvers)), f"{type(exc).__name__}: {exc}"
        return {"family": self.name, "kind": self.kind, "status": self.status(), "reachable": reachable,
                "entry": entry, "error": error, "catalogue": list(self.catalogue), "note": self.note,
                "aliases": list(self.aliases)}


#: The table. One row per family the program names, plus the routes that already existed and back them.
_TABLE: tuple[Family, ...] = (
    Family("fdm", "pde", solvers=("fdm", "fdm3d", "elliptic1d_fdm", "eddy_current_fdm", "beam_bvp_fdm"),
           catalogue=("S1", "S13", "S14"),
           note="finite differences, 1-D to 3-D, plus the beam BVP and eddy-current variants"),
    Family("fem", "pde", solvers=("fem", "solid_fem", "nonlinear_beam_fem"), catalogue=("S2",),
           note="linear elements and the nonlinear beam/solid element; the P1 assembly is pinneapple_core.fem"),
    Family("fvm", "pde", solvers=("fvm", "darcy2d_fvm"), catalogue=("S3", "S26"),
           note="finite volumes, including the shallow-water solver with MUSCL reconstruction and an HLL flux"),
    Family("spectral", "pde", solvers=("spectral", "burgers3d_spectral"), catalogue=("S4", "S28"),
           note="Fourier pseudo-spectral"),
    Family("lbm", "pde", solvers=("lbm", "lbm_3d"), catalogue=("S5",),
           note="lattice Boltzmann D2Q9/D3Q19 with Smagorinsky LES"),
    Family("sph", "pde", solvers=("sph", "isph", "dfsph"), catalogue=("S6",),
           note="SPH/ISPH/DFSPH; the catalogue records it as untested, so a result from it has no reference behind it"),
    Family("meshless", "pde", solvers=("rbf_collocation",), catalogue=("S7",),
           note="meshfree radial-basis collocation (Kansa), and the X-TFC solvers under their own names"),
    Family("bem", "pde",
           note="no boundary-element implementation exists in this library and the catalogue holds no method for "
                "one; the families above are the ones a case can actually be run with"),
    Family("ode", "ode", entry="pinneapple_analysis.numerics.ode:rk4", catalogue=("S10",),
           note="explicit and implicit integrators, adaptive pairs, BDF and Radau IIA, with the measured order and "
                "the computed stability region in pinneapple_analysis.numerics.ode"),
    Family("dae", "ode", entry="pinneapple_analysis.numerics.ode:backward_euler",
           note="differential-algebraic problems are handled by index reduction into an ODE (the pendulum in "
                "Cartesian coordinates) rather than by a DAE integrator, and no catalogue method certifies it"),
    Family("eigenvalue", "eigen", entry="pinneapple_analysis.numerics.linalg:lanczos",
           note="power, inverse and Rayleigh-quotient iteration, Lanczos with Ritz values and a truncated SVD; "
                "exercised by their own tests, with no reference case in the catalogue"),
    Family("symbolic", "symbolic", entry="pinneapple_physics.symbolic_pde:pde_from_sympy", catalogue=("T12",),
           note="the symbolic PDE compiler and its gradient backends; the catalogue entry is the symbolic-regression "
                "training method, not this compiler"),
)

_BY_NAME: dict[str, Family] = {f.name: f for f in _TABLE}


def families() -> list[str]:
    """Every family name this table declares, including the absent ones."""
    return [f.name for f in _TABLE]


def family(name: str) -> Family:
    """One family by name. An unknown name lists what exists instead of raising a bare ``KeyError``."""
    key = str(name).strip().lower()
    if key not in _BY_NAME:
        raise FamilyUnknown(f"unknown family {name!r}; this table declares {families()}")
    return _BY_NAME[key]


def describe(name: str) -> dict[str, Any]:
    """The row for one family, with whether its entry point resolves and what the catalogue says."""
    return family(name).describe()


def table() -> list[dict[str, Any]]:
    """The whole table, in declaration order: the report the program asks the namespace to be able to give."""
    return [f.describe() for f in _TABLE]


def summary() -> dict[str, Any]:
    """Counts by status and by kind, so the gap is a number and not a paragraph."""
    rows = table()
    by_status: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + 1
    return {"families": len(rows), "reachable": sum(1 for r in rows if r["reachable"]),
            "by_status": dict(sorted(by_status.items())), "by_kind": dict(sorted(by_kind.items())),
            "unreachable": sorted(r["family"] for r in rows if not r["reachable"])}
