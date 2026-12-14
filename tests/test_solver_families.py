"""Phase 08: one namespace over every discretisation family, with what the catalogue says about each.

The criterion is not "there is a dict of names". It asks that the families be **reachable** -- an entry point that
resolves, not a label -- and that each carry its **catalogue status**, which is the only place in this project that
decides the word *validated*. The tests therefore check three things a hand-written table could fake and this one
cannot:

* every family that is not declared absent resolves to a real class or function (the registry is imported and the
  name looked up, so a solver whose module stopped importing shows up here);
* the status comes from ``pinneapple_catalog.method_status`` and takes the *weakest* of the methods behind the
  family, so one untested member cannot be averaged away by validated neighbours;
* a family with no implementation (BEM) says ``absent`` with a reason instead of resolving to something else, and
  a family with no catalogue entry says ``not catalogued`` instead of borrowing the word.
"""
from __future__ import annotations

import pytest

from pinneapple_solvers.families import (
    STATUS_ORDER,
    Family,
    FamilyAbsent,
    FamilyUnknown,
    describe,
    families,
    family,
    summary,
    table,
)


# ── the table ───────────────────────────────────────────────────────────────────────────────────────────
def test_every_family_the_program_names_is_in_the_table():
    declared = set(families())

    assert declared >= {"fem", "fvm", "fdm", "bem", "sph", "lbm", "spectral", "meshless",
                        "ode", "dae", "eigenvalue", "symbolic"}


def test_every_reachable_family_resolves_to_a_class_or_a_function():
    for row in table():
        if row["family"] == "bem":
            continue
        assert row["reachable"], f"{row['family']} does not resolve: {row['error']}"
        assert row["entry"] not in ("", None)


def test_the_pde_families_resolve_to_registered_solver_classes():
    from pinneapple_simulation.numerical_solvers.base import SolverBase

    for name in ("fdm", "fem", "fvm", "lbm", "spectral", "sph", "meshless"):
        target = family(name).implementation()
        assert isinstance(target, type) and issubclass(target, SolverBase), name


def test_the_non_pde_families_resolve_to_callables():
    for name in ("ode", "dae", "eigenvalue", "symbolic"):
        assert callable(family(name).implementation()), name


def test_an_unknown_family_lists_what_exists():
    with pytest.raises(FamilyUnknown, match="this table declares"):
        family("finite-element-disco")


def test_a_family_name_is_case_and_space_insensitive():
    assert family("  FEM ").name == "fem"


# ── what the catalogue says ────────────────────────────────────────────────────────────────────────────
def test_the_status_is_the_one_the_catalogue_records():
    from pinneapple_catalog.methods import method_status

    known = method_status()

    assert describe("fem")["status"] == known["S2"]["status"] == "validated"
    assert describe("lbm")["status"] == known["S5"]["status"] == "validated"


def test_the_family_takes_the_weakest_status_of_the_methods_behind_it():
    """One untested member makes the family untested: averaging it away is how a gap becomes invisible."""
    mixed = Family("mixed", "pde", solvers=("fem",), catalogue=("S2", "S6"))     # validated + untested
    assert mixed.status() == "untested"

    assert Family("worst", "pde", solvers=("fem",), catalogue=("S6", "S2")).status() == "untested"
    assert STATUS_ORDER.index("untested") > STATUS_ORDER.index("validated")


def test_sph_reports_the_unflattering_status_the_catalogue_gives_it():
    from pinneapple_catalog.methods import method_status

    assert method_status()["S6"]["status"] == "untested"
    assert describe("sph")["status"] == "untested"


def test_a_family_without_a_catalogue_entry_says_so_instead_of_borrowing_a_word():
    assert describe("eigenvalue")["status"] == "not catalogued"
    assert describe("dae")["status"] == "not catalogued"


# ── the family that is not there ───────────────────────────────────────────────────────────────────────
def test_bem_is_declared_absent_with_a_reason_rather_than_resolving_to_a_neighbour():
    row = describe("bem")

    assert row["status"] == "absent"
    assert row["reachable"] is False
    assert "no boundary-element implementation" in row["note"]

    with pytest.raises(FamilyAbsent, match="declared absent"):
        family("bem").implementation()


def test_an_absent_family_is_still_listed():
    assert "bem" in families()


# ── the summary ────────────────────────────────────────────────────────────────────────────────────────
def test_the_summary_counts_the_gap_instead_of_describing_it():
    counted = summary()

    assert counted["families"] == len(families())
    assert counted["reachable"] == counted["families"] - 1
    assert counted["unreachable"] == ["bem"]
    assert counted["by_status"]["absent"] == 1
    assert counted["by_status"]["validated"] >= 5
    assert set(counted["by_kind"]) == {"pde", "ode", "eigen", "symbolic"}


def test_the_namespace_exposes_the_table():
    import pinneapple as pp

    assert pp.solvers.families() == families()
    assert pp.solvers.describe("sph")["status"] == "untested"
    assert pp.solvers.FamilyAbsent is FamilyAbsent
    assert pp.solvers.summary()["unreachable"] == ["bem"]


def test_a_solver_that_stopped_importing_shows_up_as_unreachable():
    """A family whose module fails to import is reported, not silently dropped from the table."""
    broken = Family("broken", "pde", entry="pinneapple_solvers._no_such_module:thing")

    row = broken.describe()

    assert row["reachable"] is False
    assert "ModuleNotFoundError" in row["error"]
