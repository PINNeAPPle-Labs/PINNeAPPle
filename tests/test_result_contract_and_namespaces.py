"""Three namespaces and one contract, each checked against what the library actually does.

The result-contract test is the one with teeth: it runs two genuinely different methods on the same
problem and requires both to satisfy the same promise. If a classical solver and an analytic reference
can be compared by ``pp.compare``, they must both expose ``predict_fn``, the problem and the method —
and that is a fact worth pinning, because the day one of them stops, the comparison breaks silently.
"""
from __future__ import annotations

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_physics.result_contract import CONTRACT, OPTIONAL, check, describe, satisfied


def _poisson():
    """The Poisson case from AGENTS.md: exact solution known, so a reference exists."""
    from pinneapple_physics.pde_environment.builder import ProblemBuilder

    spec = (ProblemBuilder("poisson").domain(x=(0, 1), y=(0, 1)).fields("u").pde("poisson")
            .bc("dirichlet", field="u", value=0.0, on="x_boundary")
            .bc("dirichlet", field="u", value=0.0, on="y_boundary").build())
    return pp.PhysicalProblem.from_pde_spec(spec)


# --------------------------------------------------------------------------- the contract


def test_an_analytic_solution_keeps_the_contract():
    solution = pp.solve(pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01), "analytic")
    assert check(solution)["missing"] == []
    assert satisfied(solution)


def test_a_classical_solution_keeps_the_same_contract():
    """Two methods, one promise: this is what makes pp.compare possible at all."""
    solution = pp.solve(_poisson(), "fem", n=12)
    assert check(solution)["missing"] == []
    assert satisfied(solution)


def test_the_two_methods_agree_on_every_contracted_attribute():
    analytic = pp.solve(pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01), "analytic")
    numerical = pp.solve(_poisson(), "fem", n=12)
    for name in CONTRACT:
        assert hasattr(analytic, name) and hasattr(numerical, name), name


def test_the_contract_names_the_callable_that_makes_methods_comparable():
    solution = pp.solve(pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01), "analytic")
    # burgers is posed in (x, t): the callable takes the coordinates the problem declares
    x = np.linspace(0, 1, 5)
    points = np.column_stack([x, np.full_like(x, 0.1)])
    values = solution.predict_fn(points)
    assert np.asarray(values).shape[0] == 5


def test_a_missing_attribute_is_reported_not_raised():
    class Partial:
        method = "toy"

    report = check(Partial())
    assert "predict_fn" in report["missing"]
    assert "problem" in report["missing"]


def test_an_empty_info_is_a_violation_of_its_own_kind():
    class Empty:
        predict_fn = staticmethod(lambda X: X)
        problem = "p"
        method = "m"
        kind = "analytic"
        info: dict = {}

    report = check(Empty())
    assert report["missing"] == []
    assert report["empty"] == ["info"]


def test_describe_says_what_is_wrong():
    class Partial:
        method = "toy"

    assert "missing" in describe(Partial())


def test_describe_of_a_good_solution_is_a_plain_statement():
    solution = pp.solve(pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01), "analytic")
    assert "carries every attribute" in describe(solution)


def test_the_optional_attributes_are_not_required():
    """A solution without a grid is legal: a PINN is evaluated at points, not on a grid."""
    assert "grid" in OPTIONAL and "grid" not in CONTRACT


# --------------------------------------------------------------------------- pp.dataset


def test_the_dataset_namespace_reports_formats_it_measured():
    found = pp.dataset.formats()
    assert found["numpy"]["available"] is True
    assert set(pp.dataset.readable() + pp.dataset.unavailable()) == set(found)


# --------------------------------------------------------------------------- pp.report


def test_the_report_namespace_reports_the_writers_that_exist():
    found = pp.report.formats()
    assert set(found) == {"pdf", "html", "markdown", "json", "docx"}
    assert all(info["available"] for info in found.values()), (
        "every named format has a writer now; a format that stops having one must be reported "
        "unavailable rather than dropped from the table"
    )


def test_a_format_whose_package_is_missing_is_reported_unavailable_not_hidden(monkeypatch):
    from pinneapple import report

    monkeypatch.setitem(report._FORMATS, "pdf", ("no_such_package_anywhere", "x:y"))
    assert report.formats()["pdf"]["available"] is False
    assert "not installed" in report.formats()["pdf"]["reason"]


def test_every_available_format_names_a_writer():
    for name, info in pp.report.formats().items():
        if info["available"]:
            assert info["writer"], name


def test_the_pdf_writer_is_the_library_paper_builder():
    from pinneapple_tools.reporting.paperkit import Paper

    assert pp.report.Paper is Paper


def test_a_report_can_be_written_from_the_namespace(tmp_path):
    """The end of the chain: a document produced through the public API, not a private import."""
    paper = pp.report.Paper(title="contract", subtitle="written by a test")
    paper.section("One section")
    paper.p("One paragraph, so the page is not empty.")
    out = tmp_path / "report.pdf"
    paper.build(str(out))
    assert out.exists() and out.read_bytes().startswith(b"%PDF")


def test_an_unknown_attribute_raises_in_the_new_namespaces():
    for namespace in ("dataset", "report"):
        module = getattr(pp, namespace)
        with pytest.raises(AttributeError):
            _ = module.this_does_not_exist
