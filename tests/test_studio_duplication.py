"""Phase 32: the Studio consumes library APIs, and the audit that says so can detect when it does not.

A clean audit is worth nothing if the audit cannot fail, so half of these tests build a fake ``apps/`` tree with the
three shapes the module exists to find — an app that computes on its own, an app that copies a library function, and
an app that has no code — and check the verdict each one gets. Only then is the real tree's clean result evidence of
anything.
"""
from __future__ import annotations

import textwrap

import pytest

from pinneapple_studio.duplication import (
    MIN_BODY_NODES,
    audit_apps,
    fingerprint,
    markdown,
    problems,
    summary,
)

# A body long enough to pass the size floor, used both as "the library function" and as "the app's copy".
_LONG = """
def solve_things(a, b, n):
    total = 0.0
    values = []
    for i in range(n):
        step = (b - a) / max(n - 1, 1)
        x = a + i * step
        squared = x * x
        cubed = squared * x
        mixed = squared + cubed
        scaled = mixed * 2.0
        total += scaled
        values.append(total)
    mean = total / max(len(values), 1)
    spread = max(values) - min(values)
    return {"total": total, "mean": mean, "spread": spread}
"""


def _app(root, name: str, body: str) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "app.py").write_text(textwrap.dedent(body))


@pytest.fixture()
def fake_apps(tmp_path):
    """A tiny ``apps/`` tree with one of each shape."""
    root = tmp_path / "apps"
    _app(root, "delegating", """
        import numpy as np

        from pinneapple_core import fem

        def run(x):
            return fem.stiffness(np.zeros((2, 2)), [])
    """)
    _app(root, "alone", """
        import numpy as np

        def laplace_solve(n):
            a = np.zeros((n, n))
            for i in range(n):
                a[i, i] = 4.0
                a[i, (i + 1) % n] = -1.0
            return np.linalg.solve(a, np.ones(n))
    """)
    _app(root, "copying", _LONG.replace("solve_things", "my_solver"))
    (root / "static_only").mkdir()
    return root


def test_an_app_that_imports_the_library_delegates(fake_apps):
    audit = next(a for a in audit_apps(fake_apps, library={}) if a.app == "delegating")

    assert audit.status == "delegates"
    assert "pinneapple_core" in audit.library_modules


def test_an_app_that_computes_with_numpy_and_imports_nothing_is_caught(fake_apps):
    audit = next(a for a in audit_apps(fake_apps, library={}) if a.app == "alone")

    assert audit.status == "computes alone"
    assert "laplace_solve" in audit.numeric_functions
    assert audit.reason.startswith("1 numeric function")


def test_an_app_whose_function_is_the_library_function_is_caught(fake_apps):
    """The library side of the comparison is injected, so the test does not depend on the repo's own code."""
    library_body = textwrap.dedent(_LONG)
    tree = __import__("ast").parse(library_body)
    fn = next(node for node in __import__("ast").walk(tree) if isinstance(node, __import__("ast").FunctionDef))
    digest, size = fingerprint(fn)
    assert size >= MIN_BODY_NODES, "the fixture body has to clear the size floor to be comparable"

    audit = next(a for a in audit_apps(fake_apps, library={digest: ("pinneapple_x/solver.py", "solve_things")})
                 if a.app == "copying")

    assert audit.status == "duplicates"
    assert audit.duplicates[0].library_symbol == "solve_things"
    assert audit.duplicates[0].app_symbol == "my_solver"


def test_an_app_without_python_is_declared_rather_than_judged(fake_apps):
    audit = next(a for a in audit_apps(fake_apps, library={}) if a.app == "static_only")

    assert audit.status == "no code"
    assert "no Python" in audit.reason


def test_the_gate_names_the_apps_rather_than_counting_them(fake_apps):
    gate = problems(audit_apps(fake_apps, library={}))

    assert any(line.startswith("alone:") for line in gate)


def test_the_summary_counts_each_status(fake_apps):
    counted = summary(audit_apps(fake_apps, library={}))

    assert counted["apps"] == 4
    assert counted["computes_alone"] == ["alone"]
    assert counted["by_status"]["delegates"] == 1


# ── the repository as it is ─────────────────────────────────────────────────────────────────────────────
def test_no_app_in_this_repository_computes_on_its_own():
    audits = audit_apps()

    assert audits, "the audit found no apps at all, which would make the gate vacuous"
    assert [a.app for a in audits if a.status == "computes alone"] == []
    assert problems(audits) == []


def test_no_app_copies_a_library_function():
    counted = summary()

    assert counted["duplicates"] == 0
    assert counted["copying"] == []


def test_every_app_that_does_numerics_is_backed_by_the_repository():
    audits = audit_apps()
    doing_numerics = [a for a in audits if a.numeric_functions]

    assert doing_numerics, "no app does numerics, which would make the check vacuous"
    for audit in doing_numerics:
        assert audit.library_modules, f"{audit.app} computes and imports nothing from this repository"


def test_the_table_is_written_for_a_reader():
    text = markdown()

    assert text.startswith("# Do the apps duplicate the library?")
    assert "| app | status |" in text
