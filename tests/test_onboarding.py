"""The first hour: doctor, recommend, card and new.

These are the four things a new user meets before any physics, so they are tested on what they
promise: the snippet ``card`` prints compiles, ``recommend`` answers the descriptions a person would
actually type (English and Portuguese), ``doctor`` reports rather than guesses, and a project from
``pp.new`` runs from any directory.
"""
from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_core.onboarding import catalog, cli, newproject
from pinneapple_core.onboarding.doctor import _check_package
from pinneapple_core.onboarding.doctor import profiles as doctor_profiles

# --------------------------------------------------------------------------- card


#: A sample that carries both states: what runs here without anything installed, what needs a solver
#: or a geometry, and a preset with no solver at all. Probing every preset would run every cheap
#: solver in the library (minutes); these five are enough to hold the contract.
SAMPLE = ("burgers_1d", "poisson_2d", "cpu_heatsink_thermal", "pipe_flow_3d", "transient_heat_3d")


def test_tagged_presets_with_their_own_geometry_are_runnable(checked_cards):
    """A preset whose tags map onto its own box or cylinder needs nothing from the user.

    ``pipe_flow_3d`` and ``transient_heat_3d`` bind their boundaries to named tags and are not in the
    set the classical solver covers; they used to be reported as unusable. ``pp.solve`` now sends the
    geometry the preset already declares (pde_environment/presets/tag_geometry.py).
    """
    for name in ("pipe_flow_3d", "transient_heat_3d"):
        card = checked_cards[name]
        assert card.available, f"{name}: {card.error}"
        assert card.geometry, name
        assert card.method == "pinn", name
        assert "no mesh needed" in card.snippet, name


def test_a_tagged_preset_trains_from_its_own_geometry():
    """The claim the card makes, trained for a handful of epochs: it really produces a field."""
    sol = pp.solve("transient_heat_3d", method="pinn", epochs=3)
    assert sol.info.get("geometry", "").startswith("box")
    values = sol.predict(np.array([[0.5] * len(sol.problem.coords)]))
    assert values.shape == (1, len(sol.problem.fields))


@pytest.fixture(scope="session")
def checked_cards():
    """The sample presets as cards, with runnability probed once for the whole test session."""
    return {name: pp.card(name) for name in SAMPLE}


def test_card_describes_a_preset_and_its_snippet_compiles():
    c = pp.card("burgers_1d")
    assert c.coordinates == ("x", "t") and c.fields == ("u",)
    assert c.method in ("analytic", "reference", "pinn")
    compile(c.snippet, "<card snippet>", "exec")
    assert "pp.solve('burgers_1d'" in c.snippet
    assert "burgers_1d" in str(c)


def test_every_preset_has_a_card_with_a_compilable_snippet():
    for card in catalog.catalogue():
        assert card.name and card.description, card.name
        assert card.coordinates, card.name
        compile(card.snippet, f"<card {card.name}>", "exec"), card.name


def test_a_preset_that_does_not_run_here_offers_a_program_that_does(checked_cards):
    """Every card either produces a field on this machine or hands over something the user can run."""
    unavailable = [c for c in checked_cards.values() if not c.available]
    assert unavailable, "the sample must contain a preset that does not run here"
    for c in unavailable:
        assert c.error, f"{c.name} is unavailable without saying why"
        assert c.fallback, f"{c.name} is unavailable and offers no alternative program"
        compile(c.fallback, f"<fallback {c.name}>", "exec")
    if unavailable:
        assert any("the same physics as" in c.fallback for c in unavailable)


def test_the_fallback_says_it_is_not_the_presets_own_geometry(checked_cards):
    for c in checked_cards.values():
        if c.fallback:
            assert "the same physics as" in c.fallback, c.name
            assert "on a box" in c.fallback, c.name


def test_card_unknown_name_lists_what_exists():
    with pytest.raises(KeyError) as e:
        pp.card("nope_not_a_preset")
    assert "nope_not_a_preset" in str(e.value)


def test_domains_cover_every_preset():
    grouped = catalog.domains()
    names = {n for group in grouped.values() for n in group}
    assert set(pp.list_presets()) <= names


def test_snippet_point_lies_inside_the_domain():
    """The point in the snippet must lie inside the preset's own bounds, or the program is not runnable."""
    for name in ("burgers_1d", "poisson_2d"):
        card = pp.card(name)
        point = card.snippet.split("np.array([[")[1].split("]]")[0]
        values = [float(v) for v in point.split(",")]
        assert len(values) == len(card.coordinates)
        for coord, value in zip(card.coordinates, values, strict=True):
            lo, hi = card.domain_bounds[coord]
            assert lo <= value <= hi, (name, coord, value, (lo, hi))


# --------------------------------------------------------------------- recommend

# The descriptions a user actually types, and the preset the catalogue should reach.
QUERIES = [
    ("heat sink cooled by a fan", "cpu_heatsink_thermal"),
    ("conducao de calor em uma aleta", "cpu_heatsink_thermal"),
    ("stress in a bracket under load", "linear_elasticity_3d_industry"),
    ("tensao em uma viga", "plane_stress_2d"),
    ("escoamento em tubulacao", "pipe_flow_3d"),
    ("pressure drop in a pipe", "pipe_flow_3d"),
    ("orbita de satelite", "kepler_two_body_orbit"),
    ("crack in a plate", "material_fracture_2d"),
    ("unsteady flow past a cylinder", "channel_flow_3d"),
]


@pytest.mark.parametrize("text,expected", QUERIES)
def test_recommend_reaches_the_expected_preset(text, expected):
    """The expected preset is the choice, or the closer match that was passed over for one that runs."""
    r = pp.recommend(text)
    assert expected in (r.preset, r.swapped_from), (
        f"{text!r} -> {r.preset} (swapped from {r.swapped_from}; wanted {expected}); matched {r.matched}")
    assert r.preset is not None


def test_recommend_only_offers_a_preset_that_runs_or_a_program_that_does():
    """The promise: what comes back can produce a field. Either the preset runs here, or the program
    is the same physics written so it runs anywhere, and the preset itself is never presented as
    ready."""
    for text, _ in QUERIES:
        r = pp.recommend(text)
        card = pp.card(r.preset)
        compile(r.snippet, f"<recommend {r.preset}>", "exec")
        if not card.available:
            assert r.snippet == card.fallback, text
            assert r.method == "pinn", text
            compile(r.snippet, f"<fallback {r.preset}>", "exec")


def test_recommend_explains_itself_and_prints_a_runnable_program():
    r = pp.recommend("heat sink cooled by a fan")
    assert r.matched and r.reason and r.confidence > 0
    compile(r.snippet, "<recommend snippet>", "exec")
    text = r.explain()
    for fragment in ("preset", "method", "sure", "run it now", "next"):
        assert fragment in text


def test_recommend_says_so_when_nothing_matches():
    r = pp.recommend("my foot hurts")
    assert r.preset is None and r.confidence == 0.0
    assert "no preset is close" in r.explain()
    compile(r.snippet, "<no match snippet>", "exec")


def test_recommend_prefers_training_when_the_user_asks_to_train():
    r = pp.recommend("train a PINN on steady heat conduction in 3d")
    assert r.method == "pinn"
    assert "epochs" in r.snippet


def test_recommend_needs_a_description():
    with pytest.raises(ValueError):
        pp.recommend("   ")


def test_recommend_model_is_always_in_the_registry():
    for text, _ in QUERIES:
        assert pp.recommend(text).model in pp.list_models()


def test_recommend_discloses_dimension_and_physics_mismatch_for_issue_3644():
    query = "3-D turbulent turbine blade at Re 2e6, surface pressure distribution"
    r = pp.recommend(query)
    assert r.preset is not None
    card = catalog.card(r.preset, with_related=False, check=False)
    spec = pp.get_preset(r.preset)
    if card.spatial_dim != 3:
        assert r.confidence <= 0.35
        assert any("dimension mismatch" in n and "3-D" in n for n in r.notes)
        assert "dimension mismatch" in r.explain()
        assert "capped due to constraint mismatch" in r.explain()
    if "euler" in str(getattr(spec.pde, "kind", "")):
        assert r.confidence <= 0.45
        assert any("physics mismatch" in n and "inviscid" in n.lower() for n in r.notes)
        assert "physics mismatch" in r.explain()


@pytest.mark.parametrize(("query", "expected_dim"), [
    ("2-D stress in a bracket", 2),
    ("2-D flow past a cylinder", 2),
    ("3-D airflow in a data centre", 3),
    ("3-D turbulent compressor blade at Re 2e6, surface pressure distribution", 3),
    ("escoamento tridimensional em tubulacao", 3),
    ("tensao bidimensional em uma placa", 2),
])
def test_recommend_respects_explicit_spatial_dimension(query, expected_dim):
    r = pp.recommend(query)
    assert r.preset is not None
    card = catalog.card(r.preset, with_related=False, check=False)
    assert card.spatial_dim == expected_dim, (query, r.preset, card.spatial_dim, r.notes)
    assert not any("dimension mismatch" in n for n in r.notes)
    if "turbulent" in query and "euler" in str(getattr(pp.get_preset(r.preset).pde, "kind", "")):
        assert r.confidence <= 0.45
        assert any("physics mismatch" in n for n in r.notes)


@pytest.mark.parametrize(("query", "requested_dim"), [
    ("4-D Navier-Stokes flow", 4),
    ("2-D heat conduction in a plate", 2),
])
def test_recommend_caps_confidence_when_no_matching_dimension_exists(query, requested_dim):
    r = pp.recommend(query)
    assert r.preset is not None
    card = catalog.card(r.preset, with_related=False, check=False)
    assert card.spatial_dim != requested_dim
    assert r.confidence <= 0.35
    assert any(f"requested {requested_dim}-D" in n and f"is {card.spatial_dim}-D" in n for n in r.notes)
    assert "dimension mismatch" in r.explain()


def test_recommend_runnable_fallback_does_not_bypass_dimension_constraint(monkeypatch):
    import importlib

    recommend_mod = importlib.import_module("pinneapple_core.onboarding.recommend")

    monkeypatch.setattr(
        recommend_mod,
        "runnable",
        lambda name: catalog.card(name, with_related=False, check=False).spatial_dim != 3,
    )
    r = pp.recommend("3-D airflow in a data centre")
    assert r.preset is not None
    assert catalog.card(r.preset, with_related=False, check=False).spatial_dim == 3
    assert r.swapped_from is None


def test_recommend_ignores_negated_ambiguous_or_numeric_dimensions():
    from pinneapple_core.onboarding.recommend import _requested_spatial_dim

    assert _requested_spatial_dim("steady heat conduction without 3-D effects") is None
    assert _requested_spatial_dim("not a 2-D problem, steady heat conduction") is None
    assert _requested_spatial_dim("heat conduction, maybe 2-D or 3-D") is None
    assert _requested_spatial_dim("2-D or 3-D flow") is None
    assert _requested_spatial_dim("2-D and 3-D models") is None
    assert _requested_spatial_dim("neither 2-D nor 3-D") is None
    assert _requested_spatial_dim("turbulent blade at Re 2e6, 2.5 m chord") is None
    assert _requested_spatial_dim("3 days of simulation") is None
    assert _requested_spatial_dim("2.3 D value") is None
    assert _requested_spatial_dim("instead of 2-D, model 3-D stress in a bracket") == 3
    assert _requested_spatial_dim("not a fully 2-D problem; model 3-D stress in a civil shelf bracket") == 3
    assert _requested_spatial_dim("not 2-D, but 3-D") == 3
    assert _requested_spatial_dim("not 3-D, but 2-D") == 2
    assert _requested_spatial_dim("not 2-D; use 3-D") == 3
    assert _requested_spatial_dim("3-D rather than 2-D") == 3
    assert _requested_spatial_dim("3-D model, not 2-D") == 3
    assert _requested_spatial_dim("no boundary layer in 3-D flow") == 3
    assert _requested_spatial_dim("without viscosity in 2-D flow") == 2
    assert _requested_spatial_dim("3 D turbulent flow") == 3
    assert _requested_spatial_dim("3D+t transient heat") == 3
    assert _requested_spatial_dim("two-dimensional elasticity") == 2

    for query in (
        "steady heat conduction without 3-D effects",
        "not a 2-D problem, steady heat conduction",
        "heat conduction, maybe 2-D or 3-D",
    ):
        r = pp.recommend(query)
        assert not any("dimension mismatch" in n for n in r.notes)

    bracket = pp.recommend("not a fully 2-D problem; model 3-D stress in a civil shelf bracket")
    assert bracket.preset is not None
    assert catalog.card(bracket.preset, with_related=False, check=False).spatial_dim == 3
    assert not any("dimension mismatch" in n for n in bracket.notes)

    spaced = pp.recommend("3 D turbulent compressor blade at Re 2e6, surface pressure distribution")
    assert spaced.preset is not None
    assert catalog.card(spaced.preset, with_related=False, check=False).spatial_dim == 3
    assert spaced.confidence <= 0.45
    assert any("physics mismatch" in n for n in spaced.notes)


def test_recommend_handles_negated_viscosity_and_turbulence():
    from pinneapple_core.onboarding.recommend import _requests_viscous_flow

    assert _requests_viscous_flow("viscous 2-D flow") is True
    assert _requests_viscous_flow("turbulent flow") is True
    assert _requests_viscous_flow("flow with viscosity") is True
    assert _requests_viscous_flow("viscous flow with no heat transfer") is True
    assert _requests_viscous_flow("turbulent flow with no pressure data") is True
    assert _requests_viscous_flow("viscous laminar flow with no turbulence") is True
    assert _requests_viscous_flow("not inviscid; include viscosity") is True
    assert _requests_viscous_flow("free stream turbulence") is True
    assert _requests_viscous_flow("viscous or turbulent flow") is True
    assert _requests_viscous_flow("inviscid 2-D flow with no viscosity") is False
    assert _requests_viscous_flow("2-D flow without viscosity") is False
    assert _requests_viscous_flow("non-viscous flow") is False
    assert _requests_viscous_flow("zero viscosity flow") is False
    assert _requests_viscous_flow("flow with no turbulence") is False
    assert _requests_viscous_flow("inviscid flow, no boundary layer") is False
    assert _requests_viscous_flow("2-D flow with no viscosity or turbulence") is False
    assert _requests_viscous_flow("sem viscosidade") is False
    assert _requests_viscous_flow("nao viscoso") is False

    inviscid = pp.recommend("inviscid 2-D compressor cascade flow with no viscosity")
    assert inviscid.preset is not None
    assert catalog.card(inviscid.preset, with_related=False, check=False).spatial_dim == 2
    assert "euler" in str(getattr(pp.get_preset(inviscid.preset).pde, "kind", ""))
    assert not any("physics mismatch" in n for n in inviscid.notes)
    assert not any("dimension mismatch" in n for n in inviscid.notes)


# ------------------------------------------------------------------------ doctor


def test_doctor_reports_and_finds_nothing_missing_on_the_core_profile():
    report = pp.doctor("start", verbose=False)
    assert report.ok, [c.name for c in report.failures]
    assert any(c.name == "pinneapple" for c in report.checks)


def test_doctor_json_round_trips():
    report = pp.doctor("start", verbose=False)
    payload = report.as_dict()
    assert payload["profile"] == "start" and isinstance(payload["checks"], list)
    assert all({"name", "ok", "detail", "fix", "required"} <= set(c) for c in payload["checks"])


_PACKAGE_DIR = Path(pp.__file__).resolve().parent


def _editable(root: Path) -> str:
    return json.dumps({"url": root.as_uri(), "dir_info": {"editable": True}})


class _Distribution:
    """Stands in for a distribution installed in ``site``, carrying only ``direct_url.json``."""

    def __init__(self, direct_url: str | None, site: Path = _PACKAGE_DIR.parent):
        self._direct_url = direct_url
        self._site = site

    def read_text(self, filename: str) -> str | None:
        assert filename == "direct_url.json"
        return self._direct_url

    def locate_file(self, path: str) -> Path:
        return self._site / path


def _package_detail(monkeypatch, dist: _Distribution) -> str:
    monkeypatch.setattr("importlib.metadata.distribution", lambda name: dist)
    check = _check_package()
    assert check.ok, check.detail
    return check.detail.removeprefix(f"v{pp.__version__}")


@pytest.mark.parametrize(("direct_url", "note"), [
    (_editable(_PACKAGE_DIR.parent), " (editable install)"),
    ('{"url": "file:///src", "dir_info": {}}', ""),
    (None, ""),
])
def test_doctor_reads_the_install_kind_from_the_distribution(monkeypatch, direct_url, note):
    assert _package_detail(monkeypatch, _Distribution(direct_url)) == note


@pytest.mark.parametrize("direct_url", [
    "",
    "{not json",
    "[]",
    '{"dir_info": []}',
    '{"dir_info": {"editable": true}}',
    _editable(_PACKAGE_DIR.parent).replace("true", '"false"'),
    _editable(_PACKAGE_DIR.parent).replace("file://", "https://example.com"),
    _editable(_PACKAGE_DIR.parent).replace("file://", "file://example.com"),
])
def test_doctor_does_not_fail_the_import_over_unreadable_metadata(monkeypatch, direct_url):
    note = _package_detail(monkeypatch, _Distribution(direct_url))
    assert note == " (install kind unknown: unreadable metadata)"


@pytest.mark.parametrize("editable", [True, False])
def test_doctor_does_not_describe_another_installed_copy(monkeypatch, tmp_path, editable):
    dist = _Distribution(_editable(tmp_path) if editable else None, site=tmp_path)
    assert _package_detail(monkeypatch, dist) == " (source tree, not the installed copy)"


def test_doctor_does_not_call_a_source_tree_an_install(monkeypatch):
    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.distribution", not_installed)
    check = _check_package()
    assert check.ok
    assert check.detail == f"v{pp.__version__} (source tree, not installed: PYTHONPATH=src)"


def test_doctor_names_a_directory_that_shadows_the_package(monkeypatch, tmp_path):
    shadow = types.ModuleType("pinneapple")
    shadow.__file__ = None
    shadow.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "pinneapple", shadow)
    check = _check_package()
    assert check.ok is False
    assert "namespace package" in check.detail
    assert str(tmp_path) in check.detail
    assert check.fix


def test_doctor_rejects_an_unknown_profile():
    with pytest.raises(ValueError) as e:
        pp.doctor("astrology", verbose=False)
    assert "astrology" in str(e.value)


def test_doctor_profiles_are_the_documented_ones():
    assert set(doctor_profiles()) == {"start", "cfd", "research", "enterprise", "gpu", "all"}


def test_doctor_never_claims_a_check_it_did_not_run():
    """A check that cannot run is ``None``, not ``ok``: an unverified installation is not a pass."""
    for check in pp.doctor("start", verbose=False).checks:
        assert check.ok in (True, False, None)
        if check.ok is False:
            assert check.fix, f"{check.name} failed without telling the user how to fix it"


# --------------------------------------------------------------------------- new


def test_new_plan_writes_one_entry_point_and_a_case_file_per_template():
    for template, entry in (("plain", "run.py"), ("research", "study.py"), ("cfd", "sweep.py")):
        spec = newproject.plan("demo", template=template, preset="poisson_2d")
        assert entry in spec["files"]
        assert "case.yaml" in spec["files"] and "README.md" in spec["files"]
        for name, content in spec["files"].items():
            if name.endswith(".py"):
                compile(content, f"<{template}/{name}>", "exec")


def test_new_refuses_a_name_that_is_not_a_slug(tmp_path):
    with pytest.raises(ValueError):
        pp.new("Not A Slug", dir=str(tmp_path), verbose=False)


def test_new_refuses_to_overwrite(tmp_path):
    pp.new("demo", dir=str(tmp_path), verbose=False)
    with pytest.raises(FileExistsError):
        pp.new("demo", dir=str(tmp_path), verbose=False)


def test_generated_project_runs_from_any_directory(tmp_path):
    """The promise of the template: one command, from anywhere, and a field at the end."""
    pp.new("demo", dir=str(tmp_path), template="plain", preset="poisson_2d", verbose=False)
    project = tmp_path / "demo"
    assert (project / "case.yaml").exists()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    result = subprocess.run([sys.executable, str(project / "run.py")], cwd=elsewhere,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (project / "results" / "solution.npz").exists()
    assert (project / "results" / "report.md").exists()
    data = np.load(project / "results" / "solution.npz")
    assert data["values"].size and data["X"].shape[1] == 2


def test_research_project_records_metrics_with_their_unit_and_how(tmp_path):
    pp.new("study", dir=str(tmp_path), template="research", preset="burgers_1d", verbose=False)
    result = subprocess.run([sys.executable, str(tmp_path / "study" / "study.py")],
                            cwd=str(tmp_path), capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    import json

    payload = json.loads((tmp_path / "study" / "results" / "metrics.json").read_text())
    assert payload["preset"] == "burgers_1d"
    assert payload["metrics"]
    for metric in payload["metrics"]:
        assert metric["unit"] is not None and metric["how"], metric


# --------------------------------------------------------------------------- cli


def test_cli_lists_the_four_commands():
    assert cli.main([]) == 2
    assert cli.main(["--help"]) == 0


def test_cli_card_and_recommend_exit_zero(capsys):
    assert cli.main(["card", "burgers_1d"]) == 0
    assert "burgers_1d" in capsys.readouterr().out
    assert cli.main(["recommend", "heat sink cooled by a fan"]) == 0
    assert "cpu_heatsink_thermal" in capsys.readouterr().out


def test_cli_card_json_is_machine_readable(capsys):
    import json

    assert cli.main(["card", "burgers_1d", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "burgers_1d" and payload["fields"] == ["u"]


def test_cli_doctor_quiet_uses_the_exit_code():
    assert cli.main(["doctor", "start", "-q"]) == 0


def test_cli_recommend_without_text_is_a_usage_error(capsys):
    assert cli.main(["recommend"]) == 2


def test_cli_new_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["new", "demo", "--dry-run"]) == 0
    assert not (tmp_path / "demo").exists()
    assert "would create" in capsys.readouterr().out

# ------------------------------------------------------------------ the preset set

def test_most_presets_produce_a_field_without_extra_work():
    """A floor under the onboarding promise, checked without running any solver.

    Before the preset geometry was wired into ``pp.solve``, 15 of 72 presets could produce a field
    here. The number is not the point; that it must not silently fall back is. This counts what the
    library can reach today: a closed form, a solver this machine has, or a preset geometry it can
    train with.
    """
    from pinneapple_core.onboarding import catalog as catalog_mod
    from pinneapple_physics.solving import analytic_for

    names = pp.list_presets()
    reachable = [n for n in names
                 if analytic_for(n)
                 or catalog_mod.solver_available(catalog_mod._solver_of(n))
                 or catalog_mod.trainable(n)]
    assert len(reachable) >= 60, f"only {len(reachable)} of {len(names)} presets are reachable"


def test_a_preset_knows_which_preset_it_is():
    """The solver needs the registry key to find a preset's geometry fixtures."""
    spec = pp.get_preset("poisson_2d")
    assert spec.problem_id == "poisson_2d"
    assert spec.meta["preset"] == "poisson_2d"
    spec = pp.get_preset("burgers_1d", nu=0.02)          # with arguments, still identifiable
    assert spec.problem_id == "burgers_1d"
    problem = pp.PhysicalProblem.from_preset("transient_heat_3d")
    assert problem.to_pde_spec().meta["preset"] == "transient_heat_3d"
