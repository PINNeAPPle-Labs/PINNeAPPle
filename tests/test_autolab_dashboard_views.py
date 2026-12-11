"""``pinneapple_autolab.dashboard``: a study that is not an aerodynamic campaign declares its own page (#1642).

``build_dashboard`` used to render one page for every study: the design-space template of drag, downforce and front
balance, around the car of the aero campaign. A study of any other quantity got a page full of dashes and no error,
which is how the globe-valve case showed "no force history recorded" for a valve. The page now takes ``views``,
``outputs`` and ``viewer_paths``, and says out loud when the template cannot draw what the ledger recorded.
"""
import base64
import json
import os
import re

import pytest

from pinneapple_autolab import AutonomousLab, Budget, FunctionSimulator, Limit, Mission
from pinneapple_autolab.dashboard import HERE, TEMPLATE_OUTPUTS, build_dashboard
from pinneapple_design.design_optimizer.study import Objective, Variable

# a 1x1 grey PNG: enough for the page to embed a real image
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def toy(p):
    """A study whose outputs are NOT the template's: the valve/heat-exchanger shape of the problem."""
    return {"t_out": 40 + 10 * p["a"], "dp": 2e4 + 5e3 * p["b"]}


def lab(folder):
    m = Mission("heat exchanger", "cool the process below its limit", [Variable("a", 0, 1), Variable("b", 0, 1)],
                [Objective("t_out")], [Limit("dp", lower_frac_of_baseline=0.0)], baseline={"a": 0.5, "b": 0.5},
                budget=Budget(6, 1), acceptance={"t_out": 0.03, "dp": 0.03})
    return AutonomousLab(m, FunctionSimulator(toy, ["t_out", "dp"]), str(folder), families=("gp",),
                         nsga_budget=100, n_pool=50)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A finished study with two recorded runs whose outputs are not the template's."""
    folder = tmp_path_factory.mktemp("study")
    run = lab(folder / "s")
    run.run(n_doe=3)
    return folder / "s"


def _png(tmp_path):
    p = tmp_path / "wall_thickness.png"
    p.write_bytes(PNG)
    return str(p)


def test_a_study_shows_its_own_figures_labels_outputs_and_viewers(finished, tmp_path):
    page = build_dashboard(
        str(finished), str(tmp_path / "d"),
        figures={"wall_thickness": _png(tmp_path)},
        views={"geo": ["wall_thickness"], "phy": ["wall_thickness"],
               "labels": {"wall_thickness": "wall thickness along the seat curtain"},
               "geo_sub": "geometry of the valve", "phy_sub": "solved fields of the valve"},
        outputs=[{"key": "t_out", "label": "outlet temperature", "unit": "degC"},
                 {"key": "dp", "label": "pressure drop", "unit": "Pa"}],
        viewer_paths={"time-series": "viewer_time_series.html"},
    )
    html = open(page, encoding="utf-8").read()
    assert "wall thickness along the seat curtain" in html          # the figure's own caption
    assert "data:image/png;base64," in html                          # the figure, embedded
    assert "outlet temperature" in html and "pressure drop" in html   # the study's own indicators, not drag
    assert "viewer_time_series.html" in html                         # a viewer the caller had already written
    assert "solved fields of the valve" in html                      # the section subtitle
    assert "warning" not in json.loads(re.search(r"const CFG = (\{.*?\});\n", html, re.S).group(1))


def test_without_views_the_template_still_renders(finished, tmp_path):
    """The default path is unchanged: no views, no error, the campaign's page as before."""
    page = build_dashboard(str(finished), str(tmp_path / "d"))
    html = open(page, encoding="utf-8").read()
    cfg = json.loads(re.search(r"const CFG = (\{.*?\});\n", html, re.S).group(1))
    assert cfg["views"] is None and cfg["outputs"] is None
    assert "Geometry" in html and "Decisions" in html and "const GEO_VIEWS" in html


def test_the_page_says_when_the_template_cannot_draw_the_study(finished, tmp_path):
    """The ledgers' outputs match none of OUT: a visible sentence, not a grid of dashes."""
    page = build_dashboard(str(finished), str(tmp_path / "d"))
    html = open(page, encoding="utf-8").read()
    cfg = json.loads(re.search(r"const CFG = (\{.*?\});\n", html, re.S).group(1))
    assert "design-space template" in cfg["warning"]
    assert 'id="warn"' in html and "renderWarning()" in html     # the element, and the call that fills it


def test_no_warning_when_the_outputs_are_the_template_ones_or_are_declared(tmp_path):
    state = {"ledger": {"runs": [{"id": "r1", "ok": True, "outputs": {"drag_N": 1.0, "downforce_N": 2.0}}]},
             "events": [], "summary": {}, "status": {}}
    html = open(build_dashboard(str(tmp_path / "s"), str(tmp_path / "d1"), state=state), encoding="utf-8").read()
    assert "design-space template" not in html

    state = {"ledger": {"runs": [{"id": "r1", "ok": True, "outputs": {"t_out": 40.0}}]},
             "events": [], "summary": {}, "status": {}}
    page = build_dashboard(str(tmp_path / "s"), str(tmp_path / "d2"), state=state,
                           outputs=[{"key": "t_out", "label": "outlet temperature", "unit": "degC"}])
    assert "design-space template" not in open(page, encoding="utf-8").read()


def test_python_and_the_template_agree_on_which_outputs_are_the_template_ones(tmp_path):
    """``TEMPLATE_OUTPUTS`` in Python and ``OUT`` in the page are one list: the warning must not drift from it."""
    html = open(os.path.join(HERE, "web", "dashboard.html"), encoding="utf-8").read()
    out = re.search(r"const OUT = \[(.*?)\];", html, re.S).group(1)
    assert tuple(re.findall(r'"([^"]+)"', out)) == tuple(TEMPLATE_OUTPUTS)
