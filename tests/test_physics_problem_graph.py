"""Profiles read from the case (issue #455) and the problem knowledge graph with its justified decisions (#458).

Every expected value here comes from the case's own numbers: the Burgers envelope from the training parameters the
issue names, the pipe regime from Re = U D / nu, and the rejections from the assumption the catalogue marks violated.
"""
import math

import pytest

from pinneapple_lab.store import LabStore
from pinneapple_physics.pde_environment.spec import PDETermSpec
from pinneapple_physics.physical_problem import Parameter, PhysicalProblem, Quantity
from pinneapple_physics.physics_audit import (
    ASSUMPTIONS,
    CASE_EQUATIONS,
    EQUATIONS,
    VALID,
    VIOLATED,
    ModelProfile,
    ProblemGraph,
    audit_assumptions,
    justify_decisions,
    profile_features,
    profile_from_problem,
    profile_from_run,
)
from pinneapple_physics.physics_audit.problem_graph import MESH_STRATEGIES, TURBULENCE_MODELS

BURGERS = ["nu"]          # the only physical parameter the burgers_1d preset carries


def pipe_problem(velocity: float = 1.2, *, quantity: bool = False, nu: float = 1e-6) -> PhysicalProblem:
    """Water in a 50 mm pipe: Re = U D / nu = 6e4 at the default velocity (rounded: 1.2 * 0.05 / 1e-6)."""
    return PhysicalProblem(
        name="pipe_water",
        coords=("x", "y"),
        fields=("u", "v", "p"),
        pde=PDETermSpec(kind="navier_stokes_incompressible", fields=("u", "v", "p"), coords=("x", "y"), params={}),
        quantities=(Quantity("pressure_drop", "Pa"),) if quantity else (),
        parameters={"D": Parameter("D", 0.05, "m"), "U": Parameter("U", velocity, "m/s"),
                    "nu": Parameter("nu", nu, "m^2/s")},
        domain_bounds={"x": (0.0, 1.0), "y": (0.0, 0.05)},
    )


# ----------------------------------------------------------------------------------------------- #455: profiles
def test_burgers_pinn_profile_comes_from_the_problem_not_from_hand():
    problem = PhysicalProblem.from_preset("burgers_1d")
    profile = ModelProfile.from_problem(
        problem, family="PINN", training_params=[{"nu": 0.005}, {"nu": 0.01}, {"nu": 0.02}])

    assert profile.family == "PINN"
    assert profile.equations == ("advection-diffusion",)
    assert [a.name for a in profile.assumptions] == ["advection_dominated"]
    assert profile.mechanisms == ("advective transport, sharp fronts", "diffusive smoothing")
    assert profile.envelope.ranges == {"nu": (0.005, 0.02)}
    assert profile.envelope.samples.shape == (3, 1)
    assert "advection-diffusion" in profile.notes and "academics.py" in profile.notes

    # and the audit has everything it needs: the case is inside the envelope and advection-dominated (Pe = 200)
    features, derived = profile_features(problem)
    assert features["Pe"] == pytest.approx(200.0)
    assert "field range" in derived["Pe"]["rule"] and "span of coordinate x" in derived["Pe"]["rule"]
    audit = audit_assumptions(profile, features)
    assert audit.status == VALID
    assert audit.envelope["inside"] is True


def test_burgers_profile_outside_its_envelope_and_regime_is_violated():
    problem = PhysicalProblem.from_preset("burgers_1d", nu=0.5)       # Pe = 2 * 1 / 0.5 = 4
    profile = ModelProfile.from_problem(problem, training_params=[{"nu": 0.005}, {"nu": 0.01}], family="PINN")
    features, _ = profile_features(problem)
    audit = audit_assumptions(profile, features)
    assert features["Pe"] == pytest.approx(4.0)
    assert audit.status == VIOLATED
    assert [c.name for c in audit.violated] == ["advection_dominated"]
    assert audit.envelope["inside"] is False


def test_every_case_equation_maps_to_the_equations_table_and_cites_its_source():
    assert CASE_EQUATIONS, "the mapping table is empty"
    for key, case in CASE_EQUATIONS.items():
        assert case.source, f"{key} has no source"
        if case.equation is not None:
            assert case.equation in EQUATIONS, f"{key} -> {case.equation!r} is not in EQUATIONS"
        for extra in case.extra_assumptions:
            assert extra in ASSUMPTIONS, f"{key} declares an assumption the catalogue does not have: {extra}"


def test_preset_names_and_pde_kinds_both_reach_the_mapping():
    heat = profile_from_problem(PhysicalProblem.from_preset("transient_heat_3d"), family="PINN")
    assert heat.equations == ("heat equation (constant k)",)
    assert [a.name for a in heat.assumptions] == ["constant_properties"]

    solid = profile_from_problem(PhysicalProblem.from_preset("plane_stress_2d"))
    assert solid.equations == ("linear elasticity",)
    assert {a.name for a in solid.assumptions} == {"small_strain", "linear_elastic"}

    fluid = profile_from_problem(PhysicalProblem.from_preset("ns_incompressible_2d"))
    assert fluid.equations == ("incompressible Navier-Stokes",)
    assert {a.name for a in fluid.assumptions} == {"incompressible", "continuum"}


def test_a_case_the_knowledge_base_does_not_cover_says_so_instead_of_guessing():
    problem = PhysicalProblem.from_preset("kepler_two_body_orbit")
    profile = ModelProfile.from_problem(problem)
    assert profile.equations == () and profile.assumptions == ()
    assert "no equation family" in profile.notes

    # a preset whose physics the catalogue would mis-describe is mapped to nothing, with the reason
    case = CASE_EQUATIONS["steam_pipe_insulation"]
    assert case.equation is None and "lambda(T)" in case.source


def test_profile_from_run_reads_the_lab_store(tmp_path):
    store = LabStore(str(tmp_path))
    for k, nu in enumerate((0.005, 0.01, 0.02)):
        store.index_run({"run_id": f"r{k}", "experiment": "burgers_pinn", "version": "1", "status": "completed",
                         "started": 1.0, "finished": 2.0, "seconds": 1.0, "tags": [],
                         "params": {"nu": nu, "epochs": 500, "seed": k, "preset": "burgers_1d",
                                    "architecture": "pinn"}}, {"rel_l2": 0.01}, {})
    profile = profile_from_run(store.get("r1"), store=store)
    assert profile.name == "burgers_pinn/r1"
    assert profile.family == "pinn"
    assert profile.equations == ("advection-diffusion",)
    assert profile.envelope.ranges == {"nu": (0.005, 0.02)}       # the sweep, not the last run
    assert "3 completed run(s)" in profile.notes
    assert "epochs" in profile.notes and "seed" in profile.notes  # the knobs it left out, named

    alone = profile_from_run(store.get("r1"))                     # no store: this run only, and it says so
    assert alone.envelope.ranges == {"nu": (0.01, 0.01)}
    assert "no store was given" in alone.notes


def test_profile_from_run_rejects_samples_that_do_not_share_their_features():
    with pytest.raises(ValueError, match="do not all carry"):
        profile_from_run({"run_id": "r", "experiment": "e", "params": {}},
                         training_params=[{"nu": 0.01}, {"Re": 1e4}])


# ----------------------------------------------------------------------------------------------- #458: the graph
def test_pipe_graph_reads_the_regime_from_the_case_numbers():
    graph = ProblemGraph.from_problem(pipe_problem())
    assert graph.features["Re"] == pytest.approx(6e4)
    assert "regime_features with velocity from parameter U" in graph.derived["Re"]["rule"]
    assert graph.case_equations == ("incompressible Navier-Stokes",)
    assert graph.family == "fluid"

    active = {p["phenomenon"]: p["status"] for p in graph.phenomena}
    assert active["turbulence"] == "ACTIVE"
    assert graph.status_of("laminar") == VIOLATED
    assert graph.required_mechanisms() == ["turbulent transport (eddy viscosity)", "convective inertia"]
    assert graph.gaps() == ["turbulent transport (eddy viscosity)"]
    assert graph.equation_status("Hagen-Poiseuille / laminar correlations")["status"] == VIOLATED
    assert graph.equation_status("RANS with eddy viscosity")["status"] != VIOLATED

    report = graph.report()
    assert "Re = 6e+04" in report and "turbulence: ACTIVE" in report
    assert "Mechanisms the case requires and its equations do not represent" in report


def test_laminar_pipe_graph_says_which_regime_it_is_in():
    graph = ProblemGraph.from_problem(pipe_problem(velocity=0.03))     # Re = 0.03 * 0.05 / 1e-6 = 1500
    assert graph.features["Re"] == pytest.approx(1500.0)
    assert [p["phenomenon"] for p in graph.phenomena] == ["laminar or transitional flow", "inertial effects"]
    assert graph.status_of("laminar") == VALID
    assert graph.gaps() == []          # the laminar regime is the absence of a model, not a missing mechanism


def test_mermaid_draws_only_the_case_and_every_node_exists():
    graph = ProblemGraph.from_problem(pipe_problem())
    text = graph.to_mermaid()
    nodes = graph.case_nodes()
    assert '"incompressible Navier-Stokes"' in text
    assert '"turbulence"' in text
    assert '"linear elasticity"' not in text and '"plasticity"' not in text
    assert all(n in graph.nodes for n in nodes)
    assert text.splitlines()[0] == "graph LR"


# ----------------------------------------------------------------------------------------------- justified decisions
def by_question(decisions):
    return {d.question: d for d in decisions}


def test_pipe_field_case_decisions_are_derived_from_the_graph():
    graph = ProblemGraph.from_problem(pipe_problem())
    decisions = by_question(justify_decisions(graph=graph))
    assert set(decisions) == {"simulator", "turbulence_model", "mesh_resolution", "model"}

    sim = decisions["simulator"]
    assert sim.chosen == "openfoam"
    assert dict(sim.rejected)["lbm"].startswith("excluded: ") and "turbulent transport" in dict(sim.rejected)["lbm"]
    assert "the case asks for the field" in dict(sim.rejected)["closed_form"]
    assert sim.graph_nodes and all(n in graph.nodes for n in sim.graph_nodes)
    assert 0.0 < (sim.confidence or 0.0) <= 1.0

    turb = decisions["turbulence_model"]
    assert turb.chosen == "kOmegaSST"
    laminar = dict(turb.rejected)["laminar"]
    assert laminar.startswith("excluded: ") and "laminar is violated" in laminar and "Re = 6e+04" in laminar
    assert "turbulence" in turb.justification and "turbulent transport" in turb.justification

    mesh = decisions["mesh_resolution"]
    assert mesh.chosen == "wall_function"
    assert any("grid convergence" in e for e in mesh.evidence)          # the GCI study every mesh decision carries
    assert MESH_STRATEGIES[mesh.chosen]["y_plus"] == "30 <= y+ <= 300"

    model = decisions["model"]
    assert model.chosen in ("pinn", "xpinn", "pino", "inverse_pinn")
    assert any("Re" in e for e in model.evidence)


def test_laminar_pipe_decisions_choose_the_laminar_side():
    graph = ProblemGraph.from_problem(pipe_problem(velocity=0.03))
    decisions = by_question(justify_decisions(graph=graph))
    assert decisions["simulator"].chosen == "openfoam"
    assert decisions["turbulence_model"].chosen == "laminar"
    assert decisions["mesh_resolution"].chosen == "wall_resolved"
    for opt in ("kOmegaSST", "kEpsilon", "LES"):
        assert "violated" in dict(decisions["turbulence_model"].rejected)[opt]


def test_a_kpi_case_is_answered_by_a_correlation_and_the_field_options_are_rejected():
    graph = ProblemGraph.from_problem(pipe_problem(quantity=True))
    decisions = by_question(justify_decisions(graph=graph))
    assert decisions["simulator"].chosen == "closed_form"
    assert "openfoam" in dict(decisions["simulator"].rejected)
    # a correlation has no turbulence model and meshes nothing: the next two decisions follow from it
    assert decisions["turbulence_model"].chosen == "none"
    assert decisions["mesh_resolution"].chosen == "no_wall_model"
    assert "no field is meshed" in dict(decisions["mesh_resolution"].rejected)["wall_function"]


def test_decisions_differ_by_problem_and_are_not_hard_coded():
    burgers = justify_decisions(PhysicalProblem.from_preset("burgers_1d"))
    solid = justify_decisions(PhysicalProblem.from_preset("plane_stress_2d"))
    heat = justify_decisions(PhysicalProblem.from_preset("transient_heat_3d"))
    chosen = [(d.question, d.chosen) for d in burgers] + [(d.question, d.chosen) for d in solid]
    assert by_question(burgers)["simulator"].chosen == "fem"
    assert by_question(solid)["simulator"].chosen == "calculix"
    assert by_question(heat)["simulator"].chosen == "fem"
    assert by_question(solid)["turbulence_model"].chosen == "none"
    assert by_question(solid)["mesh_resolution"].chosen == "no_wall_model"
    assert len(set(chosen)) >= 3


def test_an_unmapped_case_gets_no_decision_rather_than_a_guess():
    decisions = by_question(justify_decisions(PhysicalProblem.from_preset("kepler_two_body_orbit")))
    sim = decisions["simulator"]
    assert sim.chosen == "" and sim.confidence is None
    assert "no option survives" in sim.justification
    assert all("unknown" in why or "none of which" in why for _, why in sim.rejected)


def test_justified_decision_round_trips_and_reads():
    graph = ProblemGraph.from_problem(pipe_problem())
    turb = by_question(justify_decisions(graph=graph))["turbulence_model"]
    d = turb.to_dict()
    assert d["question"] == "turbulence_model" and d["chosen"] == "kOmegaSST"
    assert d["level"] in ("L0", "raw", "fact")
    lines = "\n".join(turb.lines())
    assert "evidence:" in lines and "rejected" in lines
    assert not turb.evidence_missing


def test_rejections_carry_the_violated_assumption_of_the_graph():
    """The pipe at Re = 6e4 must not be answered by a laminar correlation, and the record says why."""
    graph = ProblemGraph.from_problem(pipe_problem())
    hog = graph.equation_status("Hagen-Poiseuille / laminar correlations")
    assert hog["status"] == VIOLATED and hog["deciding"] == "laminar"
    assert graph.checks["laminar"].score < 1e-3

    sim = by_question(justify_decisions(graph=graph))["simulator"]
    assert sim.chosen != "closed_form"
    assert not any(math.isnan(x) for x in [sim.confidence or 0.0])


def test_justified_decisions_accept_another_decider():
    """The builder runs on any PhysicsDecider: the scoring is the decision layer's, not this module's."""
    from pinneapple_decision.decider import PhysicsDecider

    graph = ProblemGraph.from_problem(pipe_problem())
    plain = by_question(justify_decisions(graph=graph, decider=PhysicsDecider(debias=False)))
    debiased = by_question(justify_decisions(graph=graph))
    assert plain["simulator"].chosen == debiased["simulator"].chosen == "openfoam"
    assert plain["simulator"].level == "raw" and debiased["simulator"].level == "L0"


def test_graph_marks_assumption_status_and_keeps_unknown_out_of_the_case_nodes():
    graph = ProblemGraph.from_problem(pipe_problem())
    assert graph.nodes["laminar"].data["status"] == VIOLATED
    assert graph.checks["lumped_capacitance"].status == "UNKNOWN"
    assert "lumped_capacitance" not in graph.case_nodes()      # nothing checked it, so it is not part of the case
    assert graph.status_of("fully_turbulent") == VALID         # Re = 6e4 is above the transition range
    assert TURBULENCE_MODELS["kOmegaSST"]["assumption"] == "fully_turbulent"
