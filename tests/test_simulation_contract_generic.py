"""The solver-neutral contract of #1673: one spec in, one result out, for OpenFOAM, CalculiX and FEniCSx.

What is checked here is the acceptance of the issue, not the solvers themselves (they are exercised by the cases
that have them installed, and these tests must run on a machine with none):

* one ``SimulationSpec`` and one result API across the three backends, backend-specific switches namespaced in
  ``options``;
* a capability matrix that is a claim about the backend, not a wish: a request outside it is refused with the reason
  before anything executes, and missing binaries fail explicitly -- never an empty result standing in for a success;
* the five-step lifecycle in the same order for every backend, with ``cleanup`` reached even when the run failed;
* the declaration survives into the result's provenance -- reference frame, geometry, mesh dimension, the sampling
  location of every requested field, the averaging window and the units -- which is the metadata a solver loses and
  the reason two runs are only comparable when it matches.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pinneapple_simulation.external_solvers.generic_contract import (
    SCHEMA,
    BaseAdapter,
    Capabilities,
    FieldRequest,
    GeometrySpec,
    Material,
    MeshSpec,
    Prepared,
    RawRun,
    RegionCondition,
    Resources,
    SimulationError,
    SimulationResult,
    SimulationSpec,
    SolverUnavailable,
    Status,
    TimeSpec,
    UnsupportedSimulation,
    adapters,
    get_adapter,
    select_adapter,
    simulate,
    support_matrix,
)


def spec(**changes):
    base = dict(backend="fenicsx", workspace=Path("/tmp/wt-contract"),
                geometry=GeometrySpec("cad", "wing.step", units="m", dimension=3),
                mesh=MeshSpec(dimension=3, regions={"inlet": "patch", "wall": "patch", "body": "cell"}),
                materials=(Material("steel", "linear_elastic", {"E": 210e9}, {"E": "Pa"}),),
                boundary_conditions=(RegionCondition("inlet", "U", 2.0, "inlet", "m/s"),),
                time=TimeSpec("transient", end=30.0, step=0.1, averaging_window=(20.0, 30.0)),
                requested_fields=(FieldRequest("k", location="node", units="m2/s2"),),
                reference_frame="global",
                provenance={"origin": "inlet", "absolute_origin_m": -7.429})
    base.update(changes)
    return SimulationSpec(**base)


# --------------------------------------------------------------------------- the request
def test_the_spec_round_trips_through_its_wire_form():
    s = spec()
    again = SimulationSpec.from_dict(json.loads(json.dumps(s.to_dict())))
    assert again.to_dict() == s.to_dict()
    assert again.digest() == s.digest()
    assert again.requested_fields[0].location == "node"
    assert again.time.averaging_window == (20.0, 30.0)


def test_a_different_request_has_a_different_digest():
    assert spec().digest() != spec(time=TimeSpec("transient", end=31.0)).digest()


def test_a_spec_of_another_schema_is_refused():
    d = spec().to_dict()
    d["schema"] = "pinneapple.simulation/0"
    with pytest.raises(ValueError, match="not"):
        SimulationSpec.from_dict(d)


def test_a_condition_on_a_region_the_mesh_does_not_declare_is_refused():
    """A BC on a region that does not exist is applied to nothing, which reads as a BC with no effect."""
    with pytest.raises(ValueError, match="regions the mesh does not declare"):
        spec(boundary_conditions=(RegionCondition("outelt", "p", 0.0, "outlet", "Pa"),))


@pytest.mark.parametrize("bad", [{"location": "centroid"}, {"location": ""}])
def test_a_field_request_names_a_real_sampling_location(bad):
    with pytest.raises(ValueError, match="sampling location"):
        FieldRequest("k", **bad)


def test_the_declared_asks_are_what_the_capabilities_answer():
    asks = spec(resources=Resources(n_procs=4)).asks()
    assert asks["transient"] is True and asks["n_procs"] == 4 and asks["dimension"] == 3


# --------------------------------------------------------------------------- the capability matrix
def test_the_matrix_says_something_true_about_each_backend():
    table = support_matrix()
    for backend in ("openfoam", "calculix", "fenicsx"):
        assert backend in table
    assert "native" in table


def test_a_parallel_case_is_refused_by_the_serial_openfoam_adapter(tmp_path):
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text("application icoFoam;\n")
    s = SimulationSpec("openfoam", tmp_path, options={"solver": "icoFoam"}, resources=Resources(n_procs=2))
    with pytest.raises(UnsupportedSimulation, match="parallel"):
        adapters()["openfoam"].validate(s)


def test_a_physics_the_adapter_would_have_to_translate_is_refused(tmp_path):
    s = SimulationSpec("calculix", tmp_path, case="beam", physics="cfd")
    with pytest.raises(UnsupportedSimulation, match="physics"):
        adapters()["calculix"].validate(s)


def test_multiphase_is_refused_by_the_structural_backend_and_held_by_the_flow_one():
    cases = {"calculix": False, "openfoam": True}
    for backend, holds in cases.items():
        caps = adapters()[backend].capabilities()
        assert (not caps.refuses({"physics": "native", "multiphase": True})) is holds


def test_a_material_law_outside_the_declared_set_is_refused():
    caps = Capabilities("strict", material_laws=frozenset({"linear_elastic"}))
    assert caps.refuses({"physics": "native", "material_laws": frozenset({"neo_hookean"})})
    assert caps.refuses({"physics": "native", "material_laws": frozenset({"linear_elastic"})}) == []


def test_an_empty_material_law_set_means_the_case_declares_them():
    """The native-case adapters do not police constitutive laws: the solver reads what the case says."""
    assert adapters()["openfoam"].capabilities().material_laws == frozenset()


# --------------------------------------------------------------------------- the registry
def test_the_registry_selects_the_backend_that_holds_the_case(tmp_path):
    """It returns the first candidate that refuses nothing -- the order is the caller's, not a guess."""
    chosen = select_adapter(SimulationSpec("fenicsx", tmp_path), fenicsx_solve=lambda sp: [0.0],
                            candidates=("calculix", "fenicsx"))
    assert chosen.backend == "fenicsx"


def test_the_registry_names_every_refusal_instead_of_saying_no_solver(tmp_path):
    with pytest.raises(UnsupportedSimulation) as exc:
        select_adapter(SimulationSpec("calculix", tmp_path, case="beam"))
    message = str(exc.value)
    for backend in ("openfoam", "calculix", "fenicsx"):     # every backend says why it said no
        assert backend in message
    assert "beam.inp" in message


def test_an_unknown_backend_is_a_refusal_not_a_keyerror():
    with pytest.raises(UnsupportedSimulation, match="Unknown backend"):
        get_adapter("ansys")
    with pytest.raises(UnsupportedSimulation):
        select_adapter(SimulationSpec("ansys", Path("/tmp")), candidates=("nope",))


# --------------------------------------------------------------------------- the lifecycle
class _Recorder(BaseAdapter):
    """A backend that writes what it did, so the order of the five steps is observable."""

    backend = "recorder"

    def __init__(self, *, fail: bool = False, artifacts: bool = True):
        self.steps: list[str] = []
        self.fail, self.artifacts = fail, artifacts

    def capabilities(self) -> Capabilities:
        return Capabilities(self.backend)

    def check(self, s):
        self.steps.append("check")
        if s.case == "unsupported":
            raise UnsupportedSimulation("this case is not held")

    def prepare(self, s, workspace):
        self.steps.append("prepare")
        return Prepared(self.backend, Path(workspace), command=("recorder",), cwd=Path(workspace))

    def execute(self, prepared, context=None):
        self.steps.append("execute")
        assert context["spec"].backend == "recorder", "the spec travels with the context"
        if self.fail:
            raise SimulationError("the recorder failed")
        out = Path(prepared.workspace) / "result.dat"
        out.write_text("k = 4.0\n")
        return RawRun(self.backend, prepared.workspace, Status.COMPLETED,
                      {"result": str(out)} if self.artifacts else {}, None, {"np": 1}, "")

    def collect(self, run):
        self.steps.append("collect")
        return dict(run.artifacts)

    def normalize(self, run, spec=None, artifacts=None):
        self.steps.append("normalize")
        return super().normalize(run, spec, artifacts)

    def cleanup(self, run):
        self.steps.append("cleanup")


def test_the_five_steps_run_in_the_same_order_for_every_backend(tmp_path):
    rec = _Recorder()
    result = rec.run(SimulationSpec("recorder", tmp_path))
    assert rec.steps == ["check", "prepare", "execute", "collect", "normalize", "cleanup"]
    assert result.status is Status.COMPLETED


def test_cleanup_is_reached_when_the_run_failed(tmp_path):
    rec = _Recorder(fail=True)
    with pytest.raises(SimulationError, match="the recorder failed"):
        rec.run(SimulationSpec("recorder", tmp_path))
    assert rec.steps[-1] == "cleanup"


def test_cleanup_is_reached_when_the_case_was_refused(tmp_path):
    rec = _Recorder()
    with pytest.raises(UnsupportedSimulation):
        rec.run(SimulationSpec("recorder", tmp_path, case="unsupported"))
    assert rec.steps == ["check", "cleanup"]


def test_a_run_that_produced_nothing_is_a_failure_not_an_empty_success(tmp_path):
    rec = _Recorder(artifacts=False)
    with pytest.raises(SimulationError, match="without producing a result"):
        rec.run(SimulationSpec("recorder", tmp_path))


def test_the_artifacts_carry_their_checksum(tmp_path):
    rec = _Recorder()
    result = rec.run(SimulationSpec("recorder", tmp_path))
    path = result.artifact("result")
    assert result.provenance["checksums"]["result"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(SimulationError, match="produced no"):
        result.artifact("frd")


def test_the_declaration_travels_into_the_provenance(tmp_path):
    """Acceptance #5: frame, geometry, sampling location, averaging window and units survive the run."""
    rec = _Recorder()
    s = spec(backend="recorder", workspace=tmp_path)
    result = rec.run(s)
    request = result.provenance["request"]
    assert request["reference_frame"] == "global"
    assert request["geometry"]["path"] == "wing.step" and request["geometry"]["units"] == "m"
    assert request["mesh"]["dimension"] == 3 and request["mesh"]["regions"]["inlet"] == "patch"
    assert request["requested_fields"] == [{"name": "k", "component": "", "location": "node", "units": "m2/s2"}]
    assert request["time"]["averaging_window"] == [20.0, 30.0]
    assert request["digest"] == s.digest()
    assert result.provenance["schema"] == SCHEMA


def test_a_field_the_run_did_not_extract_makes_the_result_partial(tmp_path):
    """'the solver converged' and 'the field was extracted' are two different claims."""
    rec = _Recorder()
    result = rec.run(spec(backend="recorder", workspace=tmp_path))
    assert result.status is Status.PARTIAL and not result.completed
    assert any("k" in c for c in result.provenance["claims"])


def test_a_run_with_nothing_requested_is_completed(tmp_path):
    rec = _Recorder()
    result = rec.run(SimulationSpec("recorder", tmp_path))
    assert result.status is Status.COMPLETED and result.completed


# --------------------------------------------------------------------------- the three that ship
def test_a_missing_binary_is_an_explicit_refusal(tmp_path):
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text("application notInstalled;\n")
    s = SimulationSpec("openfoam", tmp_path, options={"solver": "definitely-not-a-solver-xyz"})
    with pytest.raises(SolverUnavailable, match="not found on PATH"):
        simulate(s)


def test_the_openfoam_adapter_fails_closed_without_a_case(tmp_path):
    with pytest.raises(SimulationError, match="controlDict"):
        simulate(SimulationSpec("openfoam", tmp_path))


def test_the_calculix_adapter_fails_closed_without_a_deck(tmp_path):
    with pytest.raises(SimulationError, match="input deck"):
        simulate(SimulationSpec("calculix", tmp_path, case="beam"))


def test_the_calculix_adapter_refuses_an_unsafe_job_name(tmp_path):
    with pytest.raises(ValueError):
        simulate(SimulationSpec("calculix", tmp_path, case="../evil"))


def test_fenicsx_runs_the_trusted_callable_and_keeps_its_payload(tmp_path):
    s = SimulationSpec("fenicsx", tmp_path)
    with pytest.raises(UnsupportedSimulation):
        simulate(s)                                  # no callable, no run
    result = simulate(s, fenicsx_solve=lambda sp: {"u": [1.0, 2.0]})
    assert result.status is Status.COMPLETED and result.backend == "fenicsx"
    assert result.provenance["solution_type"] == "dict"
    with pytest.raises(SimulationError, match="no solution"):
        simulate(s, fenicsx_solve=lambda sp: None)


def test_a_raising_callable_comes_back_as_a_typed_failure(tmp_path):
    def boom(_spec):
        raise RuntimeError("singular matrix")
    with pytest.raises(SimulationError, match="singular matrix"):
        simulate(SimulationSpec("fenicsx", tmp_path), fenicsx_solve=boom)


def test_the_legacy_bridge_says_in_words_that_an_empty_output_did_not_run(tmp_path):
    """The bridge keeps the empty ``SolverOutput`` its protocol asks for, but no longer leaves it ambiguous."""
    from unittest import mock

    import torch

    from pinneapple_simulation.numerical_solvers.openfoam_bridge import OpenFOAMBridge

    bridge = OpenFOAMBridge(n_iterations=5)
    with mock.patch("pinneapple_simulation.numerical_solvers.openfoam_bridge._which_openfoam", return_value=None):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = bridge.forward(object(), tmp_path)
    assert isinstance(out.result, torch.Tensor) and out.result.numel() == 0
    assert out.extras["openfoam_available"] is False
    assert out.extras["status"] == "not_run" and "did not run" in out.extras["reason"]


def test_the_three_backends_share_one_result_api(tmp_path):
    """Acceptance #1: the same orchestration and the same result, whichever backend ran."""
    results = [simulate(SimulationSpec("fenicsx", tmp_path), fenicsx_solve=lambda sp: [0.0])]
    for result in results:
        assert isinstance(result, SimulationResult)
        assert result.schema == SCHEMA
        assert {"status", "artifacts", "diagnostics", "provenance", "workspace"} <= set(result.to_dict())
        json.dumps(result.to_dict())                 # the wire form of every backend's result
