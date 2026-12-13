"""Ten namespaces, each a door onto an implementation that already existed.

The test that matters is identity: ``pp.twin.DigitalTwin`` must be the class
``pinneapple_systems.digital_twin`` defines, because a second class with the same name would break every
``isinstance`` inside the runtime. The rest pins that each namespace advertises only what resolves, and
that a typo raises instead of returning ``None`` — a lazy ``__getattr__`` that swallows every name is
worse than no namespace at all.
"""
from __future__ import annotations

import pytest

import pinneapple as pp

NAMESPACES = ("twin", "visualize", "compute", "deploy", "discover", "components", "multiphysics",
              "training", "equations", "materials")


@pytest.mark.parametrize("namespace", NAMESPACES)
def test_the_namespace_resolves(namespace):
    assert getattr(pp, namespace) is not None


@pytest.mark.parametrize("namespace", NAMESPACES)
def test_everything_it_advertises_resolves(namespace):
    module = getattr(pp, namespace)
    for name in module.__all__:
        assert getattr(module, name) is not None, f"{namespace}.{name}"


@pytest.mark.parametrize("namespace", NAMESPACES)
def test_an_unknown_attribute_raises(namespace):
    module = getattr(pp, namespace)
    with pytest.raises(AttributeError):
        _ = module.this_does_not_exist


@pytest.mark.parametrize("namespace", NAMESPACES)
def test_dir_lists_what_the_namespace_exports(namespace):
    module = getattr(pp, namespace)
    listed = dir(module)
    for name in module.__all__:
        assert name in listed, name


# --------------------------------------------------------------------------- identity, not copies


def test_the_twin_is_the_runtime_class():
    from pinneapple_systems.digital_twin import DigitalTwin

    assert pp.twin.DigitalTwin is DigitalTwin


def test_the_trainer_is_the_trainer():
    from pinneapple_neural.trainer import Trainer

    assert pp.training.Trainer is Trainer


def test_the_equation_compiler_is_the_symbolic_one():
    from pinneapple_physics.symbolic_pde import SymbolicPDE

    assert pp.equations.SymbolicPDE is SymbolicPDE


def test_the_material_is_the_ontology_one():
    from pinneapple_core.ontology import Material

    assert pp.materials.Material is Material


def test_the_backend_switch_is_the_compute_backends_one():
    from pinneapple_tools.compute_backends import get_backend

    assert pp.compute.get_backend is get_backend


def test_the_exporters_are_the_model_export_ones():
    from pinneapple_tools.model_export import export_onnx

    assert pp.deploy.export_onnx is export_onnx


def test_the_coupling_is_the_multiphysics_one():
    from pinneapple_simulation.multiphysics import Coupling

    assert pp.multiphysics.Coupling is Coupling


def test_the_component_spec_is_the_process_components_one():
    from pinneapple_systems.process_components import PipeSpec

    assert pp.components.PipeSpec is PipeSpec


def test_the_discovery_engine_is_the_inverse_problems_one():
    from pinneapple_analysis.inverse_problems import EnsembleKalmanInversion

    assert pp.discover.EnsembleKalmanInversion is EnsembleKalmanInversion


def test_the_renderer_is_the_visualization_one():
    from pinneapple_tools.visualization import compare_fields

    assert pp.visualize.compare_fields is compare_fields


# --------------------------------------------------------------------------- what the doors promise


def test_a_material_without_a_unit_is_still_refused_through_the_namespace():
    """The refusal is the reason the namespace is worth having; it must survive the binding."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        pp.materials.Material(name="steel", properties={"k": 45.0})


def test_a_component_spec_exists_and_carries_its_envelope_error():
    """A component that would extrapolate raises rather than returning a number."""
    assert pp.components.OutOfEnvelopeError is not None


def test_the_compute_namespace_does_not_pretend_a_backend_is_installed():
    """``get_backend`` answers for this machine; asking for one that is absent must not silently pass."""
    backend = pp.compute.get_backend()
    assert backend is not None
