"""The four architectures whose TorchScript export failed, exported and held to their own numbers.

Each one failed for a reason of its own. ``hamiltonian_nn`` and ``symplectic_ode_net`` differentiate their own network
inside ``forward``, and the tracer cannot record a backward pass — so the derivative is now written out as arithmetic
(:func:`pinneapple_neural.architectures.continuous.base.input_gradient`), which traces and still differentiates.
``pinnsformer_paper`` and ``transolver_lite`` hold an ``nn.MultiheadAttention``, whose kernel is chosen by a runtime
test on the grad mode; ``torch.jit.trace`` records the graph once and checks it by recording it again under
``torch.no_grad()``, so the two passes chose different kernels and the check failed on two genuinely different graphs.
Tracing now pins that choice (:func:`pinneapple_neural.surrogate_interface._deterministic_tracing`).

An export is worth having only if the file answers what the model answers, so that is what is measured here, and the
written-out derivative is held against ``torch.autograd.grad`` — the definition it stands in for.
"""
from __future__ import annotations

import inspect

import pytest
import torch

from pinneapple_neural.architectures.base import as_tensor
from pinneapple_neural.architectures.continuous.base import input_gradient
from pinneapple_neural.architectures.continuous.symplectic_ode import SymplecticODENet
from pinneapple_neural.surrogate_interface import canonical, probe_verbs

#: The models this file exists for: two that differentiate inside ``forward``, two that attend.
DIFFERENTIATING = ("hamiltonian_nn", "symplectic_ode_net")
ATTENTION = ("pinnsformer_paper", "transolver_lite")
EXPORTED = DIFFERENTIATING + ATTENTION

#: The agreement a TorchScript file has to reach. The derivative is the same arithmetic either way and every traced
#: model runs the same ops, so the measured disagreement is 0.0 for all four against an eager model asked with grad
#: enabled — and at most 1.2e-06 (PINNsFormer, on answers of scale ~2.7, so ~4e-07 relative) against one asked under
#: ``torch.no_grad()``, where ``nn.MultiheadAttention`` takes its fused kernel while the exported file keeps the
#: explicit softmax. ``atol + rtol * |eager|`` covers both without being loose enough to hide a different answer.
AGREEMENT = 1e-6
RELATIVE = 1e-5


def _agree(written: torch.Tensor, eager: torch.Tensor) -> bool:
    return torch.allclose(written, eager, atol=AGREEMENT, rtol=RELATIVE)


def _input_of(surrogate, batch: dict) -> torch.Tensor:
    """The tensor the model's ``forward`` reads positionally — the same one ``export`` traces it with."""
    for name, parameter in inspect.signature(surrogate.model.forward).parameters.items():
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            continue
        value = batch.get(name)
        if isinstance(value, torch.Tensor):
            return value
    raise AssertionError(f"no positional tensor in the canonical batch of {surrogate.name}: {sorted(batch)}")


def _examples(surrogate, batch: dict) -> list[torch.Tensor]:
    """The canonical input and two others of its shape, so an agreement cannot come from one lucky point."""
    torch.manual_seed(0)
    canonical_input = _input_of(surrogate, batch)
    return [canonical_input, torch.randn_like(canonical_input),
            torch.randn_like(canonical_input) * 2.5]


def _autograd_field(model, z: torch.Tensor) -> torch.Tensor:
    """``J grad H`` taken with the autograd engine from the network the model holds.

    This is the definition the written-out chain rule stands in for: both models split ``z`` into ``(q, p)`` and return
    ``(dH/dp, -dH/dq)``, whatever their Hamiltonian is made of.
    """
    leaf = z.detach().clone().requires_grad_(True)
    if hasattr(model, "H"):
        hamiltonian = model.H(leaf)
    else:
        hamiltonian = model.T(leaf[:, model.dim_q:]) + model.V(leaf[:, :model.dim_q])
    grad = torch.autograd.grad(
        hamiltonian, leaf, grad_outputs=torch.ones_like(hamiltonian), create_graph=True)[0]
    return torch.cat([grad[:, model.dim_q:], -grad[:, :model.dim_q]], dim=-1)


@pytest.mark.parametrize("name", EXPORTED)
def test_the_export_verb_is_reached_and_the_file_is_written(name, tmp_path):
    reached = probe_verbs(name)
    assert reached["verbs"]["export"] is True, reached["reasons"].get("export")
    surrogate, _ = canonical(name)
    path = surrogate.export(tmp_path / f"{name}.pt")
    assert path.exists() and path.stat().st_size > 0


@pytest.mark.parametrize("name", EXPORTED)
def test_the_exported_file_answers_what_the_eager_model_answers(name, tmp_path):
    surrogate, batch = canonical(name)
    # the export traces in eval mode; dropout would make the eager model a different function from the one written down
    surrogate.model.eval()
    inputs = _examples(surrogate, batch)
    written = torch.jit.load(str(surrogate.export(tmp_path / f"{name}.pt")))

    for x in inputs:
        with torch.enable_grad():
            eager = as_tensor(surrogate.model(x)).detach()
        answer = as_tensor(written(x)).detach()
        assert answer.shape == eager.shape, f"{name} answers {tuple(answer.shape)}, not {tuple(eager.shape)}"
        assert _agree(answer, eager), (
            f"{name} drifted by {float((answer - eager).abs().max()):.2e} on an input of shape {tuple(x.shape)}")
        with torch.no_grad():                       # the mode a served model is usually called in
            quiet = as_tensor(surrogate.model(x)).detach()
        assert _agree(answer, quiet), (
            f"{name} drifted by {float((answer - quiet).abs().max()):.2e} under no_grad")


@pytest.mark.parametrize("name", EXPORTED)
def test_the_exported_file_is_not_bolted_to_the_batch_it_was_traced_with(name, tmp_path):
    # a file that only answers the shape it was traced at is a file that fails on the first real request
    surrogate, batch = canonical(name)
    surrogate.model.eval()
    x = _input_of(surrogate, batch)
    wider = torch.cat([x, x], dim=0)
    written = torch.jit.load(str(surrogate.export(tmp_path / f"{name}.pt")))
    eager = as_tensor(surrogate.model(wider)).detach()
    answer = as_tensor(written(wider)).detach()
    assert answer.shape == eager.shape
    assert _agree(answer, eager)


@pytest.mark.parametrize("name", DIFFERENTIATING)
def test_the_written_out_derivative_is_the_one_autograd_computes(name):
    # the export can only be as honest as the derivative it writes down, so the derivative is checked against the
    # engine it replaced, on the models as they are built, not on a copy of their arithmetic
    surrogate, batch = canonical(name)
    model = surrogate.model.eval()
    torch.manual_seed(1)
    for x in _examples(surrogate, batch):
        field = as_tensor(model(x)).detach()
        reference = _autograd_field(model, x)
        assert _agree(field, reference), (
            f"{name}: the field differs from grad H by {float((field - reference).abs().max()):.2e}")


@pytest.mark.parametrize("name", DIFFERENTIATING)
def test_the_written_out_derivative_still_trains_the_network(name):
    # replacing the engine with arithmetic is only allowed to leave the numbers alone, not the gradient path: a
    # Hamiltonian network is trained by differentiating exactly this field
    surrogate, batch = canonical(name)
    model = surrogate.model
    as_tensor(model(_input_of(surrogate, batch))).pow(2).sum().backward()
    first = model.H[0] if hasattr(model, "H") else model.T[0]
    assert first.weight.grad is not None
    assert float(first.weight.grad.abs().sum()) > 0.0, f"{name} no longer trains: the first layer got no gradient"


def test_the_stormer_verlet_step_is_the_one_the_autograd_formulation_gives():
    # the integrator was rewritten on the same terms as the field; this is the formulation it replaced, written the
    # way it was written before
    model = SymplecticODENet(2).eval()
    torch.manual_seed(2)
    z, dt = torch.randn(5, 4), 0.05

    def derivative_of(net, value: torch.Tensor) -> torch.Tensor:
        leaf = value.detach().clone().requires_grad_(True)
        out = net(leaf)
        return torch.autograd.grad(out, leaf, grad_outputs=torch.ones_like(out))[0]

    q, p = z[:, :model.dim_q], z[:, model.dim_q:]
    p_half = p - 0.5 * dt * derivative_of(model.V, q)
    q_new = q + dt * derivative_of(model.T, p_half)
    expected = torch.cat([q_new, p_half - 0.5 * dt * derivative_of(model.V, q_new)], dim=-1)

    assert _agree(model.symplectic_step(z, dt), expected)


def test_tracing_leaves_the_attention_fast_path_as_it_found_it(tmp_path):
    # the trace pins the fused kernel off for its own length; a flag left behind would change how every other model
    # in the process runs its attention
    if not hasattr(torch.backends, "mha"):
        pytest.skip("this torch has no attention fast-path flag to pin")
    before = torch.backends.mha.get_fastpath_enabled()
    surrogate, _ = canonical("pinnsformer_paper")
    surrogate.export(tmp_path / "attended.pt")
    assert torch.backends.mha.get_fastpath_enabled() == before


def test_a_layer_the_derivative_has_no_rule_for_is_refused_by_name():
    # a gradient taken through an unknown layer is a wrong number, not a gap: it has to say so instead
    net = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Softsign(), torch.nn.Linear(4, 1))
    with pytest.raises(TypeError, match="Softsign"):
        input_gradient(net, torch.zeros(3, 2))
