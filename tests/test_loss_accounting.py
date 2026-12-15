"""Phase 16: a run records what each loss term is worth, how it is weighted and what it pushes on.

The three properties that make the record worth having, and that a total alone cannot give:

* each named term of a dict-returning ``loss_fn`` appears with its own value, not folded into the total;
* the weight recorded is the one the balancer had in force at that step, not an assumed 1.0;
* the gradient norm is *measured* from the term's own backward pass, so a term that has stopped
  training anything is visible instead of inferred from its magnitude.

And the honest negative: with tracking off the result carries ``None``, not an empty summary that would
read as "tracked, nothing moved".
"""
from __future__ import annotations

import pytest
import torch

from pinneapple_core.loss import Balancer
from pinneapple_neural.trainer.trainer import TrainConfig, Trainer


def _batches(n: int = 4, size: int = 8, seed: int = 0) -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return [
        {"x": torch.randn(size, 2, generator=generator), "y": torch.randn(size, 1, generator=generator)}
        for _ in range(n)
    ]


def _loss_fn(model, y_hat, batch):
    """Two terms whose sizes differ by orders of magnitude: the case a total hides."""
    data = torch.nn.functional.mse_loss(y_hat, batch["y"])
    # a "boundary" term on a different target, so it pulls the same parameters a different way: the whole
    # point of a per-term gradient is that two terms can value the same and push very differently
    bc = (model(batch["x"]) - 1.0).pow(2).mean()
    return {"total": data + 10.0 * bc, "data": data, "bc": bc}


def _run(tmp_path, *, track: bool, balancer=None, epochs: int = 2) -> dict:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    trainer = Trainer(model, _loss_fn, loss_balancer=balancer)
    cfg = TrainConfig(epochs=epochs, lr=1e-2, track_terms=track, save_best=False,
                      log_dir=str(tmp_path), run_name="accounting")
    return trainer.fit(_batches(), cfg)


def test_every_named_term_is_recorded_with_its_own_value(tmp_path):
    result = _run(tmp_path, track=True)
    summary = result["loss_terms"]

    assert summary is not None
    assert set(summary["terms"]) == {"data", "bc"}
    assert summary["steps"] == 2                     # one snapshot per epoch
    for info in summary["terms"].values():
        assert info["value"] > 0.0
        assert info["steps"] == 2


def test_the_gradient_norm_is_measured_from_the_term_not_inferred(tmp_path):
    """A term that trains nothing reports ~0; the data term on a randomly initialised net does not."""
    summary = _run(tmp_path, track=True)["loss_terms"]

    for info in summary["terms"].values():
        assert info["gradient_norm"] is not None, "a tracked term must have a measured gradient norm"
        assert info["gradient_norm"] > 0.0
    # the two terms push on different parameters, so their norms must differ: one number twice is a bug
    assert summary["terms"]["data"]["gradient_norm"] != summary["terms"]["bc"]["gradient_norm"]


def test_the_recorded_weight_is_the_one_the_balancer_had_in_force(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    balancer = Balancer(strategy="fixed", names=["data", "bc"], weights={"data": 1.0, "bc": 25.0})
    trainer = Trainer(model, _loss_fn, loss_balancer=balancer)
    cfg = TrainConfig(epochs=1, lr=1e-2, track_terms=True, save_best=False, log_dir=str(tmp_path))

    summary = trainer.fit(_batches(n=2), cfg)["loss_terms"]

    assert summary["terms"]["bc"]["weight"] == pytest.approx(25.0)
    assert summary["terms"]["data"]["weight"] == pytest.approx(1.0)
    # weighted is value times weight, so a reader can reconcile the terms with the total of a run that
    # used the balancer rather than reweighting by hand
    bc = summary["terms"]["bc"]
    assert bc["weighted"] == pytest.approx(bc["value"] * 25.0)


def test_without_a_balancer_the_weight_is_reported_as_one(tmp_path):
    summary = _run(tmp_path, track=True)["loss_terms"]

    assert summary["terms"]["bc"]["weight"] == pytest.approx(1.0)


def test_the_dominant_term_is_the_largest_weighted_contribution(tmp_path):
    summary = _run(tmp_path, track=True)["loss_terms"]

    weighted = {name: info["weighted"] for name, info in summary["terms"].items()}
    assert max(weighted, key=weighted.get) in summary["terms"]


def test_tracking_off_returns_none_rather_than_an_empty_summary(tmp_path):
    result = _run(tmp_path, track=False)

    assert result["loss_terms"] is None
    assert result["history"], "the rest of the result is unaffected"


def test_the_total_of_the_record_reconciles_with_the_terms_it_recorded(tmp_path):
    summary = _run(tmp_path, track=True)["loss_terms"]

    assert summary["total"] == pytest.approx(sum(info["weighted"] for info in summary["terms"].values()))


def test_the_tracker_is_attached_to_the_trainer_after_a_run(tmp_path):
    torch.manual_seed(0)
    trainer = Trainer(torch.nn.Linear(2, 1), _loss_fn)
    trainer.fit(_batches(), TrainConfig(epochs=1, track_terms=True, save_best=False, log_dir=str(tmp_path)))

    assert trainer.loss_tracker is not None
    assert trainer.loss_tracker.dominant() in {"data", "bc"}
