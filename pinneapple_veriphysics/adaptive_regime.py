"""Fail-closed runtime gate and explicit candidate validation lifecycle."""
from threading import RLock

from .surrogate_gates import SurrogateGateReport, SurrogateGateResult


class RegimeBlocked(RuntimeError):
    """Inference is suspended pending independent validation."""


class AdaptiveRegimeGate:
    def __init__(self, model, monitor, required_checks=("accuracy","residual")):
        self.model, self.monitor = model, monitor
        self.required_checks = tuple(required_checks)
        if not self.required_checks:
            raise ValueError("At least one independent check required")
        self.blocked = False
        self.evidence = None
        self._lock = RLock()

    def observe(self, observed, predicted, scale=1.):
        with self._lock:
            try:
                self.evidence = self.monitor.update_residual(observed,predicted,scale)
            except Exception:
                self.blocked = True
                raise
            self.blocked |= self.evidence.requires_revalidation
            return self.evidence

    def gate_result(self):
        with self._lock:
            return SurrogateGateResult("online_regime", False if self.blocked else (True if self.evidence is not None else None),
                None if self.evidence is None else self.evidence.change_probability,
                self.monitor.threshold, "Revalidation required" if self.blocked else "No latched regime alert")

    def predict(self, *args, **kwargs):
        with self._lock:
            if self.blocked:
                raise RegimeBlocked("Model blocked by online regime gate")
            return self.model(*args, **kwargs)

    def retrain(self, train_candidate, validate_candidate, training_data, validation_data):
        """Train a separate candidate; callbacks must not mutate the active model.

        Validation data must be independently held out by the caller.
        Failure or exception leaves the gate blocked.
        """
        with self._lock:
            self.blocked = True
            if training_data is validation_data:
                raise ValueError("Independent validation data required")
            candidate = train_candidate(training_data)
            if candidate is self.model:
                raise ValueError("Candidate must be a separate model")
            report = validate_candidate(candidate, validation_data)
            if not isinstance(report, SurrogateGateReport):
                raise TypeError("Expected VeriPhysics surrogate gate report")
            if not report.ok or any(report.get(k) is None or report.get(k).passed is not True for k in self.required_checks):
                return report
            self.monitor.reset()
            self.model = candidate
            self.evidence = None
            self.blocked = False
            return report
