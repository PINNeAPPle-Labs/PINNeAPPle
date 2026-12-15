"""In-memory surrogate handle; no implicit approval or CAD inference."""

from dataclasses import dataclass, field

from .case_verification import verify_cases


@dataclass
class SurrogateModel:
    architecture: str
    model: object
    adapter: object
    dataset: object
    metrics: dict
    seed: int
    verification_status: str = field(default="NOT_EVALUATED", init=False)

    verification_report: object = field(default=None, init=False)

    def info(self):
        return {
            "architecture": self.architecture,
            "seed": self.seed,
            "metrics": dict(self.metrics),
            "verification_status": self.verification_status,
        }

    def predict(self, row):
        """Predict a prepared case in physical units; requires adapter inputs."""
        prediction, _ = self.adapter.predict_case(self.model, row, self.dataset.normalizer)
        return prediction

    def evaluate(self, records=None):
        records = self.dataset.partitions["test"] if records is None else tuple(records)
        if not records:
            raise ValueError("Evaluation requires cases")
        return self.adapter.evaluate(self.model, test=records, normalizer=self.dataset.normalizer)

    def verify(self, *, builder, required=("accuracy", "boundary", "residual"), options=None):
        self.verification_status = "NOT_EVALUATED"
        self.verification_report = None
        records = self.dataset.partitions["test"]
        cases = tuple(
            builder(self.architecture, self.adapter, self.model, records, self.dataset.normalizer)
        )
        if {c["case_id"] for c in cases} != {r["case_id"] for r in records}:
            raise ValueError("Verification must cover all held-out cases")
        report = verify_cases(cases, required=required, options=options)
        self.verification_report = {
            "status": report.status,
            "required_gates": list(required),
            "reports": report.reports,
        }
        self.verification_status = report.status
        return report

    def save(self, destination):
        from .surrogate_artifacts import save_spatial

        return save_spatial(self, destination)
