"""Explicit dataset capabilities; unknown evidence is never treated as validation."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pinneapple_core.ontology import PhysicalSystem


class PhysicsDatasetCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    system: PhysicalSystem
    source: str
    license: str
    content_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    kind: Literal["simulation", "experimental", "synthetic", "mixed"]
    fidelity: str = ""
    coverage: dict[str, tuple[float, float]] = Field(default_factory=dict)
    architectures: list[str] = Field(default_factory=list)
    sampling: str = ""
    uncertainty: dict[str, float] = Field(default_factory=dict)
    calibration_ref: str = ""
    benchmark_refs: list[str] = Field(default_factory=list)
    lineage_refs: list[str] = Field(default_factory=list)
    validation_refs: list[str] = Field(default_factory=list)
    snapshot_ref: str = ""

    @model_validator(mode="after")
    def validate_coverage(self):
        import math
        for name, (lo, hi) in self.coverage.items():
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                raise ValueError(f"invalid coverage for {name}")
        return self


class PhysicsDataRegistry:
    def __init__(self):
        self._cards = {}

    def register(self, card: PhysicsDatasetCard):
        key = (card.dataset_id, card.version)
        payload = card.model_dump_json()
        if key in self._cards and self._cards[key] != payload:
            raise ValueError("version already registered with different metadata")
        self._cards[key] = payload

    def get(self, dataset_id, version):
        return PhysicsDatasetCard.model_validate_json(self._cards[(dataset_id, version)])

    def search(self, *, architecture=None, equation=None, fidelity=None, kind=None, bounds=None):
        result = []
        for key in sorted(self._cards):
            card = self.get(*key)
            if architecture and architecture not in card.architectures:
                continue
            if equation and equation not in [e.name for e in card.system.governing_equations]:
                continue
            if fidelity and fidelity != card.fidelity:
                continue
            if kind and kind != card.kind:
                continue
            if bounds and any(n not in card.coverage or not
                (card.coverage[n][0] <= lo <= hi <= card.coverage[n][1])
                for n,(lo,hi) in bounds.items()):
                continue
            result.append(card)
        return result

    def save(self, path):
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps([json.loads(v) for v in self._cards.values()],
                                         indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path
        registry = cls()
        for item in json.loads(Path(path).read_text(encoding="utf-8")):
            registry.register(PhysicsDatasetCard.model_validate(item))
        return registry
