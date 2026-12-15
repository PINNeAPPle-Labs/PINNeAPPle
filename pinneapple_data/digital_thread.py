"""Content-addressed engineering lineage; records claims, not physical certification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .provenance import data_hash

Stage = Literal["geometry", "mesh", "physics", "solver_config", "simulation", "dataset",
                "training", "checkpoint", "metrics", "verification", "deployment", "design_iteration"]


class ThreadNode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stage: Stage
    name: str = Field(min_length=1)
    artifact_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    parents: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


class DigitalThread:
    def __init__(self):
        self._nodes: dict[str, str] = {}

    def add(self, node: ThreadNode) -> str:
        if len(set(node.parents)) != len(node.parents):
            raise ValueError("duplicate parents")
        if any(p not in self._nodes for p in node.parents):
            raise ValueError("unknown parent")
        key = node.id
        self._nodes[key] = node.model_dump_json()
        return key

    def record_file(self, stage: Stage, name: str, path: str | Path, *,
                    parents=(), metadata=None) -> str:
        return self.add(ThreadNode(stage=stage, name=name, artifact_hash=data_hash(path),
                                   parents=tuple(parents), metadata=metadata or {}))

    def get(self, key: str) -> ThreadNode:
        return ThreadNode.model_validate_json(self._nodes[key])

    def ancestors(self, key: str) -> list[str]:
        seen = set()
        pending = list(self.get(key).parents)
        while pending:
            parent = pending.pop()
            if parent not in seen:
                seen.add(parent)
                pending.extend(self.get(parent).parents)
        return sorted(seen)

    def descendants(self, key: str) -> list[str]:
        self.get(key)
        return sorted(k for k in self._nodes if key in self.ancestors(k))

    def verify_file(self, key: str, path: str | Path) -> bool:
        return self.get(key).artifact_hash == data_hash(path)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps({"schema": 1, "nodes": [
            {"id": k, "node": json.loads(v)} for k,v in self._nodes.items()]},
            indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["schema"] != 1:
            raise ValueError("unsupported thread schema")
        graph = cls()
        for item in raw["nodes"]:
            node = ThreadNode.model_validate(item["node"])
            if node.id != item["id"] or node.id in graph._nodes:
                raise ValueError("invalid or duplicate node identity")
            graph.add(node)
        return graph


    def record_run(self, stage: Stage, name: str, artifact: str | Path, *,
                   parents, provenance, metadata=None) -> str:
        """Producer hook for simulation and training artifacts."""
        from .provenance import require
        if stage not in ("simulation", "training"):
            raise ValueError("run stage must be simulation or training")
        require(provenance)
        parents = tuple(parents)
        if not parents:
            raise ValueError("run requires input lineage")
        return self.record_file(stage, name, artifact, parents=parents,
                                metadata={**(metadata or {}), "provenance": dict(provenance)})

    def record_verification(self, name, evidence_path, *, model_id, decision):
        if self.get(model_id).stage != "checkpoint":
            raise ValueError("verification must reference a checkpoint")
        if decision not in ("APPROVED", "REVIEW", "REJECT", "UNCHECKED"):
            raise ValueError("unknown trust decision")
        return self.record_file("verification", name, evidence_path, parents=(model_id,),
                                metadata={"decision": decision})

    def record_deployment(self, name, artifact, *, model_id, verification_id):
        evidence = self.get(verification_id)
        if evidence.stage != "verification" or model_id not in evidence.parents:
            raise ValueError("verification does not refer to this model")
        if evidence.metadata.get("decision") != "APPROVED":
            raise ValueError("deployment requires recorded approval")
        return self.record_file("deployment", name, artifact,
                                parents=(model_id, verification_id))
