"""Session-owned evidence snapshots; never register model-supplied data as solver output."""
import hashlib
import json
from dataclasses import dataclass

@dataclass(frozen=True)
class Artifact:
    producer: str
    payload: str
    digest: str

class ArtifactRegistry:
    def __init__(self):
        self._items = {}

    def record(self, producer, result):
        data = json.loads(result)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256((producer + "\\0" + payload).encode()).hexdigest()
        self._items[digest] = Artifact(producer, payload, digest)
        return digest

    def resolve(self, digest):
        artifact = self._items[digest]
        return json.loads(artifact.payload)

    def verify_lineage(self, digest):
        artifact = self._items[digest]
        actual = hashlib.sha256((artifact.producer + "\\\\0" + artifact.payload).encode()).hexdigest()
        return actual == digest == artifact.digest

    def diagnostic(self, digest, code, fields, tolerances=None):
        from .diagnostics import diagnostic
        artifact = self._items[digest]
        if not self.verify_lineage(digest):
            raise ValueError('artifact integrity mismatch')
        if code in {'data.provenance', 'report.evidence_lineage'}:
            return {'code': code, 'status': 'unknown', 'artifact_sha256': digest, 'integrity_verified': True, 'detail': 'Recorded content integrity only; original source and report claims not independently verified.'}
        payload = self.resolve(digest)
        if artifact.producer in {"engineering_solve", "engineering_job", "engineering_benchmark"}:
            if payload.get("status") != "done":
                raise ValueError("solver job is not complete")
            payload = payload["result"]
        data = {}
        for name, path in fields.items():
            value = payload
            for key in path:
                value = value[key]
            data[name] = value
        result = diagnostic(code, data, tolerances)
        result["artifact_sha256"] = digest
        result["producer"] = artifact.producer
        # A hash establishes lineage, not physical independence or correct field semantics.
        result["status"] = "unknown"
        result["detail"] = "Diagnostic computed; field semantics and independent provenance require validation."
        return result
