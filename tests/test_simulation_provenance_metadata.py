"""Opaque metadata normalization only; no backend execution or solver data."""

import hashlib
import json

import pytest

from pinneapple_simulation.external_solvers.generic_contract import (
    SCHEMA,
    BaseAdapter,
    Capabilities,
    RawRun,
    Status,
)


class _OpaqueMetadata(BaseAdapter):
    backend = "opaque-dummy"

    def capabilities(self):
        return Capabilities(self.backend)


@pytest.mark.parametrize("reserved", ["schema", "backend", "capabilities", "checksums", "request"])
def test_extra_cannot_replace_canonical_provenance(tmp_path, reserved):
    adapter = _OpaqueMetadata()
    artifact = tmp_path / "note.txt"
    artifact.write_bytes(b"opaque metadata fixture\n")
    artifacts = {"note": str(artifact)}
    ordinary = {"note": "metadata only", "extension": {"version": 1}, "claims": ["not evaluated"]}
    baseline = adapter.normalize(
        RawRun(adapter.backend, tmp_path, Status.NOT_RUN, extra=ordinary), artifacts=artifacts
    )
    extra = {**ordinary, reserved: "extension metadata"}
    result = adapter.normalize(
        RawRun(adapter.backend, tmp_path, Status.NOT_RUN, extra=extra), artifacts=artifacts
    )
    assert result.status is Status.NOT_RUN and not result.completed
    assert result.provenance == baseline.provenance
    assert result.provenance["schema"] == result.schema == SCHEMA
    assert result.provenance["backend"] == result.backend == adapter.backend
    assert result.provenance["checksums"] == {
        "note": hashlib.sha256(artifact.read_bytes()).hexdigest()
    }
    assert result.provenance["note"] == ordinary["note"]
    assert result.provenance["extension"] == ordinary["extension"]
    assert result.provenance["claims"] == ordinary["claims"]
    assert extra[reserved] == "extension metadata"  # normalization does not modify caller metadata
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == result.to_dict()


def test_ordinary_extension_and_claims_stay_available_without_artifacts(tmp_path):
    adapter = _OpaqueMetadata()
    extra = {"note": "not run", "extension": {"version": 1}, "claims": ["not evaluated"]}
    result = adapter.normalize(
        RawRun(adapter.backend, tmp_path, Status.NOT_RUN, extra=extra), artifacts={}
    )
    assert not result.completed and result.status is Status.NOT_RUN
    assert result.provenance["checksums"] == {}
    assert all(result.provenance[name] == value for name, value in extra.items())
