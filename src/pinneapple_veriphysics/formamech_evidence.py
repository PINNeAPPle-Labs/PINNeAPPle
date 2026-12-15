"""Authenticated local qualification receipts and experimental evidence intake."""
import hashlib
import hmac
import json
from pathlib import Path

from .formamech_3d_qualification import experimental_gate, require_deployment


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sign_evidence(doc, key):
    if not isinstance(key, bytes) or len(key)<32:
        raise ValueError("Use a secret key of at least 32 bytes")
    return {"payload":doc,"hmac_sha256":hmac.new(key,canonical(doc),hashlib.sha256).hexdigest()}


def verify_evidence(signed, key):
    expected=sign_evidence(signed["payload"],key)["hmac_sha256"]
    if not hmac.compare_digest(expected,signed["hmac_sha256"]):
        raise PermissionError("Evidence authentication failed")
    return signed["payload"]


def load_experiment(path, key, *, bundle_sha256, threshold):
    """Read laboratory-signed matched measurements; signature is not proof of physical origin."""
    doc=verify_evidence(json.loads(Path(path).read_text()),key)
    if doc["bundle_sha256"]!=bundle_sha256 or doc["source"]!="physical_measurement":
        raise ValueError("Wrong bundle or experimental source")
    for field in ("laboratory","protocol_id","specimen_id","units","case_id"):
        if not isinstance(doc[field],str) or not doc[field].strip():
            raise ValueError("Missing experimental metadata: "+field)
    result=experimental_gate(doc["measured"],doc["predicted"],doc["uncertainty"],
                             max_normalized_error=threshold)
    return {**result,"source_sha256":hashlib.sha256(canonical(doc)).hexdigest(),
            "protocol_id":doc["protocol_id"]}


def authorize(bundle, signed, key, *, require_experiment=True):
    doc=verify_evidence(signed,key)
    require_deployment(bundle,doc["receipt"],require_experiment=require_experiment)
    return doc
