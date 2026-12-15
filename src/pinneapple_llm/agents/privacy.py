"""Separate user-facing events from persistent audit metadata."""
import time

_SAFE = frozenset({"type", "agent", "depth", "tool", "ok", "turn_id", "run_id", "status"})

def audit_event(event):
    out = {"timestamp": time.time()}
    for key in _SAFE:
        value = event.get(key)
        if isinstance(value, (str, int, bool)) and (not isinstance(value,str) or len(value) <= 128):
            out[key] = value
    return out

def export_manifest(artifacts):
    """Export only producer identifiers and hashes, never raw payloads."""
    return [{"producer": a.producer, "sha256": a.digest} for a in artifacts]
