"""The narrow, explicit exceptions a release may rely on (F6).

A blocked component is not allowed in a commercial artifact. The only way past that is an entry in
``docs/compliance/exceptions.json`` naming the component, the scope, the approver, the reason and an expiry date.
An exception is evidence of a decision, not a workaround: it expires, and an expired one is a problem.

Schema (``pinneapple.compliance_exceptions/1``)::

    {"schema": "...", "entries": [
      {"id": "EXC-2026-001", "component": "emmiai-noether", "scope": "commercial",
       "reason": "...", "approved_by": "Name", "approved_on": "2026-12-15",
       "expires_on": "2027-06-30", "conditions": ["research use only"]}
    ]}
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "docs" / "compliance" / "exceptions.json"
SCHEMA = "pinneapple.compliance_exceptions/1"
SCOPES = ("commercial", "distribution", "release")
REQUIRED = ("id", "component", "scope", "reason", "approved_by", "approved_on", "expires_on")


def load(path: Path = PATH) -> dict:
    if not path.is_file():
        return {"schema": SCHEMA, "entries": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _date(value: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value))
    except Exception:
        return None


def active_entries(path: Path = PATH) -> list[dict]:
    today = dt.date.today()
    out = []
    for entry in load(path).get("entries", []):
        expires = _date(entry.get("expires_on", ""))
        if expires and expires >= today:
            out.append(entry)
    return out


def problems(path: Path = PATH) -> list[str]:
    out: list[str] = []
    data = load(path)
    if data.get("schema") != SCHEMA:
        out.append(f"exceptions: schema is {data.get('schema')!r}, expected {SCHEMA!r}")
    seen: set[str] = set()
    for entry in data.get("entries", []):
        missing = [k for k in REQUIRED if not entry.get(k)]
        if missing:
            out.append(f"exception {entry.get('id', '?')}: missing fields {missing}")
            continue
        if entry["id"] in seen:
            out.append(f"exception {entry['id']}: duplicate id")
        seen.add(entry["id"])
        if entry["scope"] not in SCOPES:
            out.append(f"exception {entry['id']}: unknown scope {entry['scope']!r}")
        for key in ("approved_on", "expires_on"):
            if _date(entry[key]) is None:
                out.append(f"exception {entry['id']}: {key} is not an ISO date")
        expires = _date(entry["expires_on"])
        if expires and expires < dt.date.today():
            out.append(f"exception {entry['id']}: expired on {entry['expires_on']}")
    return out


def covers(component: str, scope: str = "commercial", path: Path = PATH) -> bool:
    needle = component.strip().lower()
    for entry in active_entries(path):
        name = str(entry.get("component", "")).strip().lower()
        if needle in (name, f"extra:{name}") or name == "all":
            if entry.get("scope") in (scope, "release"):
                return True
    return False
