"""JSON entity manifests; executable handlers are deliberately not serialized."""
import json
from pathlib import Path

from .entities import EntityRef, PhysicsEntity, PhysicsRegistry


def save_registry(registry, path):
    rows=[{"entity":e.describe(),"fingerprint":e.fingerprint()} for e in registry.search()]
    Path(path).write_text(json.dumps({"schema":"physics-entities/v1","entities":rows},indent=2,allow_nan=False),encoding="utf-8")

def load_registry(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data["schema"]!="physics-entities/v1":
        raise ValueError("Unsupported schema")
    pending={}
    for row in data["entities"]:
        d=row["entity"]
        e=PhysicsEntity(d["id"],d["version"],d["kind"],d["name"],json.dumps(d["definition"]),
                        tuple(EntityRef(**r) for r in d["dependencies"]),tuple(d["source"]))
        if e.fingerprint()!=row["fingerprint"]:
            raise ValueError("Entity fingerprint mismatch")
        key=(e.id,e.version)
        if key in pending:
            raise ValueError("Duplicate entity")
        pending[key]=e
    registry=PhysicsRegistry()
    while pending:
        ready=[k for k,e in pending.items() if all((d.id,d.version) not in pending for d in e.dependencies)]
        if not ready:
            raise ValueError("Cyclic dependencies")
        for key in ready:
            registry.register(pending.pop(key))
    return registry
