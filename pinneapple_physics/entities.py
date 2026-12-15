"""Composable physics metadata. Registration does not imply executable support."""
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class EntityRef:
    id: str
    version: str
    fingerprint: str

@dataclass(frozen=True)
class PhysicsEntity:
    id: str
    version: str
    kind: str
    name: str
    definition_json: str = "{}"
    dependencies: tuple[EntityRef, ...] = ()
    source: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.id, self.version, self.kind, self.name)):
            raise ValueError("Entity identity must be nonempty")
        definition = json.loads(self.definition_json)
        if not isinstance(definition, dict):
            raise ValueError("Definition must be a JSON object")
        object.__setattr__(self, "definition_json", json.dumps(definition, sort_keys=True, separators=(",", ":"), allow_nan=False))
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(self, "source", tuple(self.source))
        if any(not isinstance(d, EntityRef) for d in self.dependencies):
            raise TypeError("Dependencies must be pinned EntityRef objects")

    def describe(self):
        return {"id": self.id, "version": self.version, "kind": self.kind,
                "name": self.name, "definition": json.loads(self.definition_json),
                "dependencies": [vars(d).copy() for d in self.dependencies],
                "source": list(self.source)}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.describe(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def ref(self):
        return EntityRef(self.id, self.version, self.fingerprint())

    def revise(self, *, version, definition):
        if version == self.version:
            raise ValueError("Revision requires a new version")
        return replace(self, version=version, definition_json=json.dumps(definition, allow_nan=False))

class PhysicsRegistry:
    def __init__(self):
        self._entities = {}
        self._handlers = {}

    def register(self, entity: PhysicsEntity):
        key = (entity.id, entity.version)
        if key in self._entities and self._entities[key] != entity:
            raise ValueError("Conflicting immutable entity version")
        for dep in entity.dependencies:
            if self.load(dep.id, dep.version).fingerprint() != dep.fingerprint:
                raise ValueError("Dependency fingerprint mismatch")
        self._entities[key] = entity
        return entity

    def load(self, id, version):
        return self._entities[(id, version)]

    def search(self, query="", *, kind=None):
        q = query.casefold()
        return tuple(e for _, e in sorted(self._entities.items())
                     if (kind is None or e.kind == kind) and q in (e.id + " " + e.name).casefold())

    def bind(self, ref: EntityRef, operation: str, handler: Callable[..., Any]):
        if self.load(ref.id, ref.version).ref() != ref:
            raise ValueError("Entity fingerprint mismatch")
        if not operation or not callable(handler):
            raise ValueError("Operation and callable required")
        key = (ref, operation)
        if key in self._handlers:
            raise ValueError("Operation already bound")
        self._handlers[key] = handler

    def capabilities(self, ref):
        return tuple(sorted(op for r, op in self._handlers if r == ref))

    def execute(self, ref, operation, **kwargs):
        try:
            handler = self._handlers[(ref, operation)]
        except KeyError:
            raise NotImplementedError(f"Unsupported operation: {operation}") from None
        return handler(**kwargs)
