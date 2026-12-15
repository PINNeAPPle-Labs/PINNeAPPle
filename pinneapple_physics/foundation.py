"""Initial declarative physics foundation; no implicit symbolic execution."""
import json

from .entities import PhysicsEntity


def _entity(id, version, kind, name, definition, dependencies=(), source=()):
    return PhysicsEntity(id, version, kind, name, json.dumps(definition, allow_nan=False),
                         tuple(dependencies), tuple(source))

def equation(id, version, *, lhs, rhs, variables, parameters=None, assumptions=(), source=()):
    if not isinstance(lhs, str) or not lhs.strip() or not isinstance(rhs, str) or not rhs.strip():
        raise ValueError("Both equation sides must be nonempty expressions")
    return _entity(id, version, "equation", id, {"lhs": lhs, "rhs": rhs,
                   "variables": variables, "parameters": parameters or {},
                   "assumptions": list(assumptions)}, source=source)

def physical_law(id, version, *, equations, assumptions=(), source=()):
    if not equations or any(e.kind != "equation" for e in equations):
        raise ValueError("A physical law requires equation entities")
    return _entity(id, version, "law", id, {"assumptions": list(assumptions)},
                   [e.ref() for e in equations], source)

def material(id, version, *, properties, validity_domain, source=()):
    return _entity(id, version, "material", id, {"properties": properties,
                   "validity_domain": validity_domain}, source=source)

def physical_model(id, version, *, entities, assumptions=(), source=()):
    if not entities or any(e.kind not in ("equation", "law", "material", "model") for e in entities):
        raise ValueError("A model requires physical definitions")
    return _entity(id, version, "model", id, {"assumptions": list(assumptions)},
                   [e.ref() for e in entities], source)

def edit_equation(entity, *, version, lhs=None, rhs=None):
    if entity.kind != "equation":
        raise TypeError("Expected equation entity")
    definition = entity.describe()["definition"]
    for key, value in (("lhs", lhs), ("rhs", rhs)):
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Equation side must be nonempty")
            definition[key] = value
    return entity.revise(version=version, definition=definition)

def from_catalog(entry, *, version):
    """Preserve provenance without inventing expressions or executable support."""
    return _entity("catalog:" + entry.id, version, "catalog_" + entry.kind, entry.name,
                   {"equation_ids": list(entry.equations), "historical_status": entry.status},
                   source=entry.source)
