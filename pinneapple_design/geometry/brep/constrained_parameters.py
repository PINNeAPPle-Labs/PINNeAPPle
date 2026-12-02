"""Explicit parameter bounds and coupled constraints for CAD regeneration."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Bound:
    name: str
    lower: float
    upper: float
    def __post_init__(self):
        if not all(map(math.isfinite,(self.lower,self.upper))) or self.lower>self.upper:
            raise ValueError("invalid bounds")

def validate_parameters(values,bounds,constraints=()):
    bounds=tuple(bounds)
    names={b.name for b in bounds}
    if len(names)!=len(bounds) or set(values)!=names:
        return ("parameter schema mismatch",)
    errors=[]
    for b in bounds:
        v=values[b.name]
        if not math.isfinite(v) or not b.lower<=v<=b.upper:
            errors.append(b.name+": outside bounds")
    if not errors:
        for name,check in constraints:
            if not bool(check(dict(values))):
                errors.append(name)
    return tuple(errors)

def generate_variant(values,bounds,constraints,regenerate,verify):
    errors=validate_parameters(values,bounds,constraints)
    if errors:
        return None,errors
    candidate=regenerate(dict(values))
    if verify(candidate) is not True:
        return None,("geometry verification failed",)
    return candidate,()
