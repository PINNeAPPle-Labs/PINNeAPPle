"""Torch tensor operators and adapters to existing grid differentiation."""
import json

from .entities import PhysicsEntity


def dot(a,b):
    if a.shape != b.shape or a.ndim < 1:
        raise ValueError("Equal vector shapes required")
    return (a*b).sum(dim=-1)

def trace(a):
    if a.ndim < 2 or a.shape[-1] != a.shape[-2]:
        raise ValueError("Square matrices required")
    return a.diagonal(dim1=-2,dim2=-1).sum(dim=-1)

def divergence(components, axes, *, grid, method):
    from .symbolic_pde.gradient_backends import grid_derivative
    if not components or len(components)!=len(axes) or len(set(axes))!=len(axes):
        raise ValueError("One component per distinct axis required")
    if any(c.shape != components[0].shape for c in components):
        raise ValueError("Component shapes must match")
    return sum(grid_derivative(c,[a],grid=grid,method=method) for c,a in zip(components,axes, strict=False))

def laplacian(field, axes, *, grid, method):
    from .symbolic_pde.gradient_backends import grid_derivative
    if not axes or len(set(axes))!=len(axes):
        raise ValueError("Distinct axes required")
    return sum(grid_derivative(field,[a,a],grid=grid,method=method) for a in axes)

def register_operators(registry):
    from .symbolic_pde.gradient_backends import grid_derivative
    for name, handler, contract in [
        ("dot",dot,"equal vector shapes; last axis"),
        ("trace",trace,"square trailing matrix axes"),
        ("partial",grid_derivative,"structured grid; explicit axes and backend"),
        ("divergence",divergence,"Cartesian components on common structured grid"),
        ("laplacian",laplacian,"Cartesian structured grid")]:
        e=registry.register(PhysicsEntity("math."+name,"1","operator",name,
            json.dumps({"contract":contract}),source=("pinneapple_physics.symbolic_pde.gradient_backends",) if name in ("partial","divergence","laplacian") else ("torch",)))
        registry.bind(e.ref(),"evaluate",handler)
    return registry
