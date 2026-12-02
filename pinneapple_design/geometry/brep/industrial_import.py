"""Connect exact STEP import to conservative parameter discovery."""
from .parameter_candidates import discover_candidates
from .step import read_step


def body_descriptors(bodies):
    result=[]
    for i, body in enumerate(bodies):
        if not body.valid:
            raise ValueError(f"Invalid CAD body {i}")
        for face in body.faces:
            row={"id":f"{i}:{face.index}", "kind":face.kind, "area_m2":face.area_m2}
            for key in ("radius","major_radius","minor_radius"):
                if key+"_m" in face.params:
                    row[key]=face.params[key+"_m"]
            result.append(row)
    return result

def inspect_step(path, *, backend="auto", heal=False):
    bodies=read_step(path,backend=backend,heal=heal)
    if not bodies:
        raise ValueError("No CAD bodies")
    descriptors=body_descriptors(bodies)
    return bodies, descriptors, discover_candidates(descriptors)
