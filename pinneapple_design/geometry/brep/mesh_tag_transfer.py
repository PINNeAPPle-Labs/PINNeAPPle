"""Transfer CAD face assignments onto a newly tessellated boundary."""
import numpy as np


def boundary_tags(face_ids, assignments, *, require_all=True):
    ids=np.asarray(face_ids)
    if ids.ndim!=1:
        raise ValueError("one face ID per boundary element required")
    keys={str(i) for i in ids}
    missing=set(assignments)-keys
    if missing:
        raise ValueError("assigned faces absent from mesh: "+", ".join(sorted(missing)))
    if require_all and keys-set(assignments):
        raise ValueError("unassigned boundary faces")
    return [assignments.get(str(i)) for i in ids]
