"""Local field and discrete topology applicability evidence."""
import numpy as np

from .applicability import Evidence


def topology_evidence(reference,current):
    """Compare canonical topology signatures supplied by the geometry backend."""
    if reference is None or current is None:
        return Evidence("unknown",None,"missing topology signature")
    equal=reference==current
    return Evidence("inside" if equal else "outside",float(not equal),"signature comparison")

def local_field_evidence(detector,features,alpha=.05):
    """Per-location evidence; no assumption of independent spatial samples."""
    x=np.asarray(features,float)
    if x.ndim!=2 or len(x)==0:
        raise ValueError("nonempty location-by-feature matrix required")
    return tuple(detector.assess(row,alpha) for row in x)

def inference_guard(evidence,predict,*args,**kwargs):
    """Conservative wrapper; applicability is necessary, not physical approval."""
    from .applicability import aggregate
    status=aggregate(evidence)
    if status!="inside":
        return {"status":status,"prediction":None}
    return {"status":status,"prediction":predict(*args,**kwargs)}
