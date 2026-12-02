"""Compare matched predictions and independent measurements; no certification."""
import numpy as np


def compare_measurements(predicted, measured, standard_uncertainty, absolute_tolerance):
    p,m,u=map(lambda x:np.asarray(x,float),(predicted,measured,standard_uncertainty))
    if p.ndim!=1 or not len(p) or p.shape!=m.shape or p.shape!=u.shape or not all(np.isfinite(x).all() for x in (p,m,u)) or np.any(u<=0) or not np.isfinite(absolute_tolerance) or absolute_tolerance<=0:
        raise ValueError("Invalid measurement data")
    err=p-m
    return {"count":len(p),"rmse":float(np.sqrt(np.mean(err**2))),
            "bias":float(err.mean()),"within_tolerance":bool(np.all(np.abs(err)<=absolute_tolerance)),
            "within_two_standard_uncertainties_fraction":float(np.mean(np.abs(err)<=2*u)),
            "qualification":"not_qualified","note":"Measurement independence, traceability and operating-point equivalence require external evidence"}
