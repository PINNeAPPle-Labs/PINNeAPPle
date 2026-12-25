"""Retrospective historical software benchmark: no prospective forecasts or trading decisions."""
from __future__ import annotations

import csv
import hashlib
import io
from datetime import date

import numpy as np

SOURCE_SHA = "68349ef41ecc0cf35fa00ba0d9d63ec93b45a5182c37d2bb9a368fcd654bfeaa"
SOURCE_COMMIT = "c023dd8b8f879610641a7391c0394c3bbb42d0f7"
HORIZONS = (1,2,5,10,20)
SEED = 11617
# Historical-only block boundaries fixed before model execution.
BLOCKS = {"train": ("1999-01-01","2014-12-31"),
          "dev": ("2015-01-01","2019-12-31"),
          "locked": ("2020-01-01","2024-12-31")}


def parse_pinned(raw):
    """Read only exact legacy snapshot; no data replacement, interpolation or current feeds."""
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:
        raise ValueError("historical source digest mismatch")
    dates,values=[],[]
    for row in csv.reader(io.StringIO(raw.decode("utf-8"))):
        if len(row)!=3 or row[1]!="Euro" or row[2] in ("","."):
            continue
        d=date.fromisoformat(row[0]).isoformat()
        v=float(row[2])
        if not np.isfinite(v) or v<=0:
            raise ValueError("invalid source observation")
        if d<="2024-12-31":
            dates.append(d)
            values.append(v)
    d=np.asarray(dates,dtype="U10")
    v=np.asarray(values,dtype=float)
    if len(v)<1000 or np.any(d[1:]<=d[:-1]):
        raise ValueError("historical source dates missing or unsorted")
    return d,v


def returns(values):
    """Legacy single-observation percentage logarithmic difference."""
    v=np.asarray(values,dtype=float)
    if v.ndim!=1 or not np.isfinite(v).all() or np.any(v<=0):
        raise ValueError("positive finite scalar observations required")
    return 100*np.diff(np.log(v))


def windows(dates,values,block):
    """All inputs AND output dates inside one block, including preceding quote for first return."""
    begin,end=BLOCKS[block]
    mask=(dates>=begin)&(dates<=end)
    d=dates[mask]
    r=returns(values[mask])
    rows,targets,origins=[],[],[]
    for i in range(31,len(r)-max(HORIZONS),2):
        rows.append(r[i-31:i+1])
        targets.append(r[i+np.asarray(HORIZONS)])
        origins.append(d[i+1])
    if not rows:
        raise ValueError("empty historical block")
    return np.asarray(rows),np.asarray(targets),np.asarray(origins)


def study(dates,values):
    """Independent algebraic telescoping and chronology audit, not economic validation."""
    r=returns(values)
    return {"telescoping_abs_error":float(abs(r.sum()-100*np.log(values[-1]/values[0]))),
            "observations":len(values),"first":dates[0],"last":dates[-1],
            "blocks":{key:{"first":str(dates[(dates>=b)&(dates<=e)][0]),
                           "last":str(dates[(dates>=b)&(dates<=e)][-1]),
                           "windows":len(windows(dates,values,key)[0])}
                     for key,(b,e) in BLOCKS.items()}}
