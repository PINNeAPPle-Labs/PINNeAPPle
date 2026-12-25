"""Retrospective aggregate count audit; no media content or individual records retained."""
from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from datetime import date
from typing import BinaryIO

import numpy as np

SOURCE_SHA = "09b4eb71295752705e472ebefeac9d2afab4177b7a818af795dea62744a48eb2"
SOURCE_URL = ("https://raw.githubusercontent.com/ZhaoyiW/YouTube-Trending-Video-Analysis/"
              "5dc260b68ed054ba460b53817faa0158e9367c5f/USvideos.csv")
HORIZONS = (1,2,3,5,7)
LAGS = 16
SEED = 11817
BLOCKS = {"train":("2017-11-14","2018-02-14"),
          "dev":("2018-02-15","2018-04-07"),
          "locked":("2018-04-08","2018-06-14")}


class HashingReader(io.RawIOBase):
    """Transient stream; digest bytes, never write raw rows or personal fields."""
    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buf):
        part = self.stream.read(len(buf))
        self.digest.update(part)
        buf[:len(part)] = part
        return len(part)


def aggregate(stream):
    """Read only calendar date and category number; discard all other row fields immediately."""
    wrapped = HashingReader(stream)
    totals, entertainment = Counter(),Counter()
    with io.TextIOWrapper(io.BufferedReader(wrapped),encoding="utf-8",newline="") as text:
        reader=csv.reader(text)
        header=next(reader)
        date_col,category_col=header.index("trending_date"),header.index("category_id")
        for row in reader:
            yy,dd,mm=row[date_col].split(".")
            day=date(2000+int(yy),int(mm),int(dd)).isoformat()
            category=int(row[category_col])
            totals[day]+=1
            if category==24:
                entertainment[day]+=1
    if wrapped.digest.hexdigest()!=SOURCE_SHA:
        raise ValueError("pinned source digest mismatch")
    days=np.asarray(sorted(totals),dtype="U10")
    count=np.asarray([entertainment[d] for d in days],dtype=int)
    total=np.asarray([totals[d] for d in days],dtype=int)
    if len(days)<100 or np.any(total>200) or np.any(count<0) or np.any(count>total):
        raise ValueError("unexpected aggregate count contract")
    return days,count,total


def windows(days,count,block):
    """Strictly contiguous calendar histories and targets within one chronological block."""
    lo,hi=BLOCKS[block]
    selected=(days>=lo)&(days<=hi)
    ds=days[selected]
    y=count[selected]
    calendar=ds.astype("datetime64[D]").astype(int)
    rows,targets,origins=[],[],[]
    for t in range(LAGS-1,len(y)-max(HORIZONS)):
        span=calendar[t-LAGS+1:t+max(HORIZONS)+1]
        if not np.all(np.diff(span)==1):
            continue
        rows.append(y[t-LAGS+1:t+1])
        targets.append(y[t+np.asarray(HORIZONS)])
        origins.append(ds[t])
    if not rows:
        raise ValueError("insufficient contiguous historical windows")
    return np.asarray(rows),np.asarray(targets),np.asarray(origins)


def study(days,count,total):
    all_days=np.arange(days[0],(np.datetime64(days[-1])+np.timedelta64(1,"D")).astype(str),
                       dtype="datetime64[D]").astype("U10")
    return {"observed_days":len(days),"missing_days":np.setdiff1d(all_days,days).tolist(),
            "rows":int(total.sum()),"category_24_rows":int(count.sum()),"min_count":int(count.min()),
            "max_count":int(count.max()),"max_total":int(total.max()),
            "windows":{key:len(windows(days,count,key)[0]) for key in BLOCKS}}
