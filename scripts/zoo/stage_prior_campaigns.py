"""Stage the 14 previously measured independent initial LPM campaigns without merging or retraining."""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

from import_campaign import register

PR = {3790:"ad86be18a66b4764b3b30f5b8217481046a232ed",
      3791:"a8fbd1c5898826bc7b2fdbf58c2fba67883e4f66"}

RUNS = [
    ("exchanger/","smoke",3790),("exchanger_expanded/","expanded",3790),
    ("furnace/","smoke",3790),("furnace_expanded_q1/","expanded",3790),
    ("reservoir/","smoke",3790),("reservoir-expanded/","expanded",3790),
    ("structural/automotive_impact/","smoke",3790),("structural/expanded/automotive_impact/","expanded",3790),
    ("structural/drill_pipe/","smoke",3790),("structural/expanded/drill_pipe/","expanded",3790),
    ("ship/","smoke",3791),("ship_expanded/","expanded",3791),("elastoplastic/","smoke",3791),
]


def main(inputs, stage):
    raw=inputs/"PINNeAPPle_LPM_Evidencia_Nativa_Completa_2026-12-24.zip"
    model=inputs/"PINNeAPPle_LPM_Modelos_e_Datasets_2026-12-24.zip"
    seen=set()
    for prefix,suffix,pr in RUNS:
        with zipfile.ZipFile(raw) as a, zipfile.ZipFile(model) as b:
            p=prefix+"model/model.pt"
            wa,wb=a.read(p),b.read(p)
            if wa!=wb:
                raise ValueError("native and model archives disagree on original checkpoint bytes")
        h=hashlib.sha256(wa).hexdigest()
        if h in seen:
            raise ValueError("duplicate checkpoint")
        seen.add(h)
        register([raw],pr,PR[pr],h,"1.2.0",stage_dir=stage,archive_prefix=prefix,name_suffix=suffix)
    raw=inputs/"PINNeAPPle_Elastoplastico_Evidencia_Nativa.zip"
    model=inputs/"PINNeAPPle_Elastoplastico_LPM_Modelo_e_Dataset.zip"
    prefix="elastoplastic_expanded/"
    with zipfile.ZipFile(raw) as a,zipfile.ZipFile(model) as b:
        wa=a.read(prefix+"model/model.pt")
        if wa!=b.read(prefix+"model/model.pt"):
            raise ValueError("expanded coupon checkpoint differs")
    h=hashlib.sha256(wa).hexdigest()
    if h in seen:
        raise ValueError("duplicate checkpoint")
    register([raw],3791,PR[3791],h,"1.2.0",stage_dir=stage,archive_prefix=prefix,name_suffix="expanded")
    print("staged 14 distinct original trained models")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
