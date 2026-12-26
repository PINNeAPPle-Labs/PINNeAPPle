"""Stage exact Hogendoorn et al. CC BY 4.0 measured pipe data and native numerical results."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from import_dec25_actual import archive, select, stage
from import_supplementary_contracts import dump

def run(inp,out):
    b=archive(inp,"PINNeAPPle_experimental_pipe.zip")
    assert b[1]=="b84d74be295ac5eaaa953e060f37415acd1ccdd181effd1302f1af87963b2189"
    e=select(b[0],lambda k:k.startswith(("data/","outputs/")) or k=="README.md")
    assert len([k for k in e if k.endswith(".npz")])==40
    rows=list(csv.DictReader(io.StringIO(e["outputs/measured_predicted.csv"].decode())))
    assert len(rows)==40
    normal={"reference__"+k:np.asarray([r[k] if k in ("source_file","fluid") else float(r[k]) for r in rows]) for k in rows[0]}
    name="campaign_experimental_delft_laminar_pipe_data"
    dataset=stage(out,name,4046,"3ce0e42742926617e7341a1dac6a8a6db8196fed",[b],e,normal,{"reference":{"n":40,"description":"40 actual native radial FV results at four mesh levels and ten independently measured observations"}},"TU Delft measured circular laminar pipe friction factor","Hogendoorn, Chandra, Krishnan, Poelma (2021), 4TU.ResearchData DOI 10.4121/16586954.v1, CC BY 4.0. Ten measured observations from two original single-phase groups; forty actual radial steady laminar FV solves. Relative L2 1.969862%, MARE 1.426542%; not a 3D validation or uncertainty-bounded production approval.","NOT_RUN",license="CC-BY-4.0",units={"diameter_m":"m","diameter_reported_tolerance_m":"m"})
    dump(out/"manifest.fragment.json",{"models":{},"datasets":{name:dataset}})

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("inputs",type=Path); p.add_argument("out",type=Path); a=p.parse_args();run(a.inputs,a.out)
