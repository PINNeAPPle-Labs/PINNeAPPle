"""Stage measured factual marker transcriptions and exact compact native cavity fields.

The source article/published figures are not redistributed. The public numeric
archive contains a full coarse native solution and lossless selected central
planes and actual Cartesian grid axes from the original six runs.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from import_dec25_actual import archive, select, stage
from import_supplementary_contracts import dump, sha, arrays

NAME="campaign_native_3d_experimental_water_cavity_data"
RUNS=("n16_dt1","n24_dt1","n32_dt1","n32_dt2","n40_dt1","n48_dt1")

def pack(**a):
    out=io.BytesIO();np.savez_compressed(out,**a);return out.getvalue()

def run(inp,out):
    b=archive(inp,"PINNeAPPle_native_3D_water_cavity_experiment.zip")
    assert b[1]=="6292e403460169500e0fba80f6d2da91356d4d1dfade3d07aa196f1b61feab38"
    d=b[0]; meta=json.loads(d["catalog_metadata.json"])
    assert sha(d["measured_profiles.csv"])==meta["measured_csv_sha256"]
    r=json.loads(d["outputs/comparison_metrics.json"])
    rows=list(csv.DictReader(io.StringIO(d["outputs/measured_predicted.csv"].decode())))
    assert len(rows)==72
    # Only factual numeric marker sample coordinates, component, attribution and numerical predictions.
    keys=("figure","pdf_page","time","x","y","z_solver","component","velocity_over_lid_speed",
          "digitization_position_bound","digitization_velocity_bound",*RUNS)
    normal={"reference__"+k:np.asarray([row[k] if k=="component" else float(row[k]) for row in rows]) for k in keys}
    for label in RUNS:
        p=normal["reference__"+label];y=normal["reference__velocity_over_lid_speed"]
        np.testing.assert_allclose(np.linalg.norm(p-y)/np.linalg.norm(y),r["metrics"][label]["relative_l2"],rtol=1e-12)
    # Selected own numerical outputs only: no article PDF, figure pixels or source diagram.
    ev=select(d,lambda k:k in ("README.md","catalog_metadata.json","outputs/comparison_metrics.json","outputs/n16_dt1.npz","outputs/native_3d_slices.png","outputs/profile_comparison.png") or k.endswith("_diagnostics.json"))
    transforms=[]
    for label in RUNS:
        n=f"outputs/{label}.npz"; a=arrays(d[n]);c=a["coordinates"]
        x,y,z=c[:,0,0,0],c[0,:,0,1],c[0,0,:,2]
        assert np.array_equal(c[...,0],np.broadcast_to(x[:,None,None],c.shape[:-1]))
        assert np.array_equal(c[...,1],np.broadcast_to(y[None,:,None],c.shape[:-1]))
        assert np.array_equal(c[...,2],np.broadcast_to(z[None,None,:],c.shape[:-1]))
        g=f"compact/{label}_cartesian_axes.npz"
        ev[g]=pack(x=x,y=y,z=z,dimensions_m=np.array(meta["experimental_geometry_m"]),shape=np.array(c.shape[:-1]))
        # Select actual stored central span plane, not an interpolation or a claim about the exact geometric mid-plane.
        k=len(z)//2;v=f"compact/{label}_central_span_cell_plane.npz"
        ev[v]=pack(coordinates=c[:,:,k,:],time=a["time"],velocity=a["velocity"][:,:,:,k,:],
                   pressure_correction=a["pressure_correction"][:,:,:,k],span_cell_index=np.array(k))
        transforms.extend([{"name":g,"source_member":n,"source_sha256":sha(d[n]),"public_sha256":sha(ev[g]),"transform":"Exact original Cartesian coordinate axes and documented apparatus dimensions"},
                           {"name":v,"source_member":n,"source_sha256":sha(d[n]),"public_sha256":sha(ev[v]),"transform":"Lossless selection of stored central span cell plane, all seven times; no interpolation"}])
    # Only the selected numeric factual fields, not digitized paper pixel locations or plot axis pixel bounds.
    o=io.StringIO();w=csv.DictWriter(o,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in rows)
    ev["compact/measured_and_native_profiles.csv"]=o.getvalue().encode()
    transforms.append({"name":"compact/measured_and_native_profiles.csv","source_member":"outputs/measured_predicted.csv","source_sha256":sha(d["outputs/measured_predicted.csv"]),"public_sha256":sha(ev["compact/measured_and_native_profiles.csv"]),"transform":"Select factual numerical sampled coordinates, uncertainty allowance and native predictions; no paper image pixel or axes metadata"})
    ev["compact/selection_manifest.json"]=json.dumps({"transforms":transforms,"source_archive_sha256":b[1],"original_figures_excluded":True,"full_original_native_volume_files_privately_retained":True},indent=2).encode()
    desc="Guermond, Migeon, Pineau, Quartapelle (2002), JFM 450, 169–199. 72 manually digitized measured velocity markers (not independent experiments) and six actual native 3D closed water cavity solver runs. Five mesh levels and one time-step refinement; finest relative L2 9.7656%, spatial convergence incomplete. Full coarse native volume and exact central span cell-plane data and Cartesian axes for each run; other full native volumes retained privately."
    e=stage(out,NAME,4052,"bab1ebac871a953fca3a01fe81240edc23d73d03",[b],ev,normal,{"reference":{"n":72,"description":"72 attributed published factual velocity marker observations with six original numerical predictions"}},"Native 3D water cavity measured profile comparison",desc,"NOT_RUN",
      license="Apache-2.0 (original numerical outputs); attributed factual measurements, source article copyright retained",
      verification="Research comparison against measured velocity markers; finest relative L2 9.7656%, no measured pressure or spanwise velocity; spatial convergence incomplete. No VeriPhysics assessment or industrial qualification.",
      units={k:("B/U" if k=="time" else "B" if k in ("x","y","z_solver","digitization_position_bound") else "U" if k in ("velocity_over_lid_speed","digitization_velocity_bound",*RUNS) else "1") for k in keys},
      extras={"citation":meta["source"],"license_note":meta["license"],"split_rule":"One apparatus across three times and three planes; no training split"})
    dump(out/"manifest.fragment.json",{"models":{},"datasets":{NAME:e}})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("inputs",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.inputs,a.out)
