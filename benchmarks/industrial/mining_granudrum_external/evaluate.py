"""Evaluate frozen gates against independent published scalar measurements, never retune inputs."""
import json, pathlib, hashlib, math
P=pathlib.Path(__file__).parent
ref={"dynamic_repose_mean_deg":39.47,"roughness_index_mean":1.77,"experimental_images":100,"source":"https://doi.org/10.1002/cite.70104","license":"CC BY (article)"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def val(v,lim):return None if v is None else bool(v<=lim)
out={"decision":"REJECT / external-reference screening; not experimental qualification","reference":ref,"predeclared_sha256":sha(P/"preregistered.json"),
"runs":{},"conditions_match_gate":False,"raw_experimental_frames_available":False,
"limitations":["Standard nominal apparatus dimensions/half fill only; experiment-specific fill and microcontact properties absent.",
"Native Hertz/Cundall-Strack model differs from Rocky linear spring/dashpot and Type C rolling model; no calibrated conversion.",
"Softened modulus and 48-facet cylindrical wall need refinement. Sphere overlap/radius must meet predeclared gate.",
"Published physical means only; no measured image sequence variance or uncertainty bands available, so no pixelwise MAE comparison.",
"One startup and one measurement revolution are minimum screening; longer stationary windows and multiple seeds required."]}
for tag in ("dt4em05","dt2em05"):
    p=P/f"raw_report_{tag}.json"
    f=P/f"actual_frames_{tag}.npz"
    if not p.is_file():continue
    r=json.loads(p.read_text())
    angle=r["angle_mean_deg"];rough=r["roughness_mean"];ad=None if angle is None else abs(angle-ref["dynamic_repose_mean_deg"]);rd=None if rough is None else abs(rough-ref["roughness_index_mean"])
    out["runs"][tag]={"raw_report_sha256":sha(p),"actual_frames_sha256":sha(f),"n":r["n"],"dt_s":r["dt"],"duration_s":r["duration_s"],
    "angle_mean_deg":angle,"angle_abs_error_deg":ad,"roughness_mean":rough,"roughness_abs_error":rd,
    "max_penetration_ratio":r["max_penetration_ratio"],"escape_steps":r["escape_steps"],"measurement_frames":r["actual_measurement_frames"],
    "split_window_angle_diff_deg":r["split_mean_angle_difference_deg"],
    "gates":{"angle":val(ad,5),"roughness":val(rd,.20),"overlap":val(r["max_penetration_ratio"],.05),"escaped":r["escape_steps"]==0,
    "split_window_angle":val(r["split_mean_angle_difference_deg"],5),"frames":r["actual_measurement_frames"]==20 and all(q is not None for q in r["angles_deg"]) and all(q is not None for q in r["roughness"])}}
if len(out["runs"])==2:
    a,b=out["runs"].values()
    d=abs(a["angle_mean_deg"]-b["angle_mean_deg"]) if None not in (a["angle_mean_deg"],b["angle_mean_deg"]) else None
    q=abs(a["roughness_mean"]-b["roughness_mean"]) if None not in (a["roughness_mean"],b["roughness_mean"]) else None
    out["dt_refinement"]={"angle_difference_deg":d,"roughness_difference":q,"angle_gate":val(d,2),"roughness_gate":val(q,.1)}
else:out["dt_refinement"]={"status":"NOT_RUN_OR_INCOMPLETE"}
(P/"comparison_metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(json.dumps(out,indent=2,allow_nan=False))
