"""Stage 3: put every method's answers through the verification layer.

    python examples/end_to_end/airfrans_verification/03_validate.py

For each method the layer records: what ran (convergence, mesh quality, finiteness, no-penetration), what the physics
says (no-slip at the wall, the drag decomposition, the sign of the friction, the stagnation pressure, the lift the
pressure integrates to against the lift the circulation implies), one reference comparison per case against the
release's own measurement, and the Reynolds range that reference covers. Then it decides -- validated, review
required or failed -- and the reasons come out with the decision.

The result of this stage is not a score: it is the layer's verdict per method, next to the label the data alone would
give that same method, so the two can be compared. ``results/verification.json`` holds both, and one validation
dossier per method is written as HTML.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(HERE, "results")


def main() -> int:
    from pinneapple_autolab.domains import airfrans_proof as proof
    from pinneapple_veriphysics import dossier as VD

    with open(os.path.join(RESULTS, "cases.json")) as handle:
        cases = json.load(handle)["cases"]
    truth = {row["identity"]["case_id"]: row["truth"] for row in cases}

    judgements, errors, case_files, dossiers = {}, {}, {}, {}
    os.makedirs(os.path.join(RESULTS, "dossiers"), exist_ok=True)
    for variant in proof.VARIANT_KEYS:
        folder = os.path.join(RESULTS, "simulations", variant)
        if not os.path.isdir(folder):
            print(f"{variant}: no records, skipped")
            continue
        records = []
        for case_id in truth:
            path = os.path.join(folder, f"{case_id}.json")
            if os.path.exists(path):
                records.append(json.load(open(path)))
        if not records:
            continue
        per_case = {r["case_id"]: proof.quantity_errors(r, truth[r["case_id"]]) for r in records}
        judged = proof.judge(variant, records, truth)
        case = judged.pop("case")
        judged.pop("assessment")
        judgements[variant] = judged
        errors[variant] = per_case
        case_files[variant] = [r["case_id"] for r in records]
        # the same layer, on one case at a time: a method can answer one section and miss the next, and the
        # per-case verdict is what says which
        per_case_status = {}
        for record in records:
            one = proof.judge(variant, [record], {record["case_id"]: truth[record["case_id"]]})
            per_case_status[record["case_id"]] = one["status"]
        judgements[variant]["per_case"] = per_case_status
        target = os.path.join(RESULTS, "dossiers", f"{variant}.html")
        VD.ValidationDossier.from_case(case).write(target)
        dossiers[variant] = target
        print(f"{variant:12s} {judged['status']:16s} {judged['reason'][:96]}")

    table = proof.detection_table(judgements, errors)
    payload = {"tolerance_pct": proof.DECLARED_TOLERANCE_PCT, "judgements": judgements, "errors": errors,
               "case_files": case_files, "dossiers": dossiers, "detection": table}
    with open(os.path.join(RESULTS, "verification.json"), "w") as handle:
        json.dump(payload, handle, indent=1)
    print("\n" + "=" * 100)
    for row in table["rows"]:
        print(f"{row['title']:44s} mean |dCd| {row['mean_cd_error_pct']:6.1f} %   mean |dCl| "
              f"{row['mean_cl_error_pct']:6.1f} %   accuracy: {'accept' if row['accuracy_says_valid'] else 'reject':6s}"
              f"   layer: {row['layer_status']}")
    print(f"\n{len(table['rows'])} methods, {table['agree']} agreements between the two readings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
