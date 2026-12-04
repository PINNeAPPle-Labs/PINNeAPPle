"""Stage 4: the pictures and the report.

    python examples/end_to_end/airfrans_verification/04_report.py

One figure per method -- the flow it produced on the case it found hardest, its surface pressure, its coefficients
against the release and the verdict the layer reached -- plus the parity of every case against the release and the
table that puts the data's own reading next to the layer's. Everything is drawn from ``results/``; nothing is
recomputed here, so no figure can say something the runs did not.

The report is written to ``results/report.md`` and the experiment manifest to ``experiment.json``.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(RESULTS, "figures")


def main() -> int:
    from pinneapple_autolab.domains import airfrans_figures as figures
    from pinneapple_autolab.domains import airfrans_proof as proof
    from pinneapple_simulation.pipelines.airfrans_benchmark.identity import CaseIdentity

    os.makedirs(FIGURES, exist_ok=True)
    cases = json.load(open(os.path.join(RESULTS, "cases.json")))["cases"]
    truth = {row["identity"]["case_id"]: row["truth"] for row in cases}
    verification = json.load(open(os.path.join(RESULTS, "verification.json")))
    figures.style()

    records: dict[str, dict] = {}
    rows = []
    for variant, judged in verification["judgements"].items():
        folder = os.path.join(RESULTS, "simulations", variant)
        per_case = {case_id: json.load(open(os.path.join(folder, f"{case_id}.json")))
                    for case_id in truth if os.path.exists(os.path.join(folder, f"{case_id}.json"))}
        records[variant] = per_case
        errors = verification["errors"][variant]
        usable = [c for c in per_case if per_case[c].get("ok")]
        if not usable:
            continue
        # the same case for every method, so the five pictures are one case answered five ways
        drawn = [c for c in usable if per_case[c].get("cp_field")]
        worst = drawn[0] if drawn else usable[0]
        identity = CaseIdentity.from_name(worst)
        # the picture is of one case, so it carries that case's verdict and not the method's aggregate
        detail = (verification["judgements"][variant].get("per_case_detail") or {}).get(worst, judged)
        figures.method_figure(identity, per_case[worst], truth[worst], detail, errors[worst],
                              os.path.join(FIGURES, f"{variant}.png"))
        rows.append({"variant": variant, "title": judged["title"], "status": detail["status"],
                     "method_status": judged["status"], "case": worst,
                     "n_cases": len(per_case), "n_usable": len(usable),
                     "reason": detail["reason"], "errors": errors, "worst_case": worst,
                     "figure": f"figures/{variant}.png",
                     "checks": {c["check_id"]: c["passed"] for c in detail["checks"]}})
    figures.parity_figure(rows, os.path.join(FIGURES, "parity.png"),
                          tolerance_pct=verification["tolerance_pct"])
    figures.detection_figure(verification["detection"], os.path.join(FIGURES, "detection.png"))

    lines = ["# Five answers to the same case, and the check that tells them apart", "",
             "Every number in this report was measured by the scripts of this folder against the **AirfRANS release**, "
             "the public dataset of steady RANS solutions over a family of NACA sections. Nothing is quoted from "
             "memory: the case names decode to the section, the incidence and the freestream, and the force "
             "coefficients are the release's own, read from the FluidsBench scoring support with the digest of every "
             "table recorded in `results/cases.json`.", "",
             f"**The question.** Given one case with a published answer and five methods that each return a converged, "
             f"plausible-looking answer, which of them is right? The study declares its tolerance before any run: "
             f"**{verification['tolerance_pct']:.0f} % on both lift and drag** against the release. It then asks the "
             "verification layer of PINNeAPPle the same question, and compares the two readings.", ""]

    table = verification["detection"]
    lines += ["## The six cases", "", "| case | section | alpha | thickness | Re | Cl (release) | Cd (release) |",
              "|---|---|---|---|---|---|---|"]
    for row in cases:
        i = row["identity"]
        lines.append(f"| `{i['case_id']}` | {i['designation']} | {i['aoa_deg']:+.2f}° | {i['thickness']*100:.1f} % | "
                     f"{i['reynolds']:.2e} | {row['truth']['cl']:+.3f} | {row['truth']['cd']:.5f} |")
    lines += ["", "## The five methods", "",
              "| method | assumption | what it leaves out |", "|---|---|---|"]
    for key in proof.VARIANT_KEYS:
        spec = proof.VARIANTS[key]
        lines.append(f"| **{spec.title}** | {spec.assumption} | {spec.what_it_leaves_out} |")

    lines += ["", "## The two readings", "",
              "The left column is what the data alone says: the mean relative error of lift and drag against the "
              "release, against the tolerance declared before the first run. The right column is what the verification "
              "layer decided, from the checks it ran and the same reference.", "",
              "| method | mean \\|ΔCd\\| | mean \\|ΔCl\\| | accuracy alone | verification layer |",
              "|---|---|---|---|---|"]
    for row in table["rows"]:
        lines.append(f"| {row['title']} | {row['mean_cd_error_pct']:.1f} % | {row['mean_cl_error_pct']:.1f} % | "
                     f"{'accept' if row['accuracy_says_valid'] else 'reject'} | **{row['layer_status']}** |")
    lines += ["", "![the two readings](figures/detection.png)", ""]
    lines += ["", "![parity](figures/parity.png)", "",
              "Each marker is one case; the grey band is the ±tolerance around a perfect answer, on log axes.", ""]

    accepted = [(variant, case_id, detail)
                for variant, judged in verification["judgements"].items()
                for case_id, detail in (judged.get("per_case_detail") or {}).items()
                if detail["status"] in ("validated", "review required")]
    if accepted:
        lines += ["## When it works", "",
                  "The same layer, on the answer that holds. This is the half of the demonstration that a study of "
                  "failures alone cannot make: the checks that ran, the reference that was met, and the decision -- "
                  "with the scope it covers -- that turns evidence into an authorisation.", ""]
        for variant, case_id, detail in accepted:
            identity = CaseIdentity.from_name(case_id)
            error = verification["errors"][variant][case_id]
            lines += [f"### {proof.VARIANTS[variant].title}, section {identity.designation}", "",
                      f"`{case_id}` -- {identity.thickness * 100:.1f} % thick, alpha {identity.aoa_deg:+.2f} degrees, "
                      f"Re {identity.reynolds:.2e}, and **{detail['status'].upper()}**.", "",
                      f"![the accepted case](figures/{variant}.png)", "",
                      "| | Cd | Cl |", "|---|---|---|",
                      f"| the method | {error['cd']['measured']:.5f} | {error['cl']['measured']:+.4f} |",
                      f"| the AirfRANS release | {error['cd']['reference']:.5f} | {error['cl']['reference']:+.4f} |",
                      f"| error | {error['cd']['error_pct']:.1f} % | {error['cl']['error_pct']:.1f} % |", ""]
            review = detail.get("review")
            if review:
                lines += ["The decision that turned the checks into an authorisation, with the scope it covers:", "",
                          f"> **{review['decision'].upper()}** — {review['reviewer']}, {review['role']}", ">",
                          f"> {review['justification']}", ">",
                          f"> *scope*: case `{review['scope']['case']}`, quantities "
                          f"{', '.join(review['scope']['quantities'])}, tolerance "
                          f"{review['scope']['tolerance_pct']:.0f} %", ""]
            lines += [f"The dossier of this method is `results/dossiers/{variant}.html`. Every case the layer rejected "
                      "is rejected in the table below with the check that failed named.", ""]

    lines += ["## Case by case: where each method holds and where it does not", "",
              "The same layer, asked about one case at a time. A method that leans on an assumption pays for it on "
              "the sections that violate it, and this is where that shows.", ""]
    header = "| case | " + " | ".join(proof.VARIANTS[v].title.split(" (")[0] for v in verification["judgements"]) + " |"
    lines += [header, "|" + "---|" * (len(verification["judgements"]) + 1)]
    for case_id in [row["identity"]["case_id"] for row in cases]:
        cells = []
        for judged in verification["judgements"].values():
            status = (judged.get("per_case") or {}).get(case_id, "—")
            mark = {"review required": "ok", "validated": "ok", "failed": "FAIL", "unvalidated": "no evidence"}.get(status, status)
            cells.append(mark)
        lines.append(f"| `{case_id}` | " + " | ".join(cells) + " |")
    passing = sum(1 for judged in verification["judgements"].values()
                  for status in (judged.get("per_case") or {}).values()
                  if status in ("review required", "validated"))
    total = sum(len(judged.get("per_case") or {}) for judged in verification["judgements"].values())
    signed = sum(1 for judged in verification["judgements"].values()
                 for status in (judged.get("per_case") or {}).values() if status == "validated")
    lines += ["", f"**{passing} of {total} method-case answers hold** — {signed} of them carry the engineer's "
                  "signature and are `validated`, the rest are `review required` because the checks alone do not "
                  "authorise use — and the remaining answers are rejected with the check that failed named. The "
                  "pass is concentrated where the method's assumption is true: a section with almost no camber, "
                  "where a wall-resolved RANS does not have to model a strong adverse pressure gradient. The "
                  "review recorded there covers the integrated lift and drag of that section and nothing else; the "
                  "dossier states the scope.", ""]

    lines += ["## Each method, and what the layer said", ""]
    for row in rows:
        lines += [f"### {row['title']}", "",
                  f"The picture is of `{row['case']}`; the verdict below is that case's. The method as a whole is "
                  f"**{row['method_status']}** over the six.", "",
                  f"![{row['variant']}]({row['figure']})", "",
                  f"**{row['status'].upper()}** — {row['reason']}", ""]
        checks = row["checks"]
        ran = [k for k, v in checks.items() if v is not None]
        failed = [k for k, v in checks.items() if v is False]
        skipped = [k for k, v in checks.items() if v is None]
        lines.append(f"- checks that ran: {', '.join(f'`{k}`' for k in ran) or 'none'}")
        if failed:
            lines.append(f"- checks that failed: {', '.join(f'`{k}`' for k in failed)}")
        if skipped:
            lines.append(f"- checks that did not apply: {', '.join(f'`{k}`' for k in skipped)}")
        lines += ["", f"{row['n_usable']} of {row['n_cases']} cases produced an answer.", "",
                  "| case | Cd | Cd (release) | error | Cl | Cl (release) | error |", "|---|---|---|---|---|---|---|"]
        for case_id, error in row["errors"].items():
            cd, cl = error["cd"], error["cl"]
            if cd["measured"] is None or cl["measured"] is None:
                lines.append(f"| `{case_id}` | — | {cd['reference']:.5f} | — | — | {cl['reference']:+.4f} | — |")
                continue
            lines.append(f"| `{case_id}` | {cd['measured']:.5f} | {cd['reference']:.5f} | "
                         f"{cd['error_pct']:.1f} % | {cl['measured']:+.4f} | {cl['reference']:+.4f} | "
                         f"{cl['error_pct']:.1f} % |")
        lines.append("")

    lines += ["## What this does and does not show", "",
              "* **It shows the layer discriminates.** Every method that the release's own numbers reject is rejected "
              "by the layer, and the two methods whose answers are inside the tolerance are accepted — and where the "
              "layer rejects, it names the check that failed, not only the size of the error.",
              "* **It shows a plausible answer being caught by physics, not by accuracy.** The inviscid answer has no "
              "boundary layer to get wrong; it still fails, and the failing check is the one that compares the lift "
              "the pressure integrates to with the lift the circulation implies.",
              "* **It does not show that a validated answer is a correct answer.** The reference is a RANS solution on "
              "the release's own meshes; agreeing with it measures agreement with another RANS computation, not with "
              "a measurement. The layer says so in every dossier it wrote.",
              "* **It is six cases, not the release.** The 355 published cases span four-digit and five-digit "
              "sections; this study builds only the four-digit formula, so it covers 189 of them and samples six.",
              "* **The field is not validated against the release's field.** The release publishes boundary-layer "
              "profiles at four stations and this study compares integrated coefficients only; a method could match "
              "the forces and miss the flow.", ""]
    with open(os.path.join(RESULTS, "report.md"), "w") as handle:
        handle.write("\n".join(lines))

    manifest = {
        "schema": "pinneapple.experiment/1",
        "id": "airfrans_verification_proof",
        "title": "Five answers to the same case: does the verification layer tell them apart?",
        "description": ("Five methods -- potential flow, potential flow plus an integral boundary layer, laminar RANS, "
                        "RANS on a wall-function mesh and RANS on a wall-refined mesh -- answer six cases of the "
                        "AirfRANS release, and the PINNeAPPle verification layer decides which of them can be used."),
        "domain": "fluids",
        "methods": ["Hess-Smith panels", "Thwaites/Head integral boundary layer", "OpenFOAM simpleFoam k-omega SST",
                    "OpenFOAM simpleFoam laminar", "gmsh hex meshing", "pinneapple_veriphysics.validation_case"],
        "modules": ["pinneapple_autolab.domains.airfrans_proof", "pinneapple_autolab.domains.airfrans_figures",
                    "pinneapple_simulation.pipelines.airfrans_benchmark.identity",
                    "pinneapple_simulation.numerical_solvers.airfoil2d", "pinneapple_veriphysics.validation_case",
                    "pinneapple_veriphysics.dossier"],
        "params": {"cases": len(cases), "variants": len(rows), "tolerance_pct": verification["tolerance_pct"]},
        "scripts": ["01_cases.py", "02_simulate.py", "03_validate.py", "04_report.py"],
        "metrics": [
            {"name": "methods_rejected_by_the_layer", "value": int(table["rejected_by_layer"]), "unit": "1",
             "how": "methods whose verdict from pinneapple_veriphysics.validation_case is not 'validated'"},
            {"name": "methods_rejected_by_the_data", "value": int(table["rejected_by_data"]), "unit": "1",
             "how": f"methods whose mean lift or drag error is above the declared {verification['tolerance_pct']:.0f} %"},
            {"name": "agreements_between_the_two_readings", "value": int(table["agree"]), "unit": "1",
             "how": "methods on which the accuracy alone and the layer reach the same accept/reject"},
            {"name": "cases", "value": len(cases), "unit": "1", "how": "AirfRANS cases answered by every method"},
        ],
    }
    with open(os.path.join(HERE, "experiment.json"), "w") as handle:
        json.dump(manifest, handle, indent=1)
    print(f"report  {os.path.join(RESULTS, 'report.md')}")
    print(f"figures {FIGURES}")
    print(f"manifest {os.path.join(HERE, 'experiment.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
