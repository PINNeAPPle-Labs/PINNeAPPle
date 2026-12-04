"""Stage 1: choose the cases, and read what the release measured for each of them.

    python examples/end_to_end/airfrans_verification/01_cases.py --support ~/fluidsbench/support/airfrans

The reference is the AirfRANS release: a public dataset of steady RANS solutions over a family of NACA sections. Its
case name decodes to the section, the incidence and the freestream (see
:mod:`pinneapple_simulation.pipelines.airfrans_benchmark.identity`), and the scoring support published for it carries
the force coefficients each simulation produced. Nothing here is fitted or invented: the study picks cases from that
split and writes down what it read, with the digest of every table it opened.

Six cases are chosen deterministically -- the extremes and two interior quantiles of incidence and thickness among the
four-digit sections -- so that the study covers attached and separated flow instead of six copies of one answer.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from pinneapple_simulation.pipelines.airfrans_benchmark.identity import (  # noqa: E402
    CaseIdentity,
    truth_forces,
)

CASES = 6


def tables(support_root: str) -> list[str]:
    base = support_root if os.path.basename(support_root) == "installed" else os.path.join(support_root, "installed")
    found = sorted(glob.glob(os.path.join(base, "native", "tables", "*-forces.json")))
    return [os.path.basename(path)[: -len("-forces.json")] for path in found]


def choose(case_ids: list[str], count: int = CASES) -> list[str]:
    """Six cases spread over incidence and thickness, four-digit sections only (the formula this study builds)."""
    four = [c for c in case_ids if len(c.split("_")) == 7]
    identities = [CaseIdentity.from_name(c) for c in four]
    identities.sort(key=lambda i: (i.aoa_deg, i.thickness))
    if len(identities) <= count:
        return [i.case_id for i in identities]
    index = [0, len(identities) - 1]
    index += [int(round((len(identities) - 1) * f)) for f in (0.2, 0.4, 0.6, 0.8)]
    chosen = []
    for i in sorted(set(index)):
        candidate = identities[i]
        # one section per thickness class, so the six do not collapse onto two nearly identical geometries
        if any(abs(candidate.thickness - c.thickness) < 0.02 for c in chosen):
            continue
        chosen.append(candidate)
    if len(chosen) < count:
        for candidate in identities:
            if len(chosen) >= count:
                break
            if all(abs(candidate.aoa_deg - c.aoa_deg) > 1.0 for c in chosen):
                chosen.append(candidate)
    return [c.case_id for c in chosen[:count]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--support", default=os.environ.get("AIRFRANS_SUPPORT", "~/fluidsbench/support/airfrans"))
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    support = os.path.abspath(os.path.expanduser(args.support))

    available = tables(support)
    chosen = choose(available)
    out = []
    for case_id in chosen:
        identity = CaseIdentity.from_name(case_id)
        truth = truth_forces(support, case_id)
        path = os.path.join(support, "installed", "native", "tables", f"{case_id}-forces.json")
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        out.append({"identity": identity.to_dict(), "truth": truth, "truth_sha256": digest,
                    "truth_source": "AirfRANS release, FluidsBench scoring support airfrans-native-support-v1"})
    os.makedirs(args.out, exist_ok=True)
    payload = {"support_root": support, "available_cases": len(available), "cases": out}
    with open(os.path.join(args.out, "cases.json"), "w") as handle:
        json.dump(payload, handle, indent=1)
    for row in out:
        identity = row["identity"]
        print(f"{identity['case_id']:52s} aoa {identity['aoa_deg']:7.3f}  t {identity['thickness']:.4f}  "
              f"Re {identity['reynolds']:.2e}  Cl {row['truth']['cl']:+.3f}  Cd {row['truth']['cd']:.5f}")
    print(f"\n{len(out)} cases of {len(available)} published, written to {os.path.join(args.out, 'cases.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
