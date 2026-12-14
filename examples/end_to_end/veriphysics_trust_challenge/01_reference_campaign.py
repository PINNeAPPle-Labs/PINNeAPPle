"""Stage 1 of the VeriPhysics trust challenge: the reference campaign, run here, with the volume kept.

    python examples/end_to_end/veriphysics_trust_challenge/01_reference_campaign.py [--workers 2] [--only doe]
    python examples/end_to_end/veriphysics_trust_challenge/01_reference_campaign.py --list

Runs the shared Ahmed-body simulator (``pinneapple_autolab.domains.ahmed.AhmedAero``) on the designs this example
declares -- a maximin subset of the committed study's plan, the six measured slant angles and the baseline -- keeps the
OpenFOAM case long enough to sample the volume on the lattice, writes one record and one field file per design, then
deletes the case. Resumable: a design with a record on disk is skipped.

Everything goes to ``_runs/`` (not committed). The records follow the same ``RunRecord`` format as the study, so
``examples/end_to_end/ahmed_body``'s own analysis can read them.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))      # the checkout that holds pinneapple/
sys.path[:0] = [HERE, ROOT]

from vp_trust import campaign, config  # noqa: E402


def main() -> int:
    args = sys.argv[1:]
    if "--list" in args:
        for c in campaign.designs():
            print(c)
        return 0
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else None
    only = args[args.index("--only") + 1] if "--only" in args else None
    recs = campaign.run_campaign(workers=workers, only=only)
    ok = [r for r in recs if r.ok]
    print(f"\n{len(ok)} of {len(recs)} designs ok")
    if ok:
        cd = {r.id: r.outputs["CD"] for r in ok}
        print("CD range", round(min(cd.values()), 4), "-", round(max(cd.values()), 4))
    out = {"records": len(recs), "ok": len(ok),
           "designs": [{"id": r.id, "purpose": r.purpose, "params": r.params, "ok": r.ok,
                        "CD": r.outputs.get("CD"), "CL": r.outputs.get("CL"), "cost_s": r.cost_s} for r in recs]}
    os.makedirs(config.RESULTS, exist_ok=True)
    with open(os.path.join(config.RESULTS, "campaign.json"), "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
