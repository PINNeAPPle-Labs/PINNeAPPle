"""Stage 6: the dashboard, built from the results of stages 2-4 and served locally.

    python examples/end_to_end/veriphysics_trust_challenge/06_dashboard.py            # build only
    python examples/end_to_end/veriphysics_trust_challenge/06_dashboard.py --serve    # build and serve

The page is written to ``results/dashboard`` and is a single self-contained file plus the scenes it shows. It needs
``results/scenarios.json`` and ``results/models.json``: it does not compute anything new at build time, it renders the
decisions the pipeline made and then lets the reader re-run the inference and the checks from the query box, which is
the part that has to be live.

``--serve`` keeps the process in the foreground on port 8130 (``--port`` to change it); the page is then the same file
with the query box wired to ``/api/query``.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

from vp_trust import config, dashboard  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serve", action="store_true", help="serve the page after building it")
    ap.add_argument("--port", type=int, default=8130)
    args = ap.parse_args()
    missing = [f for f in ("scenarios.json", "models.json") if not os.path.exists(os.path.join(config.RESULTS, f))]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)} in {config.RESULTS}: run stages 2 and 4 first")
    page = dashboard.build()
    print(f"dashboard written to {page}")
    if not args.serve:
        print("open it with:  python 06_dashboard.py --serve")
        return 0
    print(f"serving on http://127.0.0.1:{args.port}/  (ctrl-c to stop)")
    dashboard.serve(port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
