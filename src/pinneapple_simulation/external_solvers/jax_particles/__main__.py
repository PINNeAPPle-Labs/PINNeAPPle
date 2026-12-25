"""Run a bounded JAX particle reference through the public bridge."""

import argparse
import json

from . import run_jax_md_reference, run_jax_sph_reference

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("backend", choices=("md", "sph"))
p.add_argument("--out", required=True)
p.add_argument("--python", required=True)
p.add_argument("--checkout")
args = p.parse_args()
if args.backend == "md":
    result = run_jax_md_reference(args.out, python=args.python)
else:
    if not args.checkout:
        p.error("--checkout is required for sph")
    result = run_jax_sph_reference(args.out, python=args.python, checkout=args.checkout)
print(json.dumps(result["verification"], indent=2))
