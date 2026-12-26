"""Run the external JAX-DIPS mathematical interface reference."""

import argparse
import json

from . import run_jax_dips_reference

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", required=True)
p.add_argument("--python", required=True)
p.add_argument("--checkout", required=True)
args = p.parse_args()
r = run_jax_dips_reference(args.out, python=args.python, checkout=args.checkout)
print(json.dumps(r["verification"], indent=2))
