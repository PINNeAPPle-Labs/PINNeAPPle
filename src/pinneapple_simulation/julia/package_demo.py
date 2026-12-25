"""Run actual native Julia examples and export measured/ref physics artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .packages import PackageRuntime, passive_thermal_network, periodic_shear_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", default=900., type=float)
    parser.add_argument("--case", choices=("all","flow","thermal"), default="all")
    args = parser.parse_args()
    runtime = PackageRuntime(args.project,args.julia,args.timeout)
    args.out.mkdir(parents=True,exist_ok=True)
    results = {}
    if args.case in ("all","flow"):
        for n in (16,32,64):
            results[f"flow_{n}"] = periodic_shear_flow(runtime,n=n)
    if args.case in ("all","thermal"):
        results["thermal"] = passive_thermal_network(runtime,capacity=[100,150,90],
            temperature=[350,300,280],edges=[[0,1],[1,2]],conductance=[9,5],
            end_time=20,n_points=101)
    metrics = {}
    for name, run in results.items():
        arrays = {key:val for key,val in run.items() if isinstance(val,np.ndarray)}
        np.savez_compressed(args.out / f"{name}.npz",**arrays)
        metrics[name]={key:val for key,val in run.items() if not isinstance(val,np.ndarray)}
    (args.out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))


if __name__ == "__main__":
    main()
