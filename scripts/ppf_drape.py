"""Run a PPF sheet over a fixed sphere and export PINNeAPPle snapshots."""

import argparse
from pathlib import Path
from uuid import uuid4

import numpy as np

from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.schema.ppf_run import run_ppf_series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, default=32, choices=(16, 32, 64, 128))
    parser.add_argument("--license", required=True, help="Licence for generated data")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")

    from frontend import App

    app = App.create(f"pinneapple_drape_{uuid4().hex[:10]}")
    v, f = app.mesh.square(res=args.resolution, ex=[1, 0, 0], ey=[0, 0, 1])
    reference = Mesh(points=np.array(v), blocks=[CellBlock("triangle", np.array(f))])
    app.asset.add.tri("sheet", v, f)
    x, faces = app.mesh.icosphere(r=0.5, subdiv_count=3)
    app.asset.add.tri("ball", x, faces)
    scene = app.scene.create()
    sheet = scene.add("sheet")
    pins = sheet.grab([1, 0, -1]) + sheet.grab([-1, 0, -1])
    sheet.pin(pins)
    scene.add("ball").at(0, -0.55, 0).pin()
    session = app.session.create(scene.build())
    session.param.set("frames", 50).set("dt", 0.01)
    index = run_ppf_series(
        session.build(), reference, list(range(1, 50, 4)), args.output,
        object_name="sheet", length_unit="m", license=args.license,
        inputs=[str(Path(__file__).resolve())], pinned_nodes=pins,
        sphere=(0, -0.55, 0, 0.5),
    )
    print(index.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
