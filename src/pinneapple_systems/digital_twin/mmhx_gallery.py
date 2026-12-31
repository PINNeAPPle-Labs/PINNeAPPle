"""Run python -m pinneapple_systems.digital_twin.mmhx_gallery RESULTS after training."""
import json
from pathlib import Path
import numpy as np


def attach(folder):
    path = Path(folder)/"benchmark.json"
    report = json.loads(path.read_text())
    gallery = []
    with np.load(path.with_name("predictions.npz")) as a:
        fields = {key:a[key] for key in ("reference","FNO","DeepONet")}
        for split in ("blind","original"):
            ids = np.flatnonzero(a["part"] == split)
            if a["cases"][ids].tolist() != report[split]["cases"]:
                raise ValueError("Mismatched benchmark")
            for j,i in enumerate(ids):
                row = dict(case=a["cases"][i].tolist(),split=split)
                ref = fields["reference"][i]
                for key,values in fields.items():
                    v = values[i]
                    if v.shape != (6,12,24) or not np.isfinite(v).all():
                        raise ValueError("Invalid field")
                    if key != "reference":
                        err = np.linalg.norm(v-ref)/np.linalg.norm(ref)
                        if not np.isclose(err,report[split]["scores"][key]["by_case"][j]):
                            raise ValueError("Inconsistent error")
                    row[key] = v.flatten().tolist()
                gallery.append(row)
    report["gallery"] = gallery
    path.write_text(json.dumps(report,allow_nan=False))


if __name__ == "__main__":
    import sys
    attach(sys.argv[1])
