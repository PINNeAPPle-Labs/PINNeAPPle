"""Inspect data one case at a time without retaining the dataset in memory."""

import hashlib

from .simulation_fields import read_case


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(dataset, *, hashes=False):
    rows = []
    for case in dataset.cases:
        row = {
            "case_id": case.case_id,
            "geometry_id": case.geometry_id,
            "geometry": str(case.geometry),
            "simulation": str(case.simulation),
        }
        try:
            arrays = read_case(case, fields=dataset.fields)["fields"]
            row["fields"] = {
                k: {"shape": list(v.shape), "dtype": str(v.dtype), "bytes": v.nbytes}
                for k, v in arrays.items()
            }
            if hashes:
                row["geometry_sha256"] = sha256(case.geometry)
                row["simulation_sha256"] = sha256(case.simulation)
            row["status"] = "PASS"
        except Exception as exc:
            row.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
    return {"cases": rows, "ok": bool(rows) and all(r["status"] == "PASS" for r in rows)}
