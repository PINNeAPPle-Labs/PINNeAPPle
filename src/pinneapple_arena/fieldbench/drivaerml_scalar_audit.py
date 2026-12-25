"""Civil road-car DrivAerML auxiliary scalar research, not FluidsBench field scoring.

Read only pinned original aggregate CSV and split metadata supplied locally.
No full-field CFD data, geometry assets, design optimization, external requests
or submission. The original CC BY-SA data and derived model must not be
embedded in the library source; preserve attribution in private experiment outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np

SOURCE_REPO = "https://huggingface.co/datasets/neashton/drivaerml"
SOURCE_REVISION = "5d448b209bf654503c64ce7261c34fa125f46392"
OFFICIAL_REPO = "https://github.com/FluidsBench/fluidsbench-submission"
OFFICIAL_REVISION = "052c2a959df093ada80a1a0deb46701ae1a43a4a"
SOURCE_PINS = {
    "geo_parameters_all.csv": "2d4e8b3f166d1facab2a38821af2c3cc1dbba47cfbb7bf0814e3e0bf1fe3e829",
    "force_mom_constref_all.csv": "4e9e003da38ccdcacad359451079888361eae221d3c8dad7fd5682250d257865",
    "splits/manifest.json": "032a2e9f88926d9218a1943b51e650135cc78683cad6b0a38f3cf4f9dfba647d",
    "LICENSE.txt": "28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5",
}
OFFICIAL_SPEC_PIN = "e078ebf3e1444c30390c374765098018151224c3617a101716f3c2f09a802008"
FEATURES = (
    "Vehicle_Length",
    "Vehicle_Width",
    "Vehicle_Height",
    "Front_Overhang",
    "Front_Planview",
    "Hood_Angle",
    "Approach_Angle",
    "Windscreen_Angle",
    "Greenhouse_Tapering",
    "Backlight_Angle",
    "Decklid_Height",
    "Rearend_tapering",
    "Rear_Overhang",
    "Rear_Diffusor_Angle",
    "Vehicle_Ride_Height",
    "Vehicle_Pitch",
)
TARGETS = ("cd", "cl")
SPLITS = (
    "full",
    "medium",
    "scarce",
    "super_scarce",
    "geometry",
    "high_drag",
    "low_drag",
    "rear_separation",
)
FULL_COUNTS = (400, 34, 50)
MAX_BYTES = 2 * 1024 * 1024
SEED = 9231
EPOCHS = 80
CITATION = (
    "Ashton, Mockett, Fuchs, Fliessbach, Hetmann, Knacke, Schonwald, Skaperdas, Fotiadis, "
    "Walle, Hupertz and Maddix, DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset "
    "for Road-Car External Aerodynamics, 2024, arXiv:2408.11969."
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(root, name, expected):
    root = Path(root).resolve()
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not name:
        raise ValueError("Unsafe metadata path")
    p = root.joinpath(*path.parts)
    if (
        not p.resolve().is_relative_to(root)
        or not p.is_file()
        or p.is_symlink()
        or any(q.is_symlink() for q in p.parents if q != root and q.is_relative_to(root))
    ):
        raise ValueError("Missing or unsafe source file")
    if p.stat().st_size > MAX_BYTES:
        raise ValueError("Compact source byte limit exceeded")
    b = p.read_bytes()
    if _sha(b) != expected:
        raise ValueError("Pinned source digest mismatch: " + name)
    return b


def _case(value):
    s = str(value).strip()
    if re.fullmatch(r"[1-9][0-9]*", s):
        s = "run_" + s
    if re.fullmatch(r"run_[1-9][0-9]*", s) is None:
        raise ValueError("Invalid source case identifier")
    return s


def read_table(data, id_name, columns):
    import io

    r = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    header = [x.strip() for x in next(r)]
    if len(header) != len(set(header)) or {id_name, *columns} - set(header):
        raise ValueError("Missing or duplicate CSV columns")
    out = {}
    for row in r:
        if len(row) != len(header):
            raise ValueError("Ragged source CSV")
        record = dict(zip(header, row, strict=True))
        case = _case(record[id_name])
        if case in out:
            raise ValueError("Duplicate source case")
        value = np.array([float(record[k]) for k in columns], dtype=np.float64)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite source scalar")
        out[case] = value
    return out


def _case_set(ids):
    if not isinstance(ids, list) or not ids:
        raise ValueError("Missing source split membership")
    result = [_case(x) for x in ids]
    if len(result) != len(set(result)):
        raise ValueError("Duplicate split case")
    return result


def audit_splits(manifest, spec, official_root, public_cases):
    if spec.get("dataset_id") != "drivaerml":
        raise ValueError("Not the declared civil road-car benchmark")
    entries = {item["id"]: item for item in spec["splits"]}
    if set(entries) != set(SPLITS) or len(entries) != len(spec["splits"]):
        raise ValueError("Unexpected official split contract")
    counts = {}
    indexes = {}
    partition = {}
    for split in SPLITS:
        train, val, test = (_case_set(manifest[f"{split}_{k}"]) for k in ("train", "val", "test"))
        if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
            raise ValueError("Source split leakage")
        if not set(train + val + test) <= public_cases:
            raise ValueError("Split references nonreleased or missing target cases")
        item = entries[split]
        b = _read(official_root, item["index_file"], item["sha256"])
        official = json.loads(b)
        case_ids = _case_set(official["case_ids"])
        if (
            len(case_ids) != item["case_count"]
            or set(case_ids) != set(test)
            or item.get("case_id_status") != "official"
        ):
            raise ValueError("Official evaluation case list differs from source test partition")
        # Modern contract includes explicit training/validation metadata as well;
        # source author remains the actual split authority.
        partition[split] = (train, val, test)
        counts[split] = {
            "train": len(train),
            "validation": len(val),
            "locked": len(test),
            "evaluation_set_matches": True,
            "evaluation_index_sha256": item["sha256"],
        }
        indexes[split] = case_ids
    full = partition["full"]
    if (
        tuple(map(len, full)) != FULL_COUNTS
        or {case for part in full for case in part} != public_cases
    ):
        raise ValueError("Full source partition must cover exactly released cases")
    for split in ("medium", "scarce", "super_scarce"):
        train, val, test = partition[split]
        if not set(train) <= set(full[0]) or set(val) != set(full[1]) or set(test) != set(full[2]):
            raise ValueError("Nested data-efficiency split drift")
    return partition, counts


def load_pinned(source_root, official_root):
    source_data = {name: _read(source_root, name, sha) for name, sha in SOURCE_PINS.items()}
    g = read_table(source_data["geo_parameters_all.csv"], "Run", FEATURES)
    f = read_table(source_data["force_mom_constref_all.csv"], "run", TARGETS)
    if len(g) != 500 or len(f) != 484 or not set(f) <= set(g):
        raise ValueError("Expected 500 geometry rows and exactly 484 released target rows")
    manifest = json.loads(source_data["splits/manifest.json"])
    raw = _read(official_root, "submission-spec.json", OFFICIAL_SPEC_PIN)
    spec = json.loads(raw)
    partition, counts = audit_splits(manifest, spec, official_root, set(f))
    # Never retain the 16 geometry-only unpublished rows in derived arrays.
    ids = sorted(f, key=lambda s: int(s[4:]))
    x = np.stack([g[k] for k in ids])
    y = np.stack([f[k] for k in ids])
    lookup = {k: i for i, k in enumerate(ids)}
    idx = {
        name: np.array([lookup[k] for k in part], dtype=np.int64)
        for name, part in zip(("train", "validation", "locked"), partition["full"], strict=True)
    }
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Duplicate exact geometry vectors require grouped leakage review")
    meta = {
        "source_revision": SOURCE_REVISION,
        "official_revision": OFFICIAL_REVISION,
        "source_pins": SOURCE_PINS,
        "official_spec_sha256": OFFICIAL_SPEC_PIN,
        "split_checks": counts,
        "official_dataset_version": spec.get("dataset_version"),
        "official_evaluation_reference_version": spec.get("evaluation_reference_version"),
        "official_field_support_loaded": False,
        "source_geometry_rows": len(g),
        "released_cases": len(f),
        "geometry_only_rows_excluded": len(g) - len(f),
        "unique_geometry_vectors": len(np.unique(x, axis=0)),
    }
    return x, y, ids, idx, meta


def normalize_train(x, y, train):
    xm = x[train].mean(0)
    xs = x[train].std(0)
    ym = y[train].mean(0)
    ys = y[train].std(0)
    xs = np.where(xs > 1e-12, xs, 1.0)
    if (ys <= 1e-12).any():
        raise ValueError("Constant training target")
    return xm, xs, ym, ys


def scalar_metrics(pred, target):
    err = pred - target
    return {
        name: {
            "rmse": float(np.sqrt(np.mean(err[:, j] ** 2))),
            "mae": float(np.mean(abs(err[:, j]))),
            "relative_l2": float(np.linalg.norm(err[:, j]) / np.linalg.norm(target[:, j])),
            "r2": float(
                1 - np.sum(err[:, j] ** 2) / np.sum((target[:, j] - target[:, j].mean()) ** 2)
            ),
        }
        for j, name in enumerate(TARGETS)
    }


def build_model():
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(len(FEATURES), 64),
        torch.nn.GELU(),
        torch.nn.Linear(64, 64),
        torch.nn.GELU(),
        torch.nn.Linear(64, len(TARGETS)),
    )


def run_auxiliary(source_root, official_root, out):
    """Fixed 80 epochs on source full train only; dev logged, locked scored once.
    Auxiliary scalar experiment; no aerodynamic field/force integration score.
    """
    import torch

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    x, y, ids, idx, meta = load_pinned(source_root, official_root)
    train, dev, locked = idx["train"], idx["validation"], idx["locked"]
    xm, xs, ym, ys = normalize_train(x, y, train)
    a = ((x - xm) / xs).astype(np.float32)
    b = ((y - ym) / ys).astype(np.float32)
    # Baselines fixed in advance, train-only.
    constant = np.broadcast_to(ym, y.shape)
    ridge = np.linalg.solve(
        a[train].astype(float).T @ a[train] + np.eye(len(FEATURES)),
        a[train].astype(float).T @ b[train],
    )
    ridge_pred = (a @ ridge) * ys + ym
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    aa = torch.tensor(a)
    bb = torch.tensor(b)
    gen = torch.Generator().manual_seed(SEED)
    history = []
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.tensor(train)[torch.randperm(len(train), generator=gen)]
        losses = []
        for batch in perm.split(32):
            opt.zero_grad()
            loss = torch.mean((model(aa[batch]) - bb[batch]) ** 2)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            dev_loss = float(torch.mean((model(aa[dev]) - bb[dev]) ** 2))
        history.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "dev_loss": dev_loss}
        )
    # Fixed final checkpoint, no selection by locked or validation outcomes.
    model.eval()
    with torch.no_grad():
        pred = model(aa[locked]).numpy() * ys + ym
    target = y[locked]
    measures = {
        "model": scalar_metrics(pred, target),
        "train_mean": scalar_metrics(constant[locked], target),
        "train_ridge_lambda1": scalar_metrics(ridge_pred[locked], target),
    }
    # Research criteria predeclared; not official or safety/physical qualification.
    gates = []
    for name in TARGETS:
        val = measures["model"][name]["relative_l2"]
        gates.append(
            SurrogateGateResult(
                name + ".auxiliary_accuracy",
                val <= 0.10,
                val,
                0.10,
                "Auxiliary dimensionless constant-reference integrated coefficient; fixed illustrative scalar relative-L2 target",
            ).to_dict()
        )
        rmse = measures["model"][name]["rmse"]
        base = measures["train_mean"][name]["rmse"]
        gates.append(
            SurrogateGateResult(
                name + ".train_mean_baseline",
                rmse <= base,
                rmse,
                base,
                "Locked scalar RMSE versus predeclared train-only mean",
            ).to_dict()
        )
    for name in (
        "field_conservation",
        "boundary_conditions",
        "pde_residual",
        "force_integration",
        "official_support_coverage",
    ):
        gates.append(
            SurrogateGateResult(
                name,
                None,
                detail="Integrated scalar CSV labels only; native fields and predictions unavailable; not run.",
            ).to_dict()
        )
    # No physics acceptance possible for scalar-only evidence.
    verdict = "REJECT" if any(g["status"] == "failed" for g in gates) else "REVIEW"
    state = model.state_dict()
    torch.save(
        {
            "state_dict": state,
            "x_mean": xm.tolist(),
            "x_std": xs.tolist(),
            "y_mean": ym.tolist(),
            "y_std": ys.tolist(),
            "features": FEATURES,
            "targets": TARGETS,
            "source_revision": SOURCE_REVISION,
            "epoch": EPOCHS,
        },
        out / "scalar_model.pt",
    )
    np.savez_compressed(
        out / "released_scalar_data.npz", geometry=x, target=y, case_ids=np.array(ids), **idx
    )
    np.savez_compressed(
        out / "locked_predictions.npz",
        case_ids=np.array(ids)[locked],
        prediction=pred,
        target=target,
        train_mean=constant[locked],
        ridge=ridge_pred[locked],
    )

    def sha(p):
        return _sha(p.read_bytes())

    result = dict(
        meta,
        case="external_benchmark:drivaerml",
        scope="Civil passenger road-car auxiliary scalar only, not official field score",
        licence="CC BY-SA 4.0 source data; preserve attribution/share-alike for derivative data and model",
        citation=CITATION,
        architecture="16-64-64-2 GELU MLP",
        model_parameters=sum(v.numel() for v in state.values()),
        seed=SEED,
        epochs=EPOCHS,
        feature_names=FEATURES,
        target_names=TARGETS,
        target_units=["1", "1"],
        split_counts={k: len(v) for k, v in idx.items()},
        locked_used_for_selection=False,
        loss_history=history,
        locked_scalar_metrics=measures,
        veriphysics={
            "verdict": verdict,
            "gates": gates,
            "physical_validation_completed": False,
            "production_approved": False,
        },
        official_score=None,
        native_simulations_executed=0,
        sha256={
            p.name: sha(p)
            for p in (
                out / "scalar_model.pt",
                out / "released_scalar_data.npz",
                out / "locked_predictions.npz",
            )
        },
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out / "ATTRIBUTION.txt").write_text(
        CITATION
        + "\n"
        + SOURCE_REPO
        + "@"
        + SOURCE_REVISION
        + "\nCC BY-SA 4.0; derivative experiment, no official field score.\n"
    )
    return result
