"""AhmedML immutable official-support preflight, not a leaderboard scorer.

Reads locally obtained public FluidsBench metadata at the exact audited
revision. Verifies Git blob identities (not just filenames) and calculates
complete pinned native input size and entity counts. No data is fetched
automatically; no partial case or aggregate-force model can be called an
official scoring result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SOURCE_REPOSITORY = "neashton/ahmedml"
SOURCE_REVISION = "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15"
CONTRACT_REVISION = "f82962a3f9c8bd6c48256c23442dbcd1bfc864dc"
CONTRACT_REPOSITORY = "https://github.com/FluidsBench/fluidsbench-submission"
SOURCE_LICENSE = "CC-BY-SA-4.0"
METADATA_BLOBS = {
    "submission-spec.json": "93816a6aa6054a3975fc34fc3f34ba06cf01bf81",
    "public-source-identity/ahmedml-public-source-identity-v1.json": "1244f942b31834370b8456775d0b137277cc2114",
    "support-distribution-v1.json": "ac9b51d1b7cb0ce6a327a4ffe25897b540f751f3",
    "derived-cache-contract-v1.json": "57d43c4dfe590a1808b9bb5ead24c04ee0614393",
}
SPLIT_BLOBS = {
    "full": "3d58dd9c126d33bc1561e640af1dbef9e0dee401",
    "medium": "b2da77740c3875925a495d2899d37002aaf8c509",
    "scarce": "bdc2d69f6f8155e59091a577de6bceaff3094e8c",
    "super_scarce": "2f545d5592be5ce3d6ebb22f870d53da43c850e5",
    "geometry": "a0e54ad29caaea972df50d2b8fd0eb9511fa2326",
    "high_drag": "834153d880989408b89c6a9fab9e8aecdda02bee",
    "low_drag": "a8e4d22bb09cb2dd005e39baba3b204e7c3a054f",
    "image_wake": "9b481060507ca83d13cb03042513049750c0cfd0",
}
PUBLIC_ROLES = (
    "boundary",
    "surface_cell_area",
    "volume",
    "geometry_parameters",
    "force_coefficients",
)


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_bound_json(root: Path, rel: str, expected_blob: str):
    root = root.resolve()
    path = root / rel
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("unsafe metadata path")
    data = path.read_bytes()
    if git_blob_sha(data) != expected_blob:
        raise ValueError(f"pinned FluidsBench metadata digest mismatch: {rel}")
    return json.loads(data)


def normalize_case_id(value) -> str:
    if type(value) is int and 1 <= value <= 500:
        return f"run_{value}"
    if (
        isinstance(value, str)
        and re.fullmatch(r"run_([1-9]\d{0,2})", value)
        and int(value[4:]) <= 500
    ):
        return value
    raise ValueError(f"invalid AhmedML case identity: {value!r}")


def validate_source_split(manifest: dict, contract_split: dict) -> dict:
    """Validate published train/dev/test assignments without generating a split."""
    split_id = contract_split["split_id"]
    expected_counts = (
        contract_split["train_count"],
        contract_split["validation_count"],
        contract_split["case_count"],
    )
    groups = {}
    for label, size in zip(("train", "val", "test"), expected_counts, strict=True):
        key = f"{split_id}_{label}"
        # The published manifest has flat *_train, *_val or *_validation,
        # *_test arrays. Accept the documented validation spelling only.
        if label == "val" and key not in manifest:
            key = f"{split_id}_validation"
        raw = manifest[key]
        if not isinstance(raw, list):
            raise ValueError(f"invalid partition {key}")
        ids = [normalize_case_id(x) for x in raw]
        if len(ids) != size or len(set(ids)) != size:
            raise ValueError(f"wrong case count or duplicate in {key}")
        groups[label] = ids
    if any(
        set(groups[a]) & set(groups[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("partition overlap")
    if groups["test"] != contract_split["case_ids"]:
        # Source split lists can be numerically sorted; require official
        # ordered IDs exactly, not just cardinality/set equality.
        raise ValueError("test ordering/identity differs from official contract")
    return groups


def _file_status(root: Path, item: dict, deep: bool) -> str:
    path = root / item["path"]
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe source path")
    if not path.is_file():
        return "missing"
    if path.stat().st_size != item["size_bytes"]:
        return "size_mismatch"
    if not deep:
        return "present_unverified"
    return "verified" if sha256_file(path) == item["sha256"] else "hash_mismatch"


def preflight(contract_root, data_root, split_id="full", *, deep=False):
    """Exact pinned full-case preflight; never returns a benchmark verdict."""
    if split_id not in SPLIT_BLOBS:
        raise ValueError("choose one published AhmedML split")
    root = Path(contract_root)
    data = Path(data_root)
    meta = {k: read_bound_json(root, k, v) for k, v in METADATA_BLOBS.items()}
    split = read_bound_json(root, f"splits/{split_id}.json", SPLIT_BLOBS[split_id])
    identity = meta["public-source-identity/ahmedml-public-source-identity-v1.json"]
    dist = meta["support-distribution-v1.json"]
    spec = meta["submission-spec.json"]
    if identity["repository"] != {
        "id": SOURCE_REPOSITORY,
        "revision": SOURCE_REVISION,
        "revision_kind": "git_commit",
        "license_spdx": SOURCE_LICENSE,
    }:
        raise ValueError("source repository/revision/license mismatch")
    if (
        split["source"]["revision"] != SOURCE_REVISION
        or split["split_id"] != split_id
        or split["case_id_status"] != "official"
    ):
        raise ValueError("official split/source binding mismatch")
    if (
        spec["scoring_support"]["status"] != "official"
        or not spec["scoring_support"]["coverage_contract"][
            "complete_case_and_entity_coverage_required"
        ]
    ):
        raise ValueError("official complete support contract mismatch")
    if dist["dataset_revision"] != SOURCE_REVISION:
        raise ValueError("support distribution pin mismatch")
    by_id = {x["case_id"]: x for x in identity["cases"]}
    if len(by_id) != 500 or set(by_id) != {f"run_{n}" for n in range(1, 501)}:
        raise ValueError("source case identity mismatch")
    ids = split["case_ids"]
    if (
        len(ids) != split["case_count"]
        or len(set(ids)) != len(ids)
        or any(normalize_case_id(x) != x for x in ids)
    ):
        raise ValueError("invalid official evaluation case IDs")
    records = []
    totals = dict(
        surface_entities=0,
        volume_entities=0,
        public_bytes=0,
        support_zip_bytes=0,
        support_expanded_bytes=0,
    )
    status_counts = {}
    for case_id in ids:
        case = by_id[case_id]
        if case["run_id"] != int(case_id[4:]):
            raise ValueError("source run ID mismatch")
        files = {}
        for role in PUBLIC_ROLES:
            item = case[role]
            if (
                item["size_bytes"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                or not item["path"].startswith(case_id + "/")
            ):
                raise ValueError("invalid pinned file identity")
            status = _file_status(data, item, deep)
            status_counts[status] = status_counts.get(status, 0) + 1
            totals["public_bytes"] += item["size_bytes"]
            files[role] = {**item, "status": status}
        support = dist["cases"][case_id]
        totals["support_zip_bytes"] += support["size_bytes"]
        totals["support_expanded_bytes"] += support["expanded_bytes"]
        totals["surface_entities"] += case["surface_entity_count"]
        totals["volume_entities"] += case["volume_entity_count"]
        records.append(
            {
                "case_id": case_id,
                "surface_entities": case["surface_entity_count"],
                "volume_entities": case["volume_entity_count"],
                "files": files,
                "support_archive": {
                    "size_bytes": support["size_bytes"],
                    "expanded_bytes": support["expanded_bytes"],
                    "sha256": support["sha256"],
                    "status": "not_verified_by_this_tool",
                },
            }
        )
    split_manifest = data / "splits" / "manifest.json"
    split_validation = None
    if split_manifest.is_file():
        split_validation = validate_source_split(json.loads(split_manifest.read_text()), split)
    full_native_files_verified = status_counts.get("verified", 0) == len(ids) * len(PUBLIC_ROLES)
    return {
        "dataset": "ahmedml",
        "source_revision": SOURCE_REVISION,
        "contract_revision": CONTRACT_REVISION,
        "source_license": SOURCE_LICENSE,
        "split": split_id,
        "train_count": split["train_count"],
        "validation_count": split["validation_count"],
        "evaluation_count": len(ids),
        "totals": totals,
        "status_counts": status_counts,
        "deep_hash_check": deep,
        "native_public_inputs_verified": full_native_files_verified,
        "status": "native_inputs_verified_official_support_and_predictions_still_required"
        if full_native_files_verified
        else "external_native_data_required_or_unverified",
        "source_split_ids": split_validation,
        "cases": records,
        "official_score": None,
        "production_approved": False,
        "note": "Preflight is not scoring. Use the exact FluidsBench participant workflow; all native surface pMean/wallShearStressMean and volume pMean/UMean entities, reconstruction of forces and seven evaluator-owned profiles are mandatory. Run_492 published force CSV differs slightly from integrated field truth; never substitute aggregates.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract-root",
        required=True,
        help="Local benchmark-specs/ahmedml from exact audited FluidsBench revision",
    )
    parser.add_argument("--data-root", required=True, help="Local pinned public AhmedML source")
    parser.add_argument("--split", choices=sorted(SPLIT_BLOBS), default="full")
    parser.add_argument(
        "--deep", action="store_true", help="Hash every present pinned source file (large)"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = preflight(args.contract_root, args.data_root, args.split, deep=args.deep)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")
    return result


if __name__ == "__main__":
    main()
