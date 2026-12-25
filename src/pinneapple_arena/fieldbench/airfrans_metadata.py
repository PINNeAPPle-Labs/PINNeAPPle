"""Read-only metadata provenance checks for external AirfRANS records.

No field data, downloads, aerodynamic simulation, fit, score or submission.
The original dataset, FluidsBench scoring contract and AI Physics packs are
separate namespaces. Missing or conflicting evidence is never an approval.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

SCHEMA = "pinneapple.external.airfrans_metadata/1"
MAX_METADATA_BYTES = 8 * 1024 * 1024
SOURCE_MANIFEST_SHA256 = (
    "3d1320005bcf3d94df80df2bf8338dd6ce6d394c6beafa14849b4ce1de7def13"
)
SOURCE_DOC = "https://airfrans.readthedocs.io/en/latest/notes/dataset.html"
SOURCE_LICENSE_DOC = "https://airfrans.readthedocs.io/en/latest/notes/introduction.html"
FLUIDSBENCH_REPO = "https://github.com/FluidsBench/fluidsbench-submission"
OBSERVED_REVISION = "052c2a959df093ada80a1a0deb46701ae1a43a4a"
AI_PHYSICS_IDS = ("airfrans-scarce", "airfrans-aoa", "airfrans-reynolds")


class MetadataError(ValueError):
    """Invalid, incomplete or altered metadata; not an external score."""


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise MetadataError("Duplicate JSON key in metadata")
        out[key] = value
    return out


def _json(data):
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_METADATA_BYTES:
        raise MetadataError("Bounded nonempty metadata bytes required")
    try:
        result = json.loads(data, object_pairs_hook=_pairs)
    except (ValueError, UnicodeError) as exc:
        raise MetadataError("Malformed JSON metadata") from exc
    if not isinstance(result, dict):
        raise MetadataError("Metadata object required")
    return result


def _pin(data, expected):
    if not isinstance(expected, str) or re.fullmatch(r"[a-f0-9]{64}", expected) is None:
        raise MetadataError("A SHA-256 pin is required")
    actual = _digest(data)
    if actual != expected:
        raise MetadataError("Metadata digest mismatch")
    return actual


def _safe_relative(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise MetadataError("Invalid metadata path")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.suffix != ".json"
        or len(path.parts) > 12
    ):
        raise MetadataError("Only contained relative JSON metadata paths are permitted")
    return path


def _identifiers(value):
    if (
        not isinstance(value, list)
        or not value
        or any(
            not isinstance(x, str) or not x or len(x) > 256 or x.strip() != x
            for x in value
        )
    ):
        raise MetadataError("Nonempty list of opaque case identifiers required")
    if len(set(value)) != len(value):
        raise MetadataError("Duplicate case identifier")
    return set(value)


def _read(root, relative):
    path = root.joinpath(*_safe_relative(relative).parts)
    if not path.resolve().is_relative_to(root.resolve()) or any(
        p.is_symlink()
        for p in [path, *path.parents]
        if p != root and p.is_relative_to(root)
    ):
        raise MetadataError("Metadata symlinks or external paths are refused")
    if not path.is_file():
        raise MetadataError("Referenced metadata file missing")
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise MetadataError("Metadata exceeds bounded size")
    return path.read_bytes()


def inspect_original_manifest(data, *, expected_sha256=SOURCE_MANIFEST_SHA256):
    """Verify source-manifest metadata, return counts and hashes only."""
    digest = _pin(data, expected_sha256)
    raw = _json(data)
    full_train = _identifiers(raw.get("full_train"))
    full_test = _identifiers(raw.get("full_test"))
    if len(full_train) != 800 or len(full_test) != 200 or full_train & full_test:
        raise MetadataError("Original full split cardinality or disjointness differs")
    universe = full_train | full_test
    scarce_train = _identifiers(raw.get("scarce_train"))
    scarce_test = _identifiers(raw.get("scarce_test", raw["full_test"]))
    if (
        len(scarce_train) != 200
        or not scarce_train <= full_train
        or scarce_test != full_test
    ):
        raise MetadataError(
            "Original scarce split must retain full test set and training subset"
        )
    counts = {
        "full_train": len(full_train),
        "full_test": len(full_test),
        "scarce_train": len(scarce_train),
        "scarce_test": len(scarce_test),
    }
    for task in ("reynolds", "aoa"):
        train = _identifiers(raw.get(task + "_train"))
        test = _identifiers(raw.get(task + "_test"))
        if train & test or train | test != universe:
            raise MetadataError(
                "Original extrapolation partitions must be disjoint over source cases"
            )
        counts[task + "_train"] = len(train)
        counts[task + "_test"] = len(test)
    return {
        "state": "manifest_metadata_verified",
        "sha256": digest,
        "counts": counts,
        "source_case_count": len(universe),
        "case_identifiers_returned": False,
        "source_published_pin": expected_sha256 == SOURCE_MANIFEST_SHA256,
    }


def inspect_fluidsbench_metadata(root, *, revision, spec_sha256, binding_sha256):
    """Audit only metadata from a locally materialised pinned external contract folder.

    `root` contains submission-spec.json and official-release-binding.json and the
    referenced split-index/support-manifest JSON metadata. Caller must supply
    separately verified byte pins for the two root files. Revision is recorded
    as a caller assertion; no Git or network operations take place here.
    """
    root = Path(root).resolve()
    if not isinstance(revision, str) or re.fullmatch(r"[a-f0-9]{40}", revision) is None:
        raise MetadataError("Exact externally verified revision required")
    spec_data = _read(root, "submission-spec.json")
    binding_data = _read(root, "official-release-binding.json")
    digests = {
        "submission-spec.json": _pin(spec_data, spec_sha256),
        "official-release-binding.json": _pin(binding_data, binding_sha256),
    }
    spec = _json(spec_data)
    binding = _json(binding_data)
    if spec.get("dataset_id") != "airfrans":
        raise MetadataError("Wrong external dataset contract")
    entries = spec.get("splits")
    support = spec.get("scoring_support")
    if not isinstance(entries, list) or not entries or not isinstance(support, dict):
        raise MetadataError("Missing declared support or split metadata")
    if not isinstance(support.get("submissions_open"), bool):
        raise MetadataError("Explicit submission state is required")
    splits = {}
    split_sets = {}
    for item in entries:
        if not isinstance(item, dict):
            raise MetadataError("Malformed split spec")
        key = item.get("id")
        if (
            not isinstance(key, str)
            or re.fullmatch(r"[a-z0-9_]+", key) is None
            or key in splits
        ):
            raise MetadataError("Invalid or duplicate split ID")
        relative = str(_safe_relative(item.get("index_file")))
        data = _read(root, relative)
        digest = _pin(data, item.get("sha256"))
        ids = _identifiers(_json(data).get("case_ids"))
        if type(item.get("case_count")) is not int or item["case_count"] != len(ids):
            raise MetadataError("Declared split count differs from unique case IDs")
        split_sets[key] = ids
        digests[relative] = digest
        splits[key] = {
            "count": len(ids),
            "sha256": digest,
            "case_id_status": item.get("case_id_status"),
        }
    if (
        "full" in split_sets
        and "scarce" in split_sets
        and split_sets["full"] != split_sets["scarce"]
    ):
        raise MetadataError("FluidsBench full/scarce evaluation index sets differ")
    support_path = str(_safe_relative(support.get("manifest_file")))
    manifest_bytes = _read(root, support_path)
    digests[support_path] = _pin(manifest_bytes, support.get("manifest_sha256"))
    # Verify byte digest and JSON shape only; never extract fields, label values,
    # case geometry, profile truth, or scoring-support arrays.
    _json(manifest_bytes)
    if not isinstance(binding.get("publicly_published"), bool) or not isinstance(
        binding.get("submissions_opened"), bool
    ):
        raise MetadataError("Explicit official binding publication states required")
    flags = {
        "spec_submissions_open": support["submissions_open"],
        "binding_publicly_published": binding["publicly_published"],
        "binding_submissions_opened": binding["submissions_opened"],
        "binding_status": binding.get("status"),
    }
    conflict = (
        support["submissions_open"] != binding["submissions_opened"]
        or support["submissions_open"]
        and not binding["publicly_published"]
    )
    return {
        "state": "metadata_conflict" if conflict else "metadata_verified_only",
        "revision_asserted": revision,
        "dataset_version": spec.get("dataset_version"),
        "evaluation_reference_version": spec.get("evaluation_reference_version"),
        "support_release_id": support.get("release_id"),
        "split_metadata": splits,
        "digests": digests,
        "publication_flags": flags,
        "submission_eligibility_verified": False,
        "metadata_conflict": conflict,
        "case_identifiers_returned": False,
    }


def inspect_metadata(
    root, *, revision, spec_sha256, binding_sha256, original_manifest=None
):
    """Fail-closed evidence record; never trains, evaluates, scores or submits."""
    official = inspect_fluidsbench_metadata(
        root, revision=revision, spec_sha256=spec_sha256, binding_sha256=binding_sha256
    )
    if original_manifest is None:
        original = {
            "state": "source_manifest_missing",
            "published_sha256": SOURCE_MANIFEST_SHA256,
        }
    else:
        p = Path(original_manifest)
        if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_METADATA_BYTES:
            raise MetadataError(
                "Original source manifest must be a bounded regular file"
            )
        original = inspect_original_manifest(p.read_bytes())
    return {
        "schema": SCHEMA,
        "external_case": "external_benchmark:airfrans",
        "status": "METADATA_ONLY_INCOMPLETE"
        if original["state"] != "manifest_metadata_verified"
        or official["metadata_conflict"]
        else "METADATA_ONLY",
        "original_airfrans": original,
        "fluidsbench": official,
        "ai_physics": {
            "state": "distinct_unverified_pack_metadata",
            "ids": list(AI_PHYSICS_IDS),
            "cross_provider_case_mapping_verified": False,
        },
        "licenses": {
            "original_database": "ODbL-1.0",
            "original_reader": "MIT",
            "upstream_license_document": SOURCE_LICENSE_DOC,
            "third_party_derived_artifacts_cleared": False,
        },
        "data_loaded": False,
        "native_cases_executed": 0,
        "model_trained": False,
        "physics_verified": False,
        "official_score": None,
        "submission_sent": False,
        "production_approved": False,
    }
