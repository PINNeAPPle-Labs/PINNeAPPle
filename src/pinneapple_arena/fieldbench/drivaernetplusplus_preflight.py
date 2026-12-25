"""License/status preflight for the distinct DrivAerNet++ benchmark.

Metadata only. This commercial-R&D catalog has no separately verified
commercial data licence. Never download or process data, support payloads
or weights, never run training/scoring, and never override that block from
an unverified command-line flag. The official evaluator's availability
is not a grant of data-use rights.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .ahmedml_preflight import read_bound_json

CONTRACT_REVISION = "f82962a3f9c8bd6c48256c23442dbcd1bfc864dc"
SOURCE_DOI = "doi:10.7910/DVN/K7PWNJ"
SOURCE_VERSION = "1.0"
SPLITS_COMMIT = "8b8c053053aa0f27c30f73af00be070a20205858"
DATA_LICENCE = "CC BY-NC 4.0"
METADATA_BLOBS = {
    "submission-spec.json": "86ef5f041a977765be4887f7bc242c9aee2acfe1",
    "splits/official_test.json": "1ddb6024a25782266bd4252899517361d7fd0b94",
    "public-source-identity/drivaernetplusplus-public-source-identity-v1.json": "3c858cf4497e06a328842ccdc47f746727af8a45",
    "support-distribution-v1.json": "abab9a92ecec8868d65ffc7b4bec62f465fdd4f2",
}


def audit_metadata(contract_root):
    """Read only four immutable *metadata* JSONs; no native data path exists."""
    root=Path(contract_root)
    meta={rel:read_bound_json(root,rel,sha) for rel,sha in METADATA_BLOBS.items()}
    spec=meta["submission-spec.json"]
    split=meta["splits/official_test.json"]
    source=meta["public-source-identity/drivaernetplusplus-public-source-identity-v1.json"]
    dist=meta["support-distribution-v1.json"]
    pins=spec["scoring_support"]["public_supports"][0]["source_pins"]
    if any(x["dataset_id"]!="drivaernetplusplus" for x in (spec,split,source,dist)):
        raise ValueError("metadata dataset identity mismatch")
    if (pins["dataverse_doi"]!=SOURCE_DOI or pins["dataverse_version"]!=SOURCE_VERSION
            or pins["data_licence"]!=DATA_LICENCE or pins["splits_commit"]!=SPLITS_COMMIT
            or source["source"]["dataverse_doi"]!=SOURCE_DOI or source["source"]["dataverse_version"]!=SOURCE_VERSION
            or source["source"]["licence"]!=DATA_LICENCE or not dist["licence"].startswith(DATA_LICENCE)):
        raise ValueError("public source/rights binding mismatch")
    if (split["split_id"]!="official_test" or split["case_id_status"]!="official"
            or spec["scoring_support"]["status"]!="official"
            or not spec["scoring_support"]["coverage_contract"]["complete_case_and_entity_coverage_required"]):
        raise ValueError("official coverage contract mismatch")
    ids=split["case_ids"]
    cases=source["cases"]
    if (len(ids)!=1154 or len(set(ids))!=len(ids) or split["case_count"]!=len(ids)
            or source["case_count"]!=len(ids) or [x["case_id"] for x in cases]!=ids
            or dist["case_count"]!=len(ids)):
        raise ValueError("official case count/order mismatch")
    if any(c["size_bytes"]<=0 or c["point_count"]<=0 or not re.fullmatch(r"[0-9a-f]{64}",c["sha256"]) for c in cases):
        raise ValueError("invalid native file metadata")
    archive_ids=[i for a in dist["archives"] for i in a["case_ids"]]
    if (len(archive_ids)!=len(ids) or len(set(archive_ids))!=len(ids) or set(archive_ids)!=set(ids)
            or any(a["size_bytes"]<=0 or not re.fullmatch(r"[0-9a-f]{64}",a["sha256"]) for a in dist["archives"])):
        raise ValueError("invalid official support coverage/identity")
    source_bytes=sum(c["size_bytes"] for c in cases)
    support_bytes=sum(a["size_bytes"] for a in dist["archives"])
    if source_bytes!=source["total_bytes"] or support_bytes!=dist["total_bytes"]:
        raise ValueError("metadata byte totals mismatch")
    return {
        "dataset":"drivaernetplusplus","source_doi":SOURCE_DOI,"source_version":SOURCE_VERSION,
        "source_split_commit":SPLITS_COMMIT,"contract_revision":CONTRACT_REVISION,
        "data_licence":DATA_LICENCE,"code_licence_distinct":pins["code_licence"],
        "official_external_status":spec["scoring_support"]["status"],
        "official_external_submissions_open":spec["scoring_support"]["submissions_open"],
        "support_distribution_status":dist["status"],"split":"official_test",
        "evaluation_cases":len(ids),"native_surface_points":sum(c["point_count"] for c in cases),
        "native_test_file_bytes":source_bytes,"support_archive_count":len(dist["archives"]),
        "support_compressed_bytes":support_bytes,"metadata_git_blob_hashes":METADATA_BLOBS,
        "status":"blocked_commercial_data_licence_unverified",
        "licence_reason":"Public source is noncommercial-only. Commercial ML training, product or R&D requires a separately verified agreement from the rightsholders; none has been established for this campaign.",
        "can_retrieve_data":False,"can_train":False,"can_score":False,"can_publish_weights":False,
        "native_data_retrieved":False,"support_payload_retrieved":False,"model":None,
        "official_score":None,"production_approved":False,
        "note":"Public benchmark metadata and source code do not grant a commercial data licence. This report is not scoring or a licensing opinion. No data access or processing occurs.",
    }


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract-root",required=True,help="Local public contract metadata only, exact FluidsBench commit")
    p.add_argument("--output",type=Path)
    args=p.parse_args(argv)
    result=audit_metadata(args.contract_root)
    payload=json.dumps(result,indent=2)+"\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload,end="")
    return result


if __name__=="__main__":
    main()
    raise SystemExit(3)  # fail closed: metadata inspection does not authorize execution
