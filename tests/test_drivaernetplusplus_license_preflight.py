"""Metadata fixture checks, not dataset payloads or simulation results."""
import copy

import pytest

from pinneapple_arena.fieldbench import drivaernetplusplus_preflight as p


@pytest.fixture
def metadata():
    ids=[f"fixture-{i}" for i in range(1154)]
    pins={"dataverse_doi":p.SOURCE_DOI,"dataverse_version":p.SOURCE_VERSION,
          "data_licence":p.DATA_LICENCE,"code_licence":"MIT","splits_commit":p.SPLITS_COMMIT}
    common={"dataset_id":"drivaernetplusplus"}
    return {
        "submission-spec.json":common|{"scoring_support":{"public_supports":[{"source_pins":pins}],
            "status":"official","submissions_open":True,"coverage_contract":{"complete_case_and_entity_coverage_required":True}}},
        "splits/official_test.json":common|{"split_id":"official_test","case_id_status":"official","case_count":len(ids),"case_ids":ids},
        "public-source-identity/drivaernetplusplus-public-source-identity-v1.json":common|{"source":{"dataverse_doi":p.SOURCE_DOI,"dataverse_version":p.SOURCE_VERSION,"licence":p.DATA_LICENCE},
            "case_count":len(ids),"total_bytes":len(ids)*2,"cases":[{"case_id":i,"size_bytes":2,"point_count":3,"sha256":"a"*64} for i in ids]},
        "support-distribution-v1.json":common|{"status":"fixture","licence":p.DATA_LICENCE,"case_count":len(ids),"total_bytes":7,
            "archives":[{"case_ids":ids,"size_bytes":7,"sha256":"b"*64}]},
    }


def test_external_open_does_not_authorize_commercial_use(monkeypatch,metadata,tmp_path):
    monkeypatch.setattr(p,"read_bound_json",lambda root,rel,sha:metadata[rel])
    v=p.audit_metadata(tmp_path)
    assert v["evaluation_cases"]==1154
    assert v["native_surface_points"]==3462
    assert v["official_external_submissions_open"]
    assert not any(v[k] for k in ("can_retrieve_data","can_train","can_score","can_publish_weights"))
    assert v["official_score"] is None and v["model"] is None
    assert not v["native_data_retrieved"]


def test_wrong_license_or_split_order_fails(monkeypatch,metadata,tmp_path):
    wrong=copy.deepcopy(metadata)
    wrong["submission-spec.json"]["scoring_support"]["public_supports"][0]["source_pins"]["data_licence"]="MIT"
    monkeypatch.setattr(p,"read_bound_json",lambda root,rel,sha:wrong[rel])
    with pytest.raises(ValueError,match="rights binding"):
        p.audit_metadata(tmp_path)
    wrong=copy.deepcopy(metadata)
    wrong["splits/official_test.json"]["case_ids"].reverse()
    with pytest.raises(ValueError,match="order mismatch"):
        p.audit_metadata(tmp_path)
