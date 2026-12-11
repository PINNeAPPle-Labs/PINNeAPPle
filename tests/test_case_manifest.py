from pinneapple.case_manifest import Case, load_manifest, split_cases
from pathlib import Path
import pytest


def test_grouped_split():
    cases = [Case(str(i), str(i//2), Path("cad"), Path("sim")) for i in range(20)]
    parts = split_cases(cases, seed=42)
    groups = [{c.geometry_id for c in part} for part in parts.values()]
    assert all(groups)
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert sum(map(len, parts.values())) == len(cases)
    assert parts == split_cases(cases, seed=42)


def test_manifest(tmp_path):
    (tmp_path / "a.step").touch()
    (tmp_path / "a.h5").touch()
    manifest = tmp_path / "cases.csv"
    manifest.write_text("case_id,geometry_id,geometry,simulation\n1,g1,a.step,a.h5\n")
    assert load_manifest(manifest)[0].simulation == tmp_path / "a.h5"
    (tmp_path / "a.h5").unlink()
    with pytest.raises(FileNotFoundError):
        load_manifest(manifest)
