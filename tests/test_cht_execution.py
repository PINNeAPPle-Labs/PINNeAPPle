from pinneapple_systems.process_components.cht_execution import (
    mesh_verdict,
    preflight_adapter_params,
    verify_region_logs,
)


def test_mesh_verdict():
    assert mesh_verdict("Checking geometry\nMesh OK.\nEnd\n")
    assert not mesh_verdict("End\n")
    assert not mesh_verdict("Failed 1 mesh checks.\nMesh OK.\n")
    assert not mesh_verdict("FOAM FATAL ERROR\nMesh OK.\n")


def test_missing_region_blocks(tmp_path):
    for r in ("hot","wall"):
        (tmp_path/f"log.checkMesh.{r}").write_text("Mesh OK.\n")
    assert not verify_region_logs(tmp_path)["mesh_verified"]
    (tmp_path/"log.checkMesh.cold").write_text("Mesh OK.\n")
    assert verify_region_logs(tmp_path)["mesh_verified"]


def test_adapter_preflight_only(tmp_path):
    p=preflight_adapter_params(tmp_path)
    assert p["solver"]=="chtMultiRegionFoam"
    assert len(p["commands"])==5
    assert "chtMultiRegionFoam" not in " ".join(p["commands"])
    for r in ("hot","wall","cold"):
        assert any(f"log.checkMesh.{r}" in c for c in p["commands"])
