import pytest

from pinneapple_systems.process_components.cht_interfaces import (
    solver_adapter_params,
    verify_interfaces,
)

NAMES={"hot_to_wall":"hot_to_wall","wall_to_hot":"wall_to_hot",
       "cold_to_wall":"cold_to_wall","wall_to_cold":"wall_to_cold"}

def make_case(root):
    for region,neighbors in {"hot":["wall"],"cold":["wall"],"wall":["hot","cold"]}.items():
        p=root/"constant"/region/"polyMesh"
        p.mkdir(parents=True)
        entries=[]
        for other in neighbors:
            entries.append(f"{region}_to_{other} {{ type mappedWall; sampleRegion {other}; samplePatch {other}_to_{region}; nFaces 12; startFace 0; }}")
        (p/"boundary").write_text("FoamFile { format ascii; }\n"+str(len(entries))+"\n(\n"+"\n".join(entries)+"\n)")
        (root/f"log.checkMesh.{region}").write_text("Mesh OK.\n")

def test_reciprocal_mapping(tmp_path):
    make_case(tmp_path)
    assert verify_interfaces(tmp_path,NAMES)["interfaces_verified"]
    assert solver_adapter_params(tmp_path,NAMES)["commands"]==["chtMultiRegionFoam"]

def test_mismatched_faces(tmp_path):
    make_case(tmp_path)
    p=tmp_path/"constant/hot/polyMesh/boundary"
    p.write_text(p.read_text().replace("nFaces 12","nFaces 13"))
    assert not verify_interfaces(tmp_path,NAMES)["interfaces_verified"]
    with pytest.raises(ValueError):
        solver_adapter_params(tmp_path,NAMES)

def test_missing_mesh_log(tmp_path):
    make_case(tmp_path)
    (tmp_path/"log.checkMesh.cold").unlink()
    with pytest.raises(ValueError):
        solver_adapter_params(tmp_path,NAMES)
