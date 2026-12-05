import numpy as np
from pinneapple.case_dataset import load


def test_dataset(tmp_path):
    rows = ["case_id,geometry_id,geometry,simulation"]
    for i in range(6):
        (tmp_path / f"{i}.step").touch()
        np.savez(tmp_path / f"{i}.npz", p=np.full((4, 5, 1), float(i)))
        rows.append(f"{i},g{i},{i}.step,{i}.npz")
    manifest = tmp_path / "cases.csv"
    manifest.write_text("\n".join(rows))
    result = load(manifest, fields={"pressure": "p"}).preprocess(
        architecture="fno", targets=["pressure"], seed=42)
    train = result.partitions["train"]
    expected = np.mean([int(record["case_id"]) for record in train])
    np.testing.assert_allclose(result.normalizer.mean, [expected])
    assert all(record["fields"].shape == (1, 4, 5)
               for records in result.partitions.values() for record in records)
    groups = [{record["geometry_id"] for record in records}
              for records in result.partitions.values()]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
