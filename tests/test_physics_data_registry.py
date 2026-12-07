import pytest
from pinneapple_core.ontology import PhysicalSystem
from pinneapple_data.physics_registry import PhysicsDatasetCard, PhysicsDataRegistry


def test_registry(tmp_path):
    card = PhysicsDatasetCard(dataset_id="heat", version="1", system=PhysicalSystem(name="heat"),
        source="example", license="MIT", content_hash="sha256:"+"a"*64,
        kind="synthetic", coverage={"T": (300, 500)}, architectures=["FNO"])
    registry = PhysicsDataRegistry()
    registry.register(card)
    assert registry.search(architecture="FNO", bounds={"T": (310, 400)}) == [card]
    assert not registry.search(bounds={"T": (200, 400)})
    with pytest.raises(ValueError):
        registry.register(card.model_copy(update={"source": "different"}))
    path = tmp_path / "registry.json"
    registry.save(path)
    assert PhysicsDataRegistry.load(path).get("heat", "1") == card
