import pytest

from pinneapple_registry.gateway import ModelGateway, validate_name, validate_remote_uri


@pytest.mark.parametrize("name", ["", "../escape", "/absolute", ".hidden", "_internal", "a/b", "a\\b"])
def test_invalid_model_name(name):
    with pytest.raises(ValueError):
        validate_name(name)


@pytest.mark.parametrize("uri", [
    "https://evil.example/v1/models/a",
    "https://trusted.example.evil.example/v1/models/a",
    "https://user@trusted.example/v1/models/a",
    "file:///tmp/model",
])
def test_remote_host_rejected(uri):
    with pytest.raises(PermissionError):
        validate_remote_uri(uri, ["trusted.example"])


def test_allowed_host():
    validate_remote_uri("https://trusted.example/v1/models/a", ["trusted.example"])


def test_direct_publish_rejected_before_network(tmp_path):
    gateway = ModelGateway(str(tmp_path))
    with pytest.raises(PermissionError):
        gateway.publish("test", "https://evil.example/v1/models/a", kind="remote")
    assert not (tmp_path / "test").exists()


def test_ref_publish_rejected_before_network(tmp_path):
    gateway = ModelGateway(str(tmp_path))
    with pytest.raises(PermissionError):
        gateway.publish_ref({"name": "test", "uri": "https://evil.example/v1/models/a"})
    assert not (tmp_path / "test").exists()
