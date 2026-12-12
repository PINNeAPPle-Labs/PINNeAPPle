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


def test_zip_slip(tmp_path):
    from io import BytesIO
    from zipfile import ZipFile
    from pinneapple_registry.archive_security import extract_surrogate
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("../card.json", "{}")
        archive.writestr("model.pkl", b"bad")
    with pytest.raises(ValueError):
        extract_surrogate(buf.getvalue(), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_untrusted_pickle_not_loaded(tmp_path, monkeypatch):
    from pinneapple_analysis.surrogate import SurrogateModel
    def forbidden(*args, **kwargs):
        pytest.fail("untrusted checkpoint reached deserializer")
    monkeypatch.setattr(SurrogateModel, "load", forbidden)
    with pytest.raises(PermissionError):
        ModelGateway(str(tmp_path)).publish("test", tmp_path / "untrusted")


def test_valid_archive(tmp_path):
    from io import BytesIO
    from zipfile import ZipFile
    from pinneapple_registry.archive_security import extract_surrogate
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("bundle/card.json", "{}")
        archive.writestr("bundle/model.pkl", b"opaque")
    result = extract_surrogate(buf.getvalue(), tmp_path / "out")
    assert (result / "model.pkl").read_bytes() == b"opaque"


def test_dangerous_pickle_refused_even_when_trusted(tmp_path, monkeypatch):
    from pinneapple_analysis.surrogate import SurrogateModel
    model = tmp_path / "incoming"
    model.mkdir()
    (model / "model.pkl").write_bytes(b"cbuiltins\neval\n.")
    monkeypatch.setattr(SurrogateModel, "load", lambda *a: pytest.fail("unsafe load"))
    gateway = ModelGateway(str(tmp_path / "registry"))
    with pytest.raises(PermissionError, match="static security"):
        gateway.publish("test", model, trusted_checkpoint=True)
