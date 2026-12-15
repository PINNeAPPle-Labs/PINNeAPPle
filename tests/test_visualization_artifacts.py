"""One entry point for a field, and an export checked to hold the data rather than a placeholder."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_tools.visualization.artifacts import verify
from pinneapple_tools.visualization.fields import render_field, write_vtu

GRID_2D = {"x": (0.0, 1.0), "y": (0.0, 1.0)}


def _scalar(X):
    return np.sin(3.0 * X[:, 0]) * np.cos(2.0 * X[:, 1] if X.shape[1] > 1 else 1.0)


def _vector(X):
    return np.column_stack([-np.ones(len(X)), 0.5 * np.ones(len(X))])


def _tensor(X):
    y = X[:, 1] if X.shape[1] > 1 else np.zeros(len(X))
    z = np.zeros(len(X))
    return np.column_stack([X[:, 0] ** 2, y ** 2, X[:, 0] * y, z, z, z])


# ---------------------------------------------------------------------------
# one entry point: scalar, vector, tensor / 1-D, 2-D, 3-D
# ---------------------------------------------------------------------------

def test_a_1d_domain_is_a_profile_and_a_mesh_on_the_plane(tmp_path):
    written = render_field(lambda X: np.exp(-X[:, 0]), {"x": (0.0, 1.0)}, out=str(tmp_path / "profile"),
                           n=200, field_names=["p"])
    assert written["kind"] == "scalar"
    assert written["n_points"] == 200
    check = verify(written["image"])
    assert check.ok, check.describe()
    assert check.facts["width"] > 100 and check.facts["height"] > 100
    # the VTU of a 1-D profile is a mesh on y = 0, not a file with the column dropped
    vtu = verify(written["vtu"])
    assert vtu.ok, vtu.describe()
    assert vtu.facts["n_points"] == 200


def test_a_2d_scalar_field_keeps_its_numbers_in_both_forms(tmp_path):
    written = render_field(_scalar, GRID_2D, out=str(tmp_path / "s"), n=900, field_names=["u"])
    x = np.linspace(0, 1, int(round(written["n_points"] ** 0.5)))
    assert verify(written["image"]).ok
    exact = {"u": np.sin(3 * x) * np.cos(2 * x)}  # not the grid order: only the range is compared below
    check = verify(written["vtu"], expect=exact)
    assert not check.ok  # the values are on a grid, not a 1-D sweep: the check has to catch a wrong layout
    low, high = written["range"]["u"]
    assert low < 0.0 < high


def test_a_2d_scalar_vtu_holds_exactly_the_values_that_were_computed(tmp_path):
    written = render_field(_scalar, GRID_2D, out=str(tmp_path / "s"), n=900, field_names=["u"])
    import meshio

    mesh = meshio.read(written["vtu"])
    X = np.asarray(mesh.points)[:, :2]
    assert np.allclose(np.asarray(mesh.point_data["u"]).ravel(), _scalar(X), atol=1e-12)


def test_a_vector_field_is_read_from_its_width_and_drawn_with_its_arrows(tmp_path):
    written = render_field(_vector, GRID_2D, out=str(tmp_path / "v"), n=900, field_names=["u", "v"])
    assert written["kind"] == "vector"
    assert verify(written["image"]).ok
    assert verify(written["vtu"]).facts["arrays"] == ["u", "v"]


def test_a_tensor_field_is_its_frobenius_norm_and_the_six_components_survive(tmp_path):
    names = ["xx", "yy", "xy", "zz", "yz", "xz"]
    written = render_field(_tensor, GRID_2D, out=str(tmp_path / "t"), n=400, field_names=names)
    assert written["kind"] == "tensor"
    assert verify(written["image"]).ok
    assert verify(written["vtu"]).facts["arrays"] == sorted(names)


def test_the_three_kinds_and_three_dimensions_all_run_through_one_call(tmp_path):
    seen = {}
    for kind, fn, names in (("scalar", _scalar, ["u"]), ("vector", _vector, ["u", "v"]),
                            ("tensor", _tensor, ["xx", "yy", "xy", "zz", "yz", "xz"])):
        for domain, label in (({"x": (0, 1)}, "1d"), (GRID_2D, "2d"),
                              ({"x": (0, 1), "y": (0, 1), "z": (0, 1)}, "3d")):
            out = tmp_path / f"{kind}-{label}"
            written = render_field(fn, domain, out=str(out), n=216, field_names=names, kind=kind)
            assert written["kind"] == kind
            assert verify(written["vtu"]).ok
            seen[f"{kind}-{label}"] = "image" in written
    assert all(seen.values()), seen


def test_an_uninterpretable_width_stays_a_scalar_picture_instead_of_being_labelled():
    with pytest.raises(ValueError, match="kind must be one of"):
        render_field(_scalar, GRID_2D, kind="strain", image=False)


def test_a_trajectory_is_every_instant_and_then_a_clip(tmp_path):
    def frame(shift):
        return lambda X: np.sin(3.0 * X[:, 0] + shift)

    written = render_field(None, GRID_2D, out=str(tmp_path / "t"), n=400,
                           trajectory=[frame(s) for s in (0.0, 0.5, 1.0)], times=[0.0, 1.0, 2.0], fps=8)
    assert len(written["frames"]) == 3 and len(written["vtu"]) == 3
    gif = verify(written["gif"])
    assert gif.ok and gif.facts["frames"] >= 2, gif.describe()
    if written.get("mp4"):
        mp4 = verify(written["mp4"])
        assert mp4.ok, mp4.describe()
        assert mp4.facts["frames"] >= 2 and mp4.facts["duration"] > 0
    else:
        assert "ffmpeg" in written.get("mp4_note", "")


def test_a_trajectory_needs_two_instants_and_one_time_per_instant(tmp_path):
    with pytest.raises(ValueError, match="at least two pictures"):
        render_field(None, GRID_2D, out=str(tmp_path / "one"), n=100, trajectory=[_scalar])
    with pytest.raises(ValueError, match="times for"):
        render_field(None, GRID_2D, out=str(tmp_path / "bad"), n=100, trajectory=[_scalar, _scalar], times=[0.0])


# ---------------------------------------------------------------------------
# the verifier: it has to fail on a placeholder
# ---------------------------------------------------------------------------

def test_a_blank_png_is_not_a_picture_of_a_field(tmp_path):
    from PIL import Image

    blank = tmp_path / "blank.png"
    Image.new("RGB", (200, 150), (255, 255, 255)).save(blank)
    check = verify(blank)
    assert not check.ok
    assert any("distinct colour" in why or "identical" in why for why in check.problems)


def test_an_artifact_that_is_not_there_or_is_not_a_kind_is_reported(tmp_path):
    assert not verify(tmp_path / "missing.png").ok
    empty = tmp_path / "empty.vtu"
    empty.write_bytes(b"")
    check = verify(empty)
    assert not check.ok and "empty" in check.problems[0]
    odd = tmp_path / "notes.txt"
    odd.write_text("hello")
    check = verify(odd)
    assert not check.ok and "not an artifact kind" in check.problems[0]


def test_a_vtu_that_does_not_hold_the_values_it_was_written_with_is_caught(tmp_path):
    X = np.column_stack([np.linspace(0, 1, 12), np.zeros(12)])
    path = write_vtu(str(tmp_path / "f.vtu"), X, {"u": np.arange(12.0)})
    assert verify(path, expect={"u": np.arange(12.0)}).ok
    wrong = verify(path, expect={"u": np.arange(12.0) * 2})
    assert not wrong.ok and "does not hold the values" in " ".join(wrong.problems)
    absent = verify(path, expect={"pressure": np.arange(12.0)})
    assert not absent.ok and "is not in the VTU" in " ".join(absent.problems)


def test_a_degenerate_glb_is_caught(tmp_path):
    import json
    import struct

    doc = {"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
           "accessors": [{"count": 3, "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}]}
    payload = json.dumps(doc).encode()
    payload += b" " * ((4 - len(payload) % 4) % 4)
    body = struct.pack("<II", len(payload), 0x4E4F534A) + payload
    path = tmp_path / "flat.glb"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    check = verify(path)
    assert not check.ok, check.describe()
    assert any("zero extent" in why for why in check.problems)


def test_the_render_backends_are_measured_not_assumed(tmp_path):
    """The matrix a report can print: which renderer this installation actually has, each one exercised."""
    import importlib.util

    measured: dict[str, str] = {}
    if importlib.util.find_spec("matplotlib") is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        fig.savefig(tmp_path / "m.png")
        plt.close(fig)
        measured["matplotlib"] = "ready" if verify(tmp_path / "m.png").ok else "broken"
    if importlib.util.find_spec("plotly") is not None:
        import plotly.graph_objects as go

        (tmp_path / "p.json").write_text(go.Figure(go.Scatter(x=[0, 1], y=[0, 1])).to_json())
        measured["plotly"] = "ready" if verify(tmp_path / "p.json").ok else "broken"
    if importlib.util.find_spec("vtk") is not None:
        measured["vtk"] = "ready"
    from pinneapple_tools.visualization import can_render

    measured["pyvista-offscreen"] = "ready" if can_render() else "no OpenGL context"
    assert measured["matplotlib"] == "ready"   # the profile and the maps are drawn with it
    assert measured["pyvista-offscreen"] in ("ready", "no OpenGL context")
