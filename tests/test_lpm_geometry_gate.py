"""O portão da geometria: o que ele recusa, o que ele só anota, e o que ele deixou passar no catálogo de hoje.

Um portão que recusa o catálogo inteiro não é um portão, é um bloqueio; um que aceita tudo também não é. Os testes
abaixo fixam as duas pontas: as nuvens construídas para falhar falham com a razão certa, e as sessenta e duas famílias
reais do repositório passam — com nota quando há nota a dar, porque o defeito conhecido vai para o manifesto.

O caso que motivou a camada da malha está aqui também: a esfera de direções da antena tinha 32 triângulos de área zero
depois da solda dos polos e deixava de ser uma esfera fechada. Ela é conferida como malha, não como nuvem.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_neural.lpm_meshes import grid_shell, weld
from pinneapple_neural.lpm_pipeline import FieldFamily, Reference, families
from pinneapple_neural.lpm_stages.validity import (
    GeometryRejected,
    check_cloud,
    check_surface,
    require,
)


def _plane(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n))
    points = np.stack([x.ravel(), y.ravel()], axis=1)
    return points, np.tile(np.array([0.0, 1.0]), (len(points), 1))


# ------------------------------------------------------------------------------------------------ a nuvem
def test_a_regular_cloud_passes():
    reasons, notes, metrics = check_cloud(*_plane(), dim=2, length=1.0)
    assert not reasons
    assert metrics["n_points"] == 144
    assert metrics["extent_over_length"] == pytest.approx(1.0)


def test_a_cloud_in_the_wrong_unit_is_refused():
    """O caso que o portão existe para pegar: milímetros num corpo declarado em metros. O campo sai, e é aritmética."""
    points, normals = _plane()
    reasons, _, metrics = check_cloud(points * 1e-7, normals, dim=2, length=1.0)
    assert reasons and "mesma unidade" in reasons[0]
    assert metrics["extent_over_length"] < 1e-5


def test_a_cloud_that_collapsed_into_one_point_is_refused():
    points, normals = _plane()
    reasons, _, _ = check_cloud(np.zeros_like(points), normals, dim=2, length=1.0)
    assert reasons and "coincidem" in reasons[0]


def test_non_finite_and_wrong_shapes_are_refused():
    points, normals = _plane()
    broken = points.copy()
    broken[3, 0] = np.nan
    assert check_cloud(broken, normals, dim=2, length=1.0)[0]
    assert check_cloud(points, normals[:, :1], dim=2, length=1.0)[0]
    assert check_cloud(points[:, :1], normals[:, :1], dim=2, length=1.0)[0]


def test_a_curve_inside_a_two_dimensional_plane_is_a_note_and_not_a_refusal():
    """`pp_contact2d` e outras dezesseis famílias devolvem uma linha e declaram ``dim = 2``: é o desenho delas."""
    line = np.stack([np.linspace(0.0, 1.0, 40), np.zeros(40)], axis=1)
    reasons, notes, _ = check_cloud(line, np.tile(np.array([0.0, -1.0]), (40, 1)), dim=2, length=1.0)
    assert not reasons
    assert notes and "curva" in notes[0]


def test_zero_normals_are_a_note_because_the_family_declares_them_that_way():
    """`pp_waveguide` e `pp_freesurface` não têm superfície e devolvem normal nula em todo ponto: fica escrito."""
    points, _ = _plane()
    reasons, notes, metrics = check_cloud(points, np.zeros_like(points), dim=2, length=1.0)
    assert not reasons
    assert any("nulas" in note for note in notes)
    assert metrics["normal_error"] == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------ a malha
def test_a_closed_sphere_is_accepted_and_an_open_patch_is_a_note():
    vertices, faces = weld(*_grid_sphere())
    reasons, notes, metrics = check_surface(vertices, faces)
    assert not reasons, reasons
    assert metrics["watertight"] and metrics["shells"] == 1
    patch = faces[: len(faces) // 2]                       # metade da esfera: um retalho, com borda
    reasons, notes, metrics = check_surface(vertices, patch)
    assert not reasons
    assert notes and "aberta" in notes[0]


def test_the_weld_drops_the_triangles_that_collapse_at_a_pole():
    """32 triângulos de área zero deixavam a esfera da antena em 33 cascas e com aresta não-manifold."""
    vertices, faces = _grid_sphere()
    welded_vertices, welded_faces = weld(vertices, faces)
    assert len(welded_faces) == len(faces) - 32
    _, _, metrics = check_surface(welded_vertices, welded_faces)
    assert metrics["watertight"] and metrics["shells"] == 1 and metrics["intersections"] == 0
    # e a malha sem soldar a **mesma** construção seria recusada, que é o que o portão teria feito antes da correção
    reasons, _, _ = check_surface(vertices, faces)
    assert reasons and "área zero" in reasons[0]


def test_a_degenerate_triangle_is_refused():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    faces = np.array([[0, 1, 2]])                          # três pontos colineares: área zero
    reasons, _, _ = check_surface(vertices, faces)
    assert reasons


def test_a_face_pointing_at_a_vertex_that_does_not_exist_is_refused():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    reasons, _, _ = check_surface(vertices, np.array([[0, 1, 7]]))
    assert reasons and "índice" in reasons[0]


def _grid_sphere(rows: int = 24, cols: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """A esfera de direções da antena, montada como ela monta: grade em polar por azimute, polos soldados."""
    theta = np.linspace(0.0, np.pi, rows)
    phi = np.linspace(0.0, 2.0 * np.pi, cols, endpoint=False)
    grid = np.stack([np.outer(np.sin(theta), np.cos(phi)).ravel(),
                     np.outer(np.sin(theta), np.sin(phi)).ravel(),
                     np.outer(np.cos(theta), np.ones(cols)).ravel()], axis=1)
    return grid, grid_shell(rows, cols, wrap=True, pole_rows=(0, rows - 1))


# ------------------------------------------------------------------------------------------------ o catálogo
def test_every_family_in_the_catalogue_passes_the_cloud_gate():
    """As 62 famílias, cada uma com uma variação gerada: nenhuma recusada, e as que têm defeito conhecido o declaram."""
    for name, family in families().items():
        try:
            specs = family.specs()
        except FileNotFoundError:                          # família de campanha sem o dado em disco: nada a conferir
            continue
        if specs is None:
            from pinneapple_neural.lpm_pipeline import draw

            specs = draw(family, 1, 1, seed=11)
        if not specs:                                      # uma família de campanha sem o dataset: nada a conferir
            continue
        points, normals = family.points_and_normals(specs[0])
        reasons, notes, metrics = check_cloud(np.asarray(points), np.asarray(normals), dim=family.dim,
                                              length=float(family.characteristic_length_m))
        assert not reasons, f"{name}: {reasons}"
        assert metrics["n_points"] == len(points)


def test_the_gate_is_what_the_dataset_stage_calls_and_it_raises_with_the_reason():
    from pinneapple_neural.lpm_families_industry import ColdPlate
    from pinneapple_neural.lpm_pipeline import draw

    family = ColdPlate()
    spec = draw(family, 1, 1, seed=5)[0]
    points, normals = family.points_and_normals(spec)
    report = require(family, spec, np.asarray(points), np.asarray(normals))  # passa e devolve o relatório
    assert report["ok"] and report["metrics"]["cloud"]["n_points"] == len(points)
    with pytest.raises(GeometryRejected) as problem:
        require(family, spec, np.asarray(points) * 1e-9, np.asarray(normals))
    assert "unidade" in str(problem.value) and str(spec.label) in str(problem.value)


# ------------------------------------------------------------------------------------------------ no dataset
class _InMillimetres(FieldFamily):
    """Uma família cujos pontos saem em milímetros num espaço declarado em metros — o erro de unidade, plantado."""

    name = "pp_in_millimetres"
    title = "um corpo na unidade errada"
    domain = "teste"
    dim = 2
    field_names = ("f",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 1.0
    n_points = 144
    tolerance = 0.1
    geometry_params = {"size": (0.5, 1.0)}
    operating_params = {"load": (1.0, 2.0)}
    reference = Reference("a unidade errada", "teste", ("nenhuma", "nenhuma", "nenhuma"))

    def points_and_normals(self, spec):
        points, normals = _plane()
        return points * 1e-7 * spec.geometry["size"], normals

    def field(self, spec):
        points, _ = self.points_and_normals(spec)
        return points[:, :1] * spec.operating["load"]


def test_a_design_the_gate_refuses_is_recorded_with_the_gate_that_refused_it(tmp_path):
    """O manifesto diz **qual** portão recusou: "a geometria não é um corpo" e "o solver não convergiu" pedem coisas
    diferentes de quem lê, e somados no mesmo número escondem a que importa."""
    from pinneapple_neural.lpm_stages.dataset import generate_dataset

    manifest = generate_dataset(_InMillimetres(), tmp_path / "d", n_geometries=3, conditions_per_geometry=1, seed=0)
    assert manifest["design_gate"] == "pinneapple.lpm.design_gate/1"
    assert manifest["n_designs"] == 0 and manifest["n_failed"] == 3
    assert manifest["n_rejected_by_geometry"] == 3
    assert all(item["gate"] == "geometry" for item in manifest["failed"])
    assert all("unidade" in item["reason"] for item in manifest["failed"])


def test_the_gate_verdict_and_the_notes_are_written_beside_each_design(tmp_path):
    from pinneapple_neural.lpm_families_industry import ColdPlate
    from pinneapple_neural.lpm_stages.dataset import generate_dataset

    manifest = generate_dataset(ColdPlate(), tmp_path / "d", n_geometries=2, conditions_per_geometry=1, seed=3,
                                cache_local=False)
    assert manifest["n_designs"] == 2 and manifest["n_failed"] == 0
    record = manifest["designs"][0]
    assert record["design_gate"]["cloud"]["n_points"] == ColdPlate.n_points
    # o `pp_coldplate` devolve uma linha: a nota do portão vai no registro, porque um defeito declarado não é defeito
    assert any(note.startswith("curva:") for note in record.get("gate_notes") or [])


def test_the_audit_judges_a_dataset_that_was_written_before_the_gate_existed(tmp_path):
    """A campanha que começou antes do portão tem datasets sem veredito; a auditoria é o que diz se eles passariam."""
    from benchmarks.lpm_audit import audit_dataset
    from pinneapple_neural.lpm_families_industry import ColdPlate
    from pinneapple_neural.lpm_stages.dataset import generate_dataset

    directory = tmp_path / "d"
    manifest = generate_dataset(ColdPlate(), directory, n_geometries=2, conditions_per_geometry=1, seed=4,
                                cache_local=False)
    for record in manifest["designs"]:                 # apaga o veredito: é o que um dataset antigo tem
        record.pop("design_gate", None)
        record.pop("gate_notes", None)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report = audit_dataset(directory, echo=lambda *_: None)
    assert report["n_checked"] == 2 and report["n_rejected"] == 0
    assert (directory / "gate_audit.json").is_file()

    # e a mesma auditoria recusa quando a geometria que a família devolve **hoje** não é a que foi escrita
    original = ColdPlate.points_and_normals

    def shrunk(self, spec):
        points, normals = original(self, spec)
        return np.asarray(points) * 1e-9, normals

    ColdPlate.points_and_normals = shrunk
    try:
        report = audit_dataset(directory, echo=lambda *_: None)
    finally:
        ColdPlate.points_and_normals = original
    assert report["n_rejected"] == 2 and report["n_rejected_total"] == 2
    assert all("unidade" in item["reason"] for item in report["rejected"])
