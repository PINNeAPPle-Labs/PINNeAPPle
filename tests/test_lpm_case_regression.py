"""O conjunto de regressão da geometria: cada corpo inválido tem de continuar sendo recusado pelo motivo certo.

Um portão que para de recusar não falha: ele passa a aceitar. É por isso que este arquivo não pergunta "o portão
rodou?", e sim "o corpo com um buraco foi recusado por estar aberto, o com as faces ao contrário por ter volume
negativo, e o em milímetros por causa da escala?" — a recusa certa, não uma recusa qualquer.
"""
from __future__ import annotations

import numpy as np

from pinneapple_neural.lpm_case import cad, regression


def test_every_corpus_item_gets_the_verdict_it_expects():
    rows = regression.audit()
    failures = [(row["name"], row["expect"], row["verdict"], row["reasons"]) for row in rows if not row["matches"]]
    assert failures == []
    assert len(rows) == len(regression.CORPUS)
    assert sum(1 for row in rows if row["kind"] == "valid") == 7


def test_the_valid_bodies_are_all_closed_and_positively_oriented():
    rows = {row["name"]: row for row in regression.audit()}
    for name in ("caixa", "cilindro", "esfera", "placa_com_furo_2d", "aerofolio_2d", "extrusao"):
        assert rows[name]["verdict"] == "ok", rows[name]
    assert rows["caixa"]["checks"]["signed_volume"] > 0
    assert rows["caixa"]["checks"]["watertight"] is True


def test_the_open_body_is_refused_because_it_is_open():
    row = next(row for row in regression.audit() if row["name"] == "aberta")
    assert row["verdict"] == "rejected"
    assert row["checks"]["boundary_edges"] > 0
    assert any("aberta" in reason for reason in row["reasons"])


def test_the_duplicated_face_is_refused_as_non_manifold():
    row = next(row for row in regression.audit() if row["name"] == "nao_manifold")
    assert row["checks"]["nonmanifold_edges"] == 3
    assert any("não-manifold" in reason for reason in row["reasons"])


def test_the_inverted_body_is_refused_for_its_negative_volume():
    row = next(row for row in regression.audit() if row["name"] == "invertida")
    assert row["checks"]["signed_volume"] < 0
    assert any("apontam para dentro" in reason for reason in row["reasons"])


def test_the_millimetre_body_is_refused_by_the_scale_against_the_declared_length():
    row = next(row for row in regression.audit() if row["name"] == "escala")
    assert row["verdict"] == "rejected"
    assert any("escala" in reason for reason in row["reasons"])


def test_the_crossing_bodies_are_refused_by_the_intersection_test():
    row = next(row for row in regression.audit() if row["name"] == "intersecao")
    assert row["checks"]["intersections"] > 0
    assert any("interseção" in reason for reason in row["reasons"])


def test_two_shells_are_reported_as_a_note_and_not_as_a_refusal():
    """Uma montagem soldada é legítima: o caso tem de **contar** os componentes, não recusar o corpo por tê-los."""
    row = next(row for row in regression.audit() if row["name"] == "duas_cascas")
    assert row["checks"]["shells"] == 2
    assert any("cascas" in note for note in row["notes"])
    assert row["verdict"] == "ok"


def test_the_builders_that_only_have_limits_raise_at_construction():
    rows = {row["name"]: row for row in regression.audit()}
    assert rows["raio_negativo"]["verdict"] == "raised"
    assert rows["furo_maior_que_a_placa"]["verdict"] == "raised"


def test_the_corpus_is_small_enough_to_run_in_a_suite():
    """O conjunto inteiro tem de caber num teste: dois dígitos de corpos, e nenhum gmsh na construção."""
    assert len(regression.CORPUS) <= 20


def test_the_command_line_reports_success(capsys):
    assert regression.main([]) == 0
    printed = capsys.readouterr().out
    assert "corpo" in printed
    assert '"failures": 0' in printed


def test_a_regression_in_the_gate_is_visible_in_the_audit(monkeypatch):
    """Se um detector parar de recusar, o ``matches`` do corpo correspondente vai a falso — é o alarme do conjunto."""
    original = regression._geometry_checks

    def broken(geometry):
        checks = original(geometry)
        checks["reasons"] = [reason for reason in checks["reasons"] if "aberta" not in reason]
        return checks

    monkeypatch.setattr(regression, "_geometry_checks", broken)
    row = next(row for row in regression.audit(regression.corpus()) if row["name"] == "aberta")
    assert row["matches"] is False


def test_vertex_normals_of_a_box_point_outwards():
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n=2)
    from pinneapple_neural.lpm_case.case import identify

    found = identify(box, flow_axis=(1.0, 0.0, 0.0))
    found.pop("_report")
    for name, entry in found.items():
        centroid = np.asarray(entry["centroid_m"])
        normal = np.asarray(entry["normal"])
        outward = centroid - np.array([0.5, 0.5, 0.5])
        assert float(normal @ outward) > 0, name
