"""O conjunto de regressão da geometria: corpos que existem e corpos que não, para a campanha não regredir em silêncio.

Um portão só vale se alguém já o viu recusar. Este módulo guarda um conjunto pequeno — oito válidos, sete inválidos —
com o veredito **esperado de cada um escrito ao lado**, de modo que a suíte de teste não pergunta "o portão rodou?",
pergunta "o portão recusou o que tinha de recusar?". Se um dia a detecção de superfície aberta parar de funcionar, o
teste falha no corpo que tem um buraco, e não numa média.

Os inválidos são os erros que **realmente** aparecem num arquivo de cliente:

``aberta``
    falta uma face — o STL exportado com uma tampa a menos, que o gmsh aceita e produz um volume aberto;
``não-manifold``
    a mesma face duas vezes — a exportação que duplicou um painel, e a aresta passa a ter três faces;
``degenerada``
    um triângulo com dois vértices colapsados — a solda de tolerância agressiva;
``invertida``
    todas as faces para dentro — a malha está certa e o domínio é o complemento do corpo;
``escala``
    o corpo em milímetros declarado em metros (ou o contrário) — a geometria mede 1e-5 do comprimento declarado;
``interseção``
    duas peças que se atravessam — a montagem soldada com sobreposição, que o CAD não acusa e o solver não pergunta;
``parâmetro fora do limite``
    raio negativo, furo maior que a placa — o erro que o construtor paramétrico tem de levantar na hora.

``python -m pinneapple_neural.lpm_case.regression`` imprime a tabela medida nesta máquina, que é o que vai para o
documento da campanha.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import cad
from .case import EdgeMesh, GeometryRejected, MeshSpec, SurfaceMesh

__all__ = ["CORPUS", "CorpusItem", "audit", "corpus", "main"]

#: quanto a extensão da geometria pode divergir do comprimento característico declarado antes de ser erro de unidade
MIN_SIZE_RATIO, MAX_SIZE_RATIO = 1.0e-4, 1.0e4


@dataclass(frozen=True)
class CorpusItem:
    """Um corpo do conjunto: como construí-lo e o que o portão tem de dizer dele."""

    name: str
    kind: str                 # "valid" | "invalid"
    expect: str               # "ok", "raise" ou "reason:<trecho esperado na razão>"
    build: Callable[[], Any]
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "expect": self.expect, "note": self.note}


# ----------------------------------------------------------------------------------------- os construtores
def _box() -> SurfaceMesh:
    return cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4), n=3)


def _open_box() -> SurfaceMesh:
    """A caixa sem a tampa de ``z_max``: oito triângulos a menos e uma borda aberta."""
    box = _box()
    keep = np.asarray([name != "z_max" for name in box.face_names])
    return SurfaceMesh(box.vertices, box.triangles[keep], tuple(n for n, k in zip(box.face_names, keep, strict=True) if k),
                       source="test:open_box")


def _nonmanifold_box() -> SurfaceMesh:
    """A caixa com uma face duplicada: a aresta dela passa a ter três faces."""
    box = _box()
    duplicate = box.triangles[:1]
    return SurfaceMesh(box.vertices, np.vstack([box.triangles, duplicate]),
                       tuple(box.face_names) + ("x_min",), source="test:nonmanifold_box")


def _degenerate_box() -> SurfaceMesh:
    """A caixa mais um triângulo com dois vértices iguais: área zero, e a superfície deixa de ser superfície ali."""
    box = _box()
    return SurfaceMesh(box.vertices, np.vstack([box.triangles, np.array([[0, 0, 1]])]),
                       tuple(box.face_names) + ("x_min",), source="test:degenerate_box")


def _inverted_box() -> SurfaceMesh:
    """A caixa toda com as faces viradas: volume negativo, domínio complementar."""
    box = _box()
    return SurfaceMesh(box.vertices, box.triangles[:, ::-1], box.face_names, source="test:inverted_box")


def _millimetre_box() -> SurfaceMesh:
    """Um corpo de 1 mm declarado como se fosse de 1 m: o erro de unidade que passa em toda conferência de forma."""
    box = _box()
    return SurfaceMesh(box.vertices * 1e-3, box.triangles, box.face_names, source="test:millimetre_box")


def _crossing_boxes() -> SurfaceMesh:
    """Duas caixas que se atravessam, soldadas numa malha só: a montagem com sobreposição."""
    one = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4), n=2)
    two = cad.box_surface((0.5, 0.2, 0.1), (1.4, 0.9, 0.7), n=2)
    vertices = np.vstack([one.vertices, two.vertices])
    triangles = np.vstack([one.triangles, two.triangles + len(one.vertices)])
    names = tuple(one.face_names) + tuple(two.face_names)
    return SurfaceMesh(vertices, triangles, names, source="test:crossing_boxes")


def _two_shells() -> SurfaceMesh:
    """Dois corpos separados numa malha só: dois componentes, e a malha é uma partição de dois domínios."""
    one = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4), n=2)
    two = cad.box_surface((1.5, 0.0, 0.0), (2.5, 0.6, 0.4), n=2)
    vertices = np.vstack([one.vertices, two.vertices])
    triangles = np.vstack([one.triangles, two.triangles + len(one.vertices)])
    names = tuple(one.face_names) + tuple("b_" + n for n in two.face_names)
    return SurfaceMesh(vertices, triangles, names, source="test:two_shells")


def _bad_cylinder() -> SurfaceMesh:
    return cad.cylinder_surface(-0.5, 1.0, segments=16, stacks=2)


def _bad_plate() -> EdgeMesh:
    return cad.plate_with_hole_surface(1.0, 0.6, 0.8, segments=24)


def corpus() -> list[CorpusItem]:
    """O conjunto inteiro, do válido ao impossível, com o veredito esperado escrito ao lado."""
    return [
        CorpusItem("caixa", "valid", "ok", _box, "o corpo de referência de toda a campanha"),
        CorpusItem("cilindro", "valid", "ok", lambda: cad.cylinder_surface(0.3, 1.0, segments=24, stacks=2)),
        CorpusItem("esfera", "valid", "ok", lambda: cad.sphere_surface(0.5, segments=20, rings=10)),
        CorpusItem("retangulo_2d", "valid", "ok", lambda: cad.rectangle_surface((0.0, 0.0), (1.0, 0.5))),
        CorpusItem("placa_com_furo_2d", "valid", "ok", lambda: cad.plate_with_hole_surface(1.0, 0.6, 0.12)),
        CorpusItem("aerofolio_2d", "valid", "ok", lambda: cad.airfoil_surface(1.0, 12.0, 2.0, 0.4, points=41)),
        CorpusItem("extrusao", "valid", "ok",
                   lambda: cad.extrude_surface(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]), 0.4)),
        CorpusItem("aberta", "invalid", "reason:aberta", _open_box, "a caixa sem a tampa"),
        CorpusItem("nao_manifold", "invalid", "reason:não-manifold", _nonmanifold_box, "a face duplicada"),
        CorpusItem("degenerada", "invalid", "reason:área zero", _degenerate_box, "o triângulo colapsado"),
        CorpusItem("invertida", "invalid", "reason:apontam para dentro", _inverted_box, "faces para dentro"),
        CorpusItem("escala", "invalid", "reason:escala", _millimetre_box, "milímetro declarado como metro"),
        CorpusItem("intersecao", "invalid", "reason:interseção", _crossing_boxes, "montagem com sobreposição"),
        CorpusItem("duas_cascas", "invalid", "note:cascas", _two_shells, "dois componentes numa malha só"),
        CorpusItem("raio_negativo", "invalid", "raise", _bad_cylinder, "limite paramétrico do construtor"),
        CorpusItem("furo_maior_que_a_placa", "invalid", "raise", _bad_plate, "limite paramétrico do construtor"),
    ]


CORPUS = corpus()


# --------------------------------------------------------------------------------------------------- a auditoria
def audit(items: list[CorpusItem] | None = None) -> list[dict[str, Any]]:
    """Roda o conjunto e devolve o que cada portão disse — com ``matches`` dizendo se ele disse o esperado."""
    out = []
    for item in items or CORPUS:
        record: dict[str, Any] = item.as_dict()
        reasons: list[str] = []
        notes: list[str] = []
        checks: dict[str, Any] = {}
        try:
            geometry = item.build()
        except (ValueError, GeometryRejected) as exc:
            record.update(verdict="raised", reasons=[f"{type(exc).__name__}: {exc}"], checks={},
                          matches=item.expect == "raise")
            out.append(record)
            continue
        checks = _geometry_checks(geometry)
        reasons.extend(checks.pop("reasons", []))
        notes.extend(checks.pop("notes", []))
        case_reasons = _case_reasons(geometry)
        reasons.extend(case_reasons)
        record.update(verdict="rejected" if reasons else "ok", reasons=reasons, notes=notes, checks=checks)
        record["matches"] = _matches(item, record)
        out.append(record)
    return out


def _matches(item: CorpusItem, record: dict[str, Any]) -> bool:
    if item.expect == "ok":
        return record["verdict"] == "ok"
    if item.expect == "raise":
        return record["verdict"] == "raised"
    if item.expect.startswith("reason:"):
        needle = item.expect.split(":", 1)[1]
        return record["verdict"] == "rejected" and any(needle.lower() in reason.lower() for reason in record["reasons"])
    if item.expect.startswith("note:"):
        needle = item.expect.split(":", 1)[1]
        return any(needle.lower() in note.lower() for note in record.get("notes") or [])
    return False


def _geometry_checks(geometry: SurfaceMesh | EdgeMesh) -> dict[str, Any]:
    """As medidas do portão de geometria, uma por defeito do conjunto."""
    reasons: list[str] = []
    notes: list[str] = []
    checks: dict[str, Any] = {"kind": type(geometry).__name__, "dim": int(geometry.dim),
                              "extent_m": [round(float(v), 12) for v in np.ptp(geometry.vertices, axis=0)]}
    if isinstance(geometry, SurfaceMesh):
        stats = geometry.edge_statistics()
        checks.update({"watertight": stats["watertight"], "boundary_edges": stats["boundary_edges"],
                       "nonmanifold_edges": stats["nonmanifold_edges"], "shells": stats["shells"],
                       "degenerate_faces": geometry.degenerate_faces(),
                       "signed_volume": round(float(geometry.signed_volume()), 12),
                       "intersections": _intersections(geometry)})
        if not stats["watertight"]:
            reasons.append(f"superfície aberta: {stats['boundary_edges']} aresta(s) de borda — o corpo tem um buraco")
        if stats["nonmanifold_edges"]:
            reasons.append(f"{stats['nonmanifold_edges']} aresta(s) não-manifold: mais de duas faces na mesma aresta")
        if checks["degenerate_faces"]:
            reasons.append(f"{checks['degenerate_faces']} triângulo(s) de área zero")
        if stats["watertight"] and checks["signed_volume"] <= 0:
            reasons.append(f"as faces apontam para dentro (volume {checks['signed_volume']:.3g} m3)")
        if checks["intersections"]:
            reasons.append(f"interseção: {checks['intersections']} par(es) de faces se atravessam")
        if stats["shells"] > 1:
            notes.append(f"cascas: o corpo tem {stats['shells']} componentes separados")
    else:
        stats = geometry.edge_statistics()
        checks.update({"closed": stats["closed"], "open_ends": stats["open_ends"], "loops": stats["closed_loops"]})
        if not stats["closed"]:
            reasons.append(f"contorno aberto: {stats['open_ends']} ponta(s) solta(s)")
        if stats["closed_loops"] > 1:
            notes.append(f"contorno com {stats['closed_loops']} laços: o externo e os furos")
    checks["reasons"] = reasons
    checks["notes"] = notes
    return checks


def _case_reasons(geometry: SurfaceMesh | EdgeMesh) -> list[str]:
    """O que o caso diz da geometria: escala declarada, volume, malha — e o que o ``validate`` recusa."""
    surfaces = {name: ("wall", cad.default_bc("wall", speed_m_s=1.0, pressure_pa=0.0)) for name in geometry.names()}
    span = float(np.ptp(geometry.vertices, axis=0).max())
    try:
        case = cad.case_from_geometry(geometry, name="corpus", surfaces=surfaces, material="water",
                                      mesh=MeshSpec(h_m=max(span / 20.0, 1e-9)),
                                      characteristic_length_m=1.0)
    except (GeometryRejected, ValueError) as exc:
        return [str(exc)]
    return case.validate()


def _intersections(geometry: SurfaceMesh) -> int:
    """Pares de faces que se atravessam, pela mesma rotina que o portão de morfologia usa."""
    try:
        from pinneapple_design.geometry.morph.validity import self_intersections
    except Exception:                                            # pragma: no cover - ambiente sem a rotina
        return 0
    if len(geometry.triangles) > 4000:                           # o teste é quadrático: num corpo grande, não aqui
        return 0
    return int(self_intersections(geometry.vertices, geometry.triangles)["intersections"])


def main(argv: list[str] | None = None) -> int:
    """Imprime a tabela do conjunto e devolve 1 se algum corpo não deu o veredito esperado."""
    del argv
    rows = audit()
    print(f"{'corpo':<26}{'tipo':<9}{'veredito':<10}{'esperado':<28}ok")
    failures = 0
    for row in rows:
        mark = "sim" if row["matches"] else "NÃO"
        failures += 0 if row["matches"] else 1
        print(f"{row['name']:<26}{row['kind']:<9}{row['verdict']:<10}{row['expect']:<28}{mark}")
        if not row["matches"]:
            print(f"    razões: {row['reasons']}")
    print(json.dumps({"corpus": len(rows), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
