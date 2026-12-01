"""O portão que toda variação atravessa antes de virar um projeto do dataset: a nuvem, a malha e o que o solver diria.

Um campo só é referência se a geometria que o produziu for um corpo. O pipeline conferia isso em parte — a forma dos
vetores em :func:`~pinneapple_neural.lpm_pipeline.build`, o domínio em :meth:`FieldFamily.validate` —, mas nada olhava
para a geometria *gerada*: uma nuvem com a extensão de um milímetro num corpo declarado em metros, uma malha com
triângulo de área zero, o casco de um solver que gira com um elemento invertido. Tudo isso passava adiante e aparecia
como erro de modelo depois. Este módulo é essa etapa, e ela roda para **cada** variação, não para uma amostra.

Três camadas, na ordem em que o problema apareceria:

* **a nuvem** — o que todas as famílias têm: pontos finitos, com a extensão coerente com o ``characteristic_length_m``
  (um corpo com um milionésimo do comprimento declarado é um erro de unidade, não um corpo pequeno), e que não
  colapsaram num ponto;
* **a malha** — quando a família escreve a geometria (``geometry_mesh``): triângulo de área zero, aresta não-manifold,
  orientação inconsistente, autointersecção. Superfície aberta **não** é defeito aqui: metade das malhas do catálogo é
  um retalho do corpo (a pá de um rotor, a parede de um cotovelo) e é assim de propósito — o que se recusa é a malha
  que não é uma superfície;
* **a malha do solver** — quando a família declara :meth:`FieldFamily.mesh_quality`: o ``checkMesh`` do OpenFOAM, os
  jacobianos do CalculiX. É a camada que pega o que só o preprocessador sabe.

Duas severidades, e a diferença importa. **Razão** é o que faz o campo não significar nada, e recusa a variação: um
ponto não finito, uma unidade trocada, um triângulo de área zero, um elemento invertido. **Nota** é o que piora o
projeto sem invalidá-lo, e vai medida para o manifesto sem recusar nada: pontos repetidos na costura de uma grade
polar, um eixo em que a nuvem não se estende (uma família cujo campo vive numa linha declara ``dim = 2`` e devolve uma
curva, o que é legítimo), normais nulas numa família que não tem superfície. Banir uma família inteira por uma
propriedade que ela declara em todos os projetos seria fechar o catálogo, não melhorá-lo — e esconder a medida seria
pior que o defeito.

A recusa é um :class:`GeometryRejected`, que a etapa do dataset já grava em ``failed`` com a razão e o nome do portão:
uma variação recusada aparece no manifesto e não desaparece do estudo.
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["DESIGN_GATE_SCHEMA", "GeometryRejected", "check_cloud", "check_design", "check_surface", "require"]

#: o que vai no manifesto ao lado dos projetos, para um dataset antigo e um novo não se confundirem
DESIGN_GATE_SCHEMA = "pinneapple.lpm.design_gate/1"

#: a extensão da nuvem tem de ser uma fração plausível do comprimento que a família declara. Fora desta faixa o que há é
#: milímetro lido como metro (ou o contrário), e o campo que sai disso é aritmética, não física
MIN_EXTENT_RATIO, MAX_EXTENT_RATIO = 1.0e-5, 1.0e4
#: um corpo cujo eixo maior é dez mil vezes o menor já é uma linha; acima disso o raio de vizinhança não é isotrópico
#: nela e a medida vira nota (a fatia do SPE10, 758 m por 14,5 m, tem razão 52 e passa longe)
MAX_ASPECT = 1.0e4


class GeometryRejected(ValueError):
    """A variação não é um corpo que a referência possa resolver. A mensagem é a razão, e vai para o manifesto."""


def _round(value: float, digits: int = 6) -> float:
    return float(f"{float(value):.{digits}g}")


def _neighbour_spacing(points: np.ndarray, cap: int = 1200) -> tuple[float, float]:
    """Menor e mediano espaçamento ao vizinho mais próximo, numa amostra e em blocos.

    Em blocos porque a nuvem maior do catálogo tem milhares de pontos e a matriz completa de distâncias seria centenas
    de megabytes para responder uma pergunta de duas linhas.
    """
    sample = points if len(points) <= cap else points[np.linspace(0, len(points) - 1, cap).astype(int)]
    nearest = np.empty(len(sample))
    for start in range(0, len(sample), 300):
        block = sample[start: start + 300]
        distance = np.linalg.norm(block[:, None, :] - sample[None, :, :], axis=2)
        distance[np.arange(len(block)), np.arange(start, start + len(block))] = np.inf
        nearest[start: start + len(block)] = distance.min(axis=1)
    return float(nearest.min()), float(np.median(nearest))


def check_cloud(points: np.ndarray, normals: np.ndarray, *, dim: int,
                length: float) -> tuple[list[str], list[str], dict[str, Any]]:
    """A nuvem de superfície é um corpo? Devolve ``(razões, notas, medidas)``."""
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    if points.ndim != 2 or points.shape[1] != dim:
        return [f"a nuvem tem forma {points.shape}, não (P, {dim})"], [], {"n_points": int(points.size)}
    if len(points) < dim + 2:
        return [f"a nuvem tem {len(points)} pontos: não há superfície para amostrar"], [], {"n_points": len(points)}
    if normals.shape != points.shape:
        return [f"as normais têm forma {normals.shape}, não {points.shape}"], [], {"n_points": len(points)}
    if not (np.all(np.isfinite(points)) and np.all(np.isfinite(normals))):
        return ["a nuvem ou as normais têm valor não finito"], [], {"n_points": len(points)}

    reasons: list[str] = []
    notes: list[str] = []
    extent = np.ptp(points, axis=0)                          # (dim,) em metros
    metrics: dict[str, Any] = {"n_points": int(len(points)), "extent_m": [_round(v) for v in extent]}
    if extent.max() <= 0.0:
        return ["todos os pontos coincidem: a nuvem não é uma geometria"], notes, metrics

    flat = [axis for axis, value in enumerate(extent) if value <= 1e-12 * extent.max()]
    if flat:
        # uma família cujo campo vive sobre uma linha — a interface de contato, a parede de um canal — declara
        # ``dim = 2`` e devolve uma curva. É legítimo, e o modelo recebe a curva como ela é
        notes.append(f"curva: a nuvem não se estende no(s) eixo(s) {flat} e é uma curva dentro do plano declarado")

    ratio = extent.max() / max(extent[extent > 0].min(), 1e-300)
    metrics["aspect"] = _round(ratio)
    if ratio > MAX_ASPECT:
        notes.append(f"aspecto: a nuvem é {ratio:.3g} vezes mais comprida que larga (limiar {MAX_ASPECT:.0e}), e o "
                     f"raio de vizinhança deixa de ser isotrópico")

    dimensionless = extent.max() / max(float(length), 1e-300)
    metrics["extent_over_length"] = _round(dimensionless)
    if not MIN_EXTENT_RATIO <= dimensionless <= MAX_EXTENT_RATIO:
        reasons.append(f"unidade: a nuvem mede {dimensionless:.3g} do comprimento característico declarado "
                       f"({length:g} m), então os pontos e o comprimento não estão na mesma unidade")

    centred = points - points.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    metrics["rank"] = int((singular > 1e-9 * singular[0]).sum()) if singular[0] > 0 else 0

    smallest, median = _neighbour_spacing(points)
    metrics["spacing_ratio"] = _round(smallest / median if median > 0 else 0.0)
    if smallest <= 0.0:
        duplicated = int(len(points) - len(np.unique(np.round(points, 12), axis=0)))
        notes.append(f"repetidos: {duplicated} ponto(s) no mesmo lugar, e a distância ao vizinho é zero na costura")
    elif median > 0 and smallest < 1e-3 * median:
        notes.append(f"espaçamento: o par mais próximo está {smallest / median:.3g} do espaçamento mediano")

    unit = np.linalg.norm(normals, axis=1)
    deviation = float(np.max(np.abs(unit - 1.0)))
    metrics["normal_error"] = _round(deviation, 3)
    if deviation > 1e-3:
        detail = ("elas são nulas, e a superfície não orienta nenhuma feature" if unit.max() == 0
                  else "a ponderação por normal fica descalibrada")
        notes.append(f"normais: não são unitárias (erro {deviation:.3g}), e {detail}")
    return reasons, notes, metrics


def check_surface(vertices: np.ndarray, faces: np.ndarray) -> tuple[list[str], list[str], dict[str, Any]]:
    """A malha é uma superfície? Triângulo degenerado, aresta não-manifold, orientação, autointersecção.

    Uma malha **aberta** passa, com nota: as famílias do catálogo desenham retalhos do corpo, e um retalho tem borda. O
    que não passa é a malha que deixou de ser superfície — o triângulo de área zero que sobrou de uma solda, a aresta
    que três faces compartilham.

    Duas coisas que parecem defeito e são só o desenho, e por isso são **nota** e não recusa: uma **face virada para
    dentro** (o render ilumina errado, o campo não muda — e o `pp_bracket3d`, que monta duas caixas, tem 36 arestas
    assim) e **autointersecção de faces coincidentes**, que é o que uma montagem soldada de blocos tem por construção:
    o `pp_fin3d` solda oito aletas numa base e as faces de contato caem uma sobre a outra. As duas vão medidas, com o
    número de pares que são coincidência e o número que atravessa de verdade.
    """
    from pinneapple_data.cae.model import CellBlock, Mesh
    from pinneapple_data.cae.quality import surface_checks
    from pinneapple_design.geometry.morph.validity import self_intersections

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        return [f"os vértices têm forma {vertices.shape}, não (V, 3)"], [], {}
    if faces.ndim != 2 or faces.shape[1] != 3:
        return [f"as faces têm forma {faces.shape}, não (F, 3)"], [], {}
    if not np.all(np.isfinite(vertices)):
        return ["a malha tem vértice não finito"], [], {"vertices": int(len(vertices))}
    if len(faces) == 0:
        return ["a malha não tem faces"], [], {"vertices": int(len(vertices))}
    if faces.min() < 0 or faces.max() >= len(vertices):
        return [f"a malha tem índice de face fora de [0, {len(vertices)}): ela aponta para vértice que não existe"], \
               [], {"vertices": int(len(vertices)), "faces": int(len(faces))}

    checks = surface_checks(Mesh(points=vertices, blocks=[CellBlock("triangle", faces)]))
    crossing, coincident = _mate(vertices, faces, self_intersections(vertices, faces)["keys"])
    metrics: dict[str, Any] = {"vertices": int(len(vertices)), "faces": int(checks.get("faces") or len(faces)),
                               "shells": int(checks.get("shells") or 0),
                               "open_edges": int(checks.get("open_edges") or 0),
                               "watertight": bool(checks.get("watertight")),
                               "intersections": int(crossing + coincident),
                               "coincident_pairs": int(coincident), "crossing_pairs": int(crossing)}
    reasons: list[str] = []
    notes: list[str] = []
    if checks.get("degenerate_faces"):
        reasons.append(f"{int(checks['degenerate_faces'])} triângulo(s) de área zero: a malha não é uma superfície "
                       f"naquele ponto")
    if checks.get("nonmanifold_edges"):
        reasons.append(f"{int(checks['nonmanifold_edges'])} aresta(s) não-manifold: mais de duas faces na mesma aresta")
    if checks.get("inconsistent_orientation_edges"):
        notes.append(f"orientação: {int(checks['inconsistent_orientation_edges'])} aresta(s) com uma face virada para "
                     f"dentro — o render ilumina errado ali")
    if crossing or coincident:
        notes.append(f"interseção: {int(crossing + coincident)} par(es) de faces se tocam, {int(coincident)} deles "
                     f"coincidentes (montagem soldada) e {int(crossing)} atravessando de verdade")
    if not checks.get("watertight"):
        notes.append(f"aberta: superfície com {int(checks.get('open_edges') or 0)} arestas de borda, um retalho "
                     f"do corpo como as outras malhas do catálogo")
    return reasons, notes, metrics


def _mate(vertices: np.ndarray, faces: np.ndarray, keys: np.ndarray,
          tolerance: float = 1.0) -> tuple[int, int]:
    """How many of the intersecting face pairs are **coincident** faces (a welded assembly) and how many cross.

    A body built by welding boxes — eight fins on a base plate, twelve tubes through two tube sheets — has faces that
    fall exactly on top of each other, and the intersection test reports them. Two faces whose centres are closer than
    the sum of their half-diagonals are in the same place; those pairs are the assembly, not a fold.
    """
    if not len(keys):
        return 0, 0
    face_a, face_b = keys // len(faces), keys % len(faces)
    triangles = np.asarray(vertices, dtype=float)[np.asarray(faces, dtype=np.int64)]
    centroids = triangles.mean(axis=1)
    diagonals = np.linalg.norm(triangles.max(axis=1) - triangles.min(axis=1), axis=1)
    gap = np.linalg.norm(centroids[face_a] - centroids[face_b], axis=1)
    coincident = int(np.sum(gap <= 0.5 * tolerance * (diagonals[face_a] + diagonals[face_b])))
    return int(len(keys)) - coincident, coincident


def check_design(family: Any, spec: Any, points: np.ndarray, normals: np.ndarray) -> dict[str, Any]:
    """As três camadas sobre uma variação gerada: a nuvem, a malha da família e a malha que o solver montou."""
    from ..lpm_pipeline import (
        FieldFamily,  # importado aqui: o pipeline importa esta etapa, e o ciclo seria de módulo
    )

    reasons, notes, cloud = check_cloud(points, normals, dim=family.dim,
                                        length=float(family.characteristic_length_m))
    report: dict[str, Any] = {"ok": False, "reasons": reasons, "notes": notes, "metrics": {"cloud": cloud}}
    if reasons:
        return report
    # só a família que **escreve** a malha é conferida: a que herda o gancho devolveria None, e chamá-lo por projeto
    # custaria o que custa construir a malha para depois descartá-la
    if type(family).geometry_mesh is not FieldFamily.geometry_mesh:
        mesh = family.geometry_mesh(spec)
        if mesh is not None:
            mesh_reasons, mesh_notes, mesh_metrics = check_surface(*mesh)
            report["metrics"]["surface"] = mesh_metrics
            reasons.extend(mesh_reasons)
            notes.extend(mesh_notes)
    quality = getattr(family, "mesh_quality", None)
    if callable(quality):
        verdict = quality(spec) or {}
        report["metrics"]["solver"] = verdict.get("metrics") or {}
        reasons.extend(verdict.get("reasons") or [])
        if verdict.get("ok") is False and not verdict.get("reasons"):
            reasons.append("a malha do solver não passou no próprio portão dele, sem razão declarada")
    report["ok"] = not reasons
    report["reasons"] = reasons
    report["notes"] = notes
    return report


def require(family: Any, spec: Any, points: np.ndarray, normals: np.ndarray) -> dict[str, Any]:
    """O mesmo que :func:`check_design`, mas levanta :class:`GeometryRejected` — é o que a etapa do dataset chama."""
    report = check_design(family, spec, points, normals)
    if not report["ok"]:
        label = getattr(spec, "label", "") or getattr(family, "name", "design")
        raise GeometryRejected(f"{label}: " + "; ".join(report["reasons"]))
    return report
