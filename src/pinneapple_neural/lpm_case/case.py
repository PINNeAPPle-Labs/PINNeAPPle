"""O vocabulário do caso: a superfície com nomes, os componentes, os materiais, as condições de contorno e o caso.

Três coisas que este módulo padroniza, e por quê:

**As superfícies têm nome, e o nome é do caso, não do solver.** Um cliente diz "a entrada é esta face"; o OpenFOAM
chama isso ``inlet`` num ``blockMeshDict``, o CalculiX num ``*NSET``, o FEniCS numa ``MeshFunction``. Guardar
"face 4171 é a entrada" em cada escritor é como o mesmo corpo vira três casos diferentes. Aqui a superfície é
``(nome, tipo, condição de contorno)`` e os escritores só traduzem.

**O componente é a peça, e o material é dele.** Uma montagem soldada — duas chapas, um tubo através de uma placa — é
uma malha com vários componentes; cada componente tem um material. Sem isso, um caso com aço e alumínio é um caso com
"o material", e a temperatura na interface sai da média de duas coisas que não se misturam.

**A condição de contorno é conferida contra o tipo da superfície.** Uma vazão prescrita numa parede não é um erro de
digitação que o solver pega: é um caso que roda e produz um campo plausível e errado. A tabela :data:`BC_KINDS` diz
qual valor cada condição exige, e qual tipo de superfície a aceita.

O que o caso **não** faz é resolver: ele é o contrato que o solver (e o gerador de malha, e o amostrador) recebe. O
identificador :meth:`CaseDefinition.case_id` é de conteúdo — geometria, malha, contorno, operação — e não do nome, de
modo que dois pedidos do mesmo caso são o mesmo caso, e a campanha pode usar isso como chave de cache e como defesa
contra duplicata.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BC_KINDS",
    "CASE_SCHEMA",
    "MATERIAL_PROPERTIES",
    "SURFACE_KINDS",
    "BoundaryCondition",
    "CaseDefinition",
    "Component",
    "EdgeMesh",
    "GeometryRejected",
    "Material",
    "MeshSpec",
    "Surface",
    "SurfaceMesh",
    "identify",
    "identify_edges",
    "identify_surfaces",
    "surface_kinds_for",
]

#: a versão do formato: um caso gravado por uma campanha antiga não se confunde com um caso novo
CASE_SCHEMA = "pinneapple.lpm.case/2"

#: os tipos de superfície que o caso reconhece. ``wall`` é o padrão de tudo o que não é fronteira do domínio;
#: ``interface`` é a face entre dois componentes (a solda, o contato); ``axis`` é a linha de simetria de um eixo 2-D
SURFACE_KINDS = ("wall", "inlet", "outlet", "symmetry", "interface", "periodic", "axis", "farfield")

#: condição de contorno -> (valores obrigatórios, tipos de superfície que a aceitam, o que ela significa)
BC_KINDS: dict[str, dict[str, Any]] = {
    "wall_no_slip": {"values": (), "surfaces": ("wall", "farfield"),
                     "note": "parede impermeável e sem escorregamento"},
    "slip": {"values": (), "surfaces": ("wall", "symmetry", "farfield"),
             "note": "parede impermeável com escorregamento livre"},
    "moving_wall": {"values": ("speed_m_s",), "surfaces": ("wall",),
                    "note": "parede que se move tangencialmente, na direção da própria face"},
    "velocity_inlet": {"values": ("speed_m_s",), "surfaces": ("inlet",),
                       "note": "velocidade prescrita, entrando pela normal da face"},
    "mass_flow_inlet": {"values": ("mass_flow_kg_s",), "surfaces": ("inlet",),
                        "note": "vazão mássica prescrita (incompressível: dividida pela densidade e pela área)"},
    "pressure_inlet": {"values": ("pressure_pa",), "surfaces": ("inlet",),
                       "note": "pressão total prescrita na entrada"},
    "pressure_outlet": {"values": ("pressure_pa",), "surfaces": ("outlet",),
                        "note": "pressão estática prescrita na saída"},
    "outflow": {"values": (), "surfaces": ("outlet",), "note": "saída desenvolvida: gradiente nulo"},
    "symmetry": {"values": (), "surfaces": ("symmetry",), "note": "plano de simetria"},
    "axis": {"values": (), "surfaces": ("axis",), "note": "eixo de simetria de um caso 2-D axissimétrico"},
    "periodic": {"values": (), "surfaces": ("periodic",), "note": "par periódico com a superfície declarada"},
    "fixed_temperature": {"values": ("temperature_k",), "surfaces": ("wall", "inlet", "outlet", "interface"),
                          "note": "temperatura prescrita"},
    "heat_flux": {"values": ("heat_flux_w_m2",), "surfaces": ("wall", "interface"),
                  "note": "fluxo de calor prescrito, positivo para dentro do domínio"},
    "convection": {"values": ("h_w_m2k", "temperature_k"), "surfaces": ("wall", "farfield"),
                   "note": "Robin: troca com um ambiente a ``temperature_k`` por ``h_w_m2k``"},
    "adiabatic": {"values": (), "surfaces": ("wall", "symmetry"), "note": "fluxo de calor nulo"},
    "fixed_displacement": {"values": ("displacement_m",), "surfaces": ("wall", "inlet", "outlet"),
                           "note": "deslocamento prescrito (apoio)"},
    "fixed_support": {"values": (), "surfaces": ("wall", "inlet", "outlet"), "note": "engaste"},
    "traction": {"values": ("traction_pa",), "surfaces": ("wall", "outlet", "farfield"),
                 "note": "tração prescrita, na direção da normal da face"},
    "interface": {"values": (), "surfaces": ("interface",), "note": "continuidade entre dois componentes"},
}

#: propriedades de material que o caso reconhece, com unidade, faixa física e o que significa. Uma propriedade fora da
#: faixa não é um material exótico: é um erro de unidade (o módulo de elasticidade em MPa em vez de Pa, a viscosidade
#: em cP em vez de Pa·s) que o solver aceita e devolve como número
MATERIAL_PROPERTIES: dict[str, dict[str, Any]] = {
    "density_kg_m3": {"unit": "kg/m3", "range": (1e-3, 3e4), "note": "massa específica"},
    "dynamic_viscosity_pa_s": {"unit": "Pa.s", "range": (1e-9, 1e3), "note": "viscosidade dinâmica"},
    "kinematic_viscosity_m2_s": {"unit": "m2/s", "range": (1e-9, 1e2), "note": "viscosidade cinemática"},
    "thermal_conductivity_w_mk": {"unit": "W/(m.K)", "range": (1e-4, 5e3), "note": "condutividade térmica"},
    "specific_heat_j_kgk": {"unit": "J/(kg.K)", "range": (1.0, 2e4), "note": "calor específico"},
    "youngs_modulus_pa": {"unit": "Pa", "range": (1e3, 1e13), "note": "módulo de elasticidade"},
    "poisson_ratio": {"unit": "-", "range": (-1.0, 0.5), "note": "coeficiente de Poisson"},
    "thermal_expansion_1_k": {"unit": "1/K", "range": (0.0, 1e-2), "note": "dilatação térmica linear"},
    "yield_stress_pa": {"unit": "Pa", "range": (1e3, 1e11), "note": "tensão de escoamento"},
    "electrical_conductivity_s_m": {"unit": "S/m", "range": (1e-6, 1e8), "note": "condutividade elétrica"},
    "relative_permittivity": {"unit": "-", "range": (1.0, 1e5), "note": "permissividade relativa"},
    "surface_tension_n_m": {"unit": "N/m", "range": (0.0, 2.0), "note": "tensão superficial"},
}


#: a extensão que uma geometria pode ter, em metros. Fora desta faixa o que há é unidade trocada, não corpo: um
#: micrometro é o menor dispositivo que se malha nesta campanha, e cem metros é o maior corpo industrial dela
MIN_EXTENT_M, MAX_EXTENT_M = 1.0e-6, 1.0e2

#: a faixa em que a extensão da geometria pode estar contra o ``characteristic_length_m`` declarado. Fora dela há erro
#: de unidade: um corpo de 1 mm vindo de um STL em milímetros e declarado em metros mede 1e-3 do comprimento, e o
#: fator 1000 é o erro que se comete — não uma peça que varia de tamanho. O portão da campanha usa 1e-5..1e4, que é
#: largo demais para pegar o milímetro; aqui o caso declara o tamanho nominal e o erro é medido contra ele
MIN_SIZE_RATIO, MAX_SIZE_RATIO = 1.0e-2, 1.0e2


class GeometryRejected(ValueError):
    """A geometria não é um corpo, ou o caso não é um caso. A mensagem é a lista de razões, uma por linha."""


# --------------------------------------------------------------------------------------------------- a superfície
@dataclass(frozen=True)
class SurfaceMesh:
    """A fronteira de um corpo: vértices em metros, triângulos e o nome da superfície de cada triângulo.

    Sempre três colunas de coordenada, mesmo em 2-D (``z = 0``): um caso 2-D é um caso cuja extensão em ``z`` é nula,
    e guardar a terceira coluna evita a pergunta "e se este 2-D for um plano inclinado?" em cada função que lê a
    geometria. As faces são triângulos mesmo quando o corpo tem quatro lados: o vértice a mais é barato, um formato a
    mais não é.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    face_names: tuple[str, ...] = ()
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "vertices", np.asarray(self.vertices, dtype=float))
        object.__setattr__(self, "triangles", np.asarray(self.triangles, dtype=np.int64))
        if self.face_names and len(self.face_names) != len(self.triangles):
            raise ValueError(f"{len(self.face_names)} face names for {len(self.triangles)} triangles")

    # ------------------------------------------------------------------------------- o que a geometria mede
    @property
    def dim(self) -> int:
        extent = np.ptp(self.vertices, axis=0) if len(self.vertices) else np.zeros(3)
        return 2 if extent.max() > 0 and extent[2] <= 1e-12 * extent.max() else 3

    def face_normals(self) -> np.ndarray:
        """A normal (não unitária, de comprimento 2·área) de cada triângulo, na ordem das faces."""
        a, b, c = (self.vertices[self.triangles[:, k]] for k in range(3))
        return np.cross(b - a, c - a)

    def areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.face_normals(), axis=1)

    def centroids(self) -> np.ndarray:
        return self.vertices[self.triangles].mean(axis=1)

    def names(self) -> list[str]:
        """Os nomes de superfície, na ordem em que aparecem pela primeira vez — determinístico."""
        if not self.face_names:
            return ["wall"]
        seen: list[str] = []
        for name in self.face_names:
            if name not in seen:
                seen.append(name)
        return seen

    def faces_of(self, name: str) -> np.ndarray:
        names = np.asarray(self.face_names if self.face_names else ("wall",) * len(self.triangles), dtype=object)
        return np.flatnonzero(names == name)

    def patch_report(self, name: str) -> dict[str, Any]:
        """Área, centroide e normal da superfície: é com isso que uma condição de contorno vira uma integral."""
        index = self.faces_of(name)
        if not len(index):
            return {"name": name, "faces": 0, "area_m2": 0.0, "centroid_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}
        normal = self.face_normals()[index].sum(axis=0)
        length = float(np.linalg.norm(normal))
        return {"name": name, "faces": int(len(index)), "area_m2": round(float(self.areas()[index].sum()), 12),
                "centroid_m": [round(float(v), 12) for v in self.centroids()[index].mean(axis=0)],
                "normal": [round(float(v), 12) for v in (normal / length if length > 0 else np.array([0, 0, 1.0]))]}

    def shells(self) -> list[np.ndarray]:
        """Os componentes ligados por vértice: uma montagem soldada tem mais de uma casca."""
        return _components(len(self.vertices), self.triangles.ravel().reshape(-1, 3))

    def patch_components(self, feature_deg: float = 35.0) -> list[np.ndarray]:
        """Superfícies contínuas do corpo: faces ligadas por aresta **e** sem quina entre si.

        A aresta sozinha não separa nada — num corpo fechado todas as faces se tocam, e o resultado seria "uma
        superfície". O que separa a lateral da tampa de um cilindro é o **ângulo** entre as faces dos dois lados da
        aresta: abaixo de ``feature_deg`` é a mesma superfície curvada, acima é quina. É a mesma regra que o CAD usa
        para chamar uma face de face, e é ela que faz a caixa dar seis superfícies e o cilindro, três.
        """
        faces = self.triangles
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        unique, edge_of_halfedge = np.unique(edges, axis=0, return_inverse=True)
        edge_of_face = edge_of_halfedge.reshape(-1, 3)
        order = np.argsort(edge_of_face.ravel(), kind="stable")
        edge_sorted = edge_of_face.ravel()[order]
        face_sorted = np.repeat(np.arange(len(faces)), 3)[order]
        starts = np.searchsorted(edge_sorted, np.arange(len(unique)), side="left")
        ends = np.searchsorted(edge_sorted, np.arange(len(unique)), side="right")
        normals = self.face_normals()
        normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        cos_feature = float(np.cos(np.radians(feature_deg)))
        links: list[np.ndarray] = []
        for start, end in zip(starts, ends, strict=True):
            sharing = face_sorted[start:end]
            if len(sharing) == 2 and float(normals[sharing[0]] @ normals[sharing[1]]) >= cos_feature:
                links.append(sharing)
        return _components(len(faces), links)

    def edge_statistics(self) -> dict[str, Any]:
        """Arestas de borda, arestas não-manifold e cascas: o que separa uma superfície de uma nuvem de triângulos."""
        edges = np.sort(self.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        return {"edges": int(len(unique)), "boundary_edges": int((counts == 1).sum()),
                "nonmanifold_edges": int((counts > 2).sum()), "shells": len(self.shells()),
                "watertight": bool(len(counts) and (counts == 2).all())}

    def signed_volume(self) -> float:
        """O volume que a casca encerra, pelo teorema da divergência — e o sinal diz para onde as faces apontam.

        Um corpo fechado com as normais para fora dá volume positivo; o mesmo corpo com as faces viradas para dentro dá
        o mesmo número com o sinal trocado. É a checagem que a nuvem de pontos não faz: a geometria pode estar certa e a
        orientação toda ao contrário, e o solver então acha que o domínio é o complemento do corpo.
        """
        a, b, c = (self.vertices[self.triangles[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def degenerate_faces(self, tolerance: float = 1e-12) -> int:
        """Triângulos de área zero (ou quase): a solda que colapsou dois vértices e deixou a face para trás."""
        areas = self.areas()
        reference = float(areas.max()) if len(areas) else 0.0
        return int((areas <= tolerance * max(reference, 1e-300)).sum())

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "dim": int(self.dim),
                "vertices": np.round(self.vertices, 12).tolist(),
                "triangles": self.triangles.tolist(), "face_names": list(self.face_names)}


@dataclass(frozen=True)
class EdgeMesh:
    """A fronteira de um domínio 2-D: segmentos com nome, e a normal que a orientação do polígono define.

    Um caso 2-D não tem superfície: tem contorno. Guardar o contorno como triângulos degenerados seria fingir uma
    casca que não existe; guardar como segmentos é o que o gerador de malha (uma curva fechada) e o escritor do solver
    (as *patches* de borda de uma malha 2-D) de fato consomem. A normal de cada segmento sai da ordem dos vértices —
    laço anti-horário para o contorno externo, horário para um furo —, que é a convenção do CAD e a do gmsh.
    """

    vertices: np.ndarray
    segments: np.ndarray
    segment_names: tuple[str, ...] = ()
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "vertices", np.asarray(self.vertices, dtype=float))
        object.__setattr__(self, "segments", np.asarray(self.segments, dtype=np.int64))
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"os vértices 2-D têm de ser (V, 3) com z = 0, não {self.vertices.shape}")
        if self.segments.ndim != 2 or self.segments.shape[1] != 2:
            raise ValueError(f"os segmentos têm de ser (S, 2), não {self.segments.shape}")
        if self.segment_names and len(self.segment_names) != len(self.segments):
            raise ValueError(f"{len(self.segment_names)} nomes para {len(self.segments)} segmentos")

    @property
    def dim(self) -> int:
        return 2

    def face_normals(self) -> np.ndarray:
        """A normal unitária de cada segmento no plano, apontando para fora do sólido pela ordem dos vértices."""
        tangent = self.vertices[self.segments[:, 1], :2] - self.vertices[self.segments[:, 0], :2]
        length = np.maximum(np.linalg.norm(tangent, axis=1), 1e-300)
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1) / length[:, None]
        return np.concatenate([normal, np.zeros((len(normal), 1))], axis=1)

    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.vertices[self.segments[:, 1]] - self.vertices[self.segments[:, 0]], axis=1)

    def centroids(self) -> np.ndarray:
        return 0.5 * (self.vertices[self.segments[:, 0]] + self.vertices[self.segments[:, 1]])

    def names(self) -> list[str]:
        if not self.segment_names:
            return ["wall"]
        seen: list[str] = []
        for name in self.segment_names:
            if name not in seen:
                seen.append(name)
        return seen

    def faces_of(self, name: str) -> np.ndarray:
        names = np.asarray(self.segment_names if self.segment_names else ("wall",) * len(self.segments), dtype=object)
        return np.flatnonzero(names == name)

    def patch_report(self, name: str) -> dict[str, Any]:
        index = self.faces_of(name)
        if not len(index):
            return {"name": name, "faces": 0, "area_m2": 0.0, "centroid_m": [0.0, 0.0, 0.0],
                    "normal": [0.0, 0.0, 1.0]}
        normal = self.face_normals()[index].sum(axis=0)
        length = float(np.linalg.norm(normal))
        return {"name": name, "faces": int(len(index)), "area_m2": round(float(self.lengths()[index].sum()), 12),
                "centroid_m": [round(float(v), 12) for v in self.centroids()[index].mean(axis=0)],
                "normal": [round(float(v), 12) for v in (normal / length if length > 0 else np.array([0, 0, 1.0]))]}

    def patch_components(self, feature_deg: float = 35.0) -> list[np.ndarray]:
        """Trechos contínuos do contorno: segmentos vizinhos sem quina entre si (a curva de um aerofólio)."""
        edge_of_vertex: dict[int, list[int]] = {}
        for index, (a, b) in enumerate(self.segments):
            edge_of_vertex.setdefault(int(a), []).append(index)
            edge_of_vertex.setdefault(int(b), []).append(index)
        normals = self.face_normals()
        cos_feature = float(np.cos(np.radians(feature_deg)))
        links: list[np.ndarray] = []
        for sharing in edge_of_vertex.values():
            if len(sharing) == 2 and float(normals[sharing[0]] @ normals[sharing[1]]) >= cos_feature:
                links.append(np.asarray(sharing))
        return _components(len(self.segments), links)

    def loops(self) -> list[np.ndarray]:
        """Os laços fechados do contorno: cada componente ligado por vértice é um laço (o furo é um laço)."""
        return _components(len(self.vertices), [np.asarray(s) for s in self.segments])

    def edge_statistics(self) -> dict[str, Any]:
        degree: dict[int, int] = {}
        for a, b in np.asarray(self.segments, dtype=int):
            degree[int(a)] = degree.get(int(a), 0) + 1
            degree[int(b)] = degree.get(int(b), 0) + 1
        ends = [v for v, d in degree.items() if d != 2]
        return {"segments": int(len(self.segments)), "vertices": int(len(self.vertices)),
                "closed_loops": len(self.loops()) if not ends else 0, "open_ends": len(ends),
                "closed": not ends}

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "dim": 2, "kind": "edges",
                "vertices": np.round(self.vertices, 12).tolist(), "segments": self.segments.tolist(),
                "segment_names": list(self.segment_names)}


# ----------------------------------------------------------------------------------------- superfície do caso
@dataclass(frozen=True)
class BoundaryCondition:
    """O que a fronteira impõe: o tipo, os valores em SI e, opcionalmente, uma nota de quem escreveu o caso."""

    kind: str
    values: dict[str, float] = field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "values": {k: float(v) for k, v in self.values.items()}, "note": self.note}


@dataclass(frozen=True)
class Surface:
    """Uma superfície nomeada do caso: o tipo e a condição de contorno que ela carrega."""

    name: str
    kind: str
    bc: BoundaryCondition
    component: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "bc": self.bc.as_dict(), "component": self.component}


@dataclass(frozen=True)
class Component:
    """Uma peça do caso: quais superfícies são dela e de que material ela é."""

    name: str
    material: str
    surfaces: tuple[str, ...] = ()
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "material": self.material, "surfaces": list(self.surfaces), "note": self.note}


@dataclass(frozen=True)
class Material:
    """Propriedades em SI. O nome é livre; as chaves não são — :data:`MATERIAL_PROPERTIES` é o vocabulário."""

    name: str
    properties: dict[str, float]
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "properties": {k: float(v) for k, v in self.properties.items()}, "note": self.note}


@dataclass(frozen=True)
class MeshSpec:
    """O que a malha tem de ser: tipo, tamanho, camadas e em quantas partições o solver vai trabalhar."""

    kind: str = "unstructured"
    h_m: float = 0.05
    growth: float = 1.2
    boundary_layer: dict[str, float] = field(default_factory=dict)
    refinements: tuple[dict[str, Any], ...] = ()
    partitions: int = 1
    solver: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "h_m": float(self.h_m), "growth": float(self.growth),
                "boundary_layer": {k: float(v) for k, v in self.boundary_layer.items()},
                "refinements": [dict(r) for r in self.refinements], "partitions": int(self.partitions),
                "solver": self.solver}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MeshSpec:
        """A especificação de volta do dicionário — o caminho de quem recebe a malha em vez do caso."""
        return cls(kind=str(payload.get("kind") or "unstructured"), h_m=float(payload.get("h_m") or 0.05),
                   growth=float(payload.get("growth") or 1.2),
                   boundary_layer={str(k): float(v) for k, v in (payload.get("boundary_layer") or {}).items()},
                   refinements=tuple(dict(item) for item in payload.get("refinements") or ()),
                   partitions=int(payload.get("partitions") or 1), solver=str(payload.get("solver") or ""))


# --------------------------------------------------------------------------------------------------- o caso
@dataclass
class CaseDefinition:
    """Um caso completo: a geometria, o que cada superfície impõe, quem é de que material, e como malhar e operar.

    Construído à mão ou por :func:`~.cad.parametric_case`, ele é o que o gerador de malha, o escritor de caso e o
    amostrador recebem. :meth:`validate` é a única porta: um caso que não passa não é malhado nem resolvido, e a
    mensagem diz qual superfície, qual material e qual número estão errados.
    """

    name: str
    geometry: SurfaceMesh | EdgeMesh
    surfaces: dict[str, Surface]
    components: dict[str, Component]
    materials: dict[str, Material]
    mesh: MeshSpec = field(default_factory=MeshSpec)
    operating: dict[str, float] = field(default_factory=dict)
    flow_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    #: o comprimento que a peça deve ter, em metros, quando quem abriu o caso sabe (a peça do cliente tem um tamanho
    #: nominal). É contra ele que o erro de unidade é medido: um corpo de 1 mm vindo de um STL em milímetros declarado
    #: em metros mede 1e-3 do comprimento, e toda conferência de **forma** passa
    characteristic_length_m: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------------------ validação, uma lista de razões
    def validate(self) -> list[str]:
        """Todas as razões pelas quais este caso não pode ser resolvido. Vazio é um caso válido."""
        reasons: list[str] = []
        geometry = self.geometry
        if geometry.vertices.ndim != 2 or geometry.vertices.shape[1] != 3:
            reasons.append(f"os vértices têm forma {geometry.vertices.shape}, não (V, 3)")
        if isinstance(geometry, SurfaceMesh):
            if geometry.triangles.ndim != 2 or geometry.triangles.shape[1] != 3:
                reasons.append(f"os triângulos têm forma {geometry.triangles.shape}, não (F, 3)")
            connectivity = geometry.triangles
        elif isinstance(geometry, EdgeMesh):
            if geometry.segments.ndim != 2 or geometry.segments.shape[1] != 2:
                reasons.append(f"os segmentos têm forma {geometry.segments.shape}, não (S, 2)")
            connectivity = geometry.segments
            stats = geometry.edge_statistics()
            if not stats["closed"]:
                reasons.append(f"contorno 2-D aberto: {stats['open_ends']} ponta(s) solta(s); o domínio não fecha")
        else:
            return [f"a geometria é {type(geometry).__name__}, não uma superfície nem um contorno 2-D"]
        if reasons:
            return reasons
        if not len(geometry.vertices) or not len(connectivity):
            return ["a geometria não tem faces: não há corpo para malhar"]
        if not np.all(np.isfinite(geometry.vertices)):
            reasons.append("a geometria tem vértice não finito")
        if connectivity.min() < 0 or connectivity.max() >= len(geometry.vertices):
            reasons.append(f"índice de face fora de [0, {len(geometry.vertices)})")
        extent = np.ptp(geometry.vertices, axis=0)
        # a escala é a primeira coisa que se erra ao importar CAD: um STL em milímetros lido como metros sai com o
        # corpo mil vezes maior, passa em toda conferência de forma e falha na física
        span = float(extent.max())
        if span > MAX_EXTENT_M:
            reasons.append(f"escala: a geometria mede {span:.3g} m no maior eixo, acima de {MAX_EXTENT_M:g} m — "
                           f"provavelmente a unidade do arquivo não foi convertida")
        elif span < MIN_EXTENT_M:
            reasons.append(f"escala: a geometria mede {span:.3g} m no maior eixo, abaixo de {MIN_EXTENT_M:g} m — "
                           f"provavelmente um fator de unidade esquecido")
        if self.characteristic_length_m > 0 and span > 0:
            ratio = span / float(self.characteristic_length_m)
            if not MIN_SIZE_RATIO <= ratio <= MAX_SIZE_RATIO:
                reasons.append(f"escala: a geometria mede {ratio:.3g} do comprimento característico declarado "
                               f"({self.characteristic_length_m:g} m): os dois não estão na mesma unidade")
        if isinstance(geometry, SurfaceMesh):
            stats = geometry.edge_statistics()
            if geometry.degenerate_faces():
                reasons.append(f"{geometry.degenerate_faces()} triângulo(s) de área zero: a superfície não é uma "
                               f"superfície naquele ponto")
            if stats["nonmanifold_edges"]:
                reasons.append(f"{stats['nonmanifold_edges']} aresta(s) não-manifold na superfície")
            if stats["watertight"] and geometry.signed_volume() <= 0.0:
                reasons.append(f"as faces apontam para dentro (volume {geometry.signed_volume():.3g} m3 < 0): o "
                               f"solver trataria o exterior como domínio")
        names = geometry.names()
        named = set(names)
        missing = [name for name in named if name not in self.surfaces]
        if missing:
            reasons.append(f"a geometria nomeia superfícies que o caso não declara: {', '.join(missing)}")
        unknown_surface = [name for name in self.surfaces if name not in named]
        if unknown_surface:
            reasons.append(f"o caso declara superfícies que a geometria não tem: {', '.join(unknown_surface)}")

        for name, surface in self.surfaces.items():
            reasons.extend(self._check_surface(name, surface))
        for name, component in self.components.items():
            if component.material not in self.materials:
                reasons.append(f"componente {name}: material {component.material!r} não está declarado")
            absent = [s for s in component.surfaces if s not in self.surfaces]
            if absent:
                reasons.append(f"componente {name}: superfícies {', '.join(absent)} não existem")
        declared = {s.component for s in self.surfaces.values() if s.component}
        orphan = sorted(declared - set(self.components))
        if orphan:
            reasons.append(f"superfícies apontam para componentes inexistentes: {', '.join(orphan)}")
        if not self.components:
            reasons.append("o caso não tem componente: não há material a atribuir")
        for name, material in self.materials.items():
            reasons.extend(self._check_material(name, material))
        reasons.extend(self._check_mesh())

        axis = np.asarray(self.flow_axis, dtype=float)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0:
            reasons.append(f"flow_axis={self.flow_axis!r} não é uma direção")
        for key, value in self.operating.items():
            if not np.isfinite(float(value)):
                reasons.append(f"operação {key}: {value!r} não é um número finito")
        return reasons

    def _check_surface(self, name: str, surface: Surface) -> list[str]:
        reasons: list[str] = []
        if surface.kind not in SURFACE_KINDS:
            reasons.append(f"{name}: tipo de superfície {surface.kind!r} não existe "
                           f"(conhecidos: {', '.join(SURFACE_KINDS)})")
            return reasons
        spec = BC_KINDS.get(surface.bc.kind)
        if spec is None:
            reasons.append(f"{name}: condição de contorno {surface.bc.kind!r} não existe "
                           f"(conhecidas: {', '.join(sorted(BC_KINDS))})")
            return reasons
        if surface.kind not in spec["surfaces"]:
            reasons.append(f"{name}: {surface.bc.kind} não se aplica a uma superfície {surface.kind} "
                           f"(vale para {', '.join(spec['surfaces'])})")
        missing = [k for k in spec["values"] if k not in surface.bc.values]
        if missing:
            reasons.append(f"{name}: {surface.bc.kind} exige {', '.join(missing)}")
        extra = [k for k in surface.bc.values if k not in spec["values"]]
        if extra:
            reasons.append(f"{name}: {surface.bc.kind} não recebe {', '.join(extra)}")
        for key, value in surface.bc.values.items():
            if not np.isfinite(float(value)):
                reasons.append(f"{name}: {key} = {value!r} não é um número finito")
        if surface.bc.kind == "heat_flux" and float(surface.bc.values.get("heat_flux_w_m2", 0)) == 0.0:
            reasons.append(f"{name}: heat_flux nulo é adiabática — declare adiabatic, ou o caso não diz o que quer")
        return reasons

    def _check_material(self, name: str, material: Material) -> list[str]:
        reasons: list[str] = []
        if not material.properties:
            reasons.append(f"material {name}: nenhuma propriedade declarada")
        for key, value in material.properties.items():
            spec = MATERIAL_PROPERTIES.get(key)
            if spec is None:
                reasons.append(f"material {name}: propriedade {key!r} fora do vocabulário "
                               f"({', '.join(sorted(MATERIAL_PROPERTIES))})")
                continue
            low, high = spec["range"]
            if not np.isfinite(float(value)) or not low <= float(value) <= high:
                reasons.append(f"material {name}: {key} = {value!r} fora da faixa física "
                               f"[{low:g}, {high:g}] {spec['unit']}")
        if "poisson_ratio" in material.properties and float(material.properties["poisson_ratio"]) >= 0.5:
            reasons.append(f"material {name}: poisson_ratio >= 0,5 é incompressível e o elemento trava")
        return reasons

    def _check_mesh(self) -> list[str]:
        reasons: list[str] = []
        if self.mesh.kind not in ("structured", "unstructured", "hybrid"):
            reasons.append(f"malha: tipo {self.mesh.kind!r} não existe (estruturada, não estruturada, híbrida)")
        extent = float(np.ptp(self.geometry.vertices, axis=0).max())
        if not np.isfinite(self.mesh.h_m) or self.mesh.h_m <= 0:
            reasons.append(f"malha: h_m = {self.mesh.h_m!r} não é um tamanho")
        elif extent > 0 and self.mesh.h_m > extent:
            reasons.append(f"malha: h_m = {self.mesh.h_m:g} m é maior que o corpo ({extent:g} m): uma célula")
        if self.mesh.kind == "structured" and extent > 0 and self.mesh.h_m > 0 and extent / self.mesh.h_m < 2:
            reasons.append("malha: uma malha estruturada precisa de pelo menos duas células por direção")
        if not 1.0 < float(self.mesh.growth) <= 3.0:
            reasons.append(f"malha: growth = {self.mesh.growth:g} fora de (1, 3]")
        layers = self.mesh.boundary_layer
        if layers:
            missing = [k for k in ("first_layer_m", "n_layers", "growth") if k not in layers]
            if missing:
                reasons.append(f"malha: camada-limite sem {', '.join(missing)}")
            elif float(layers["first_layer_m"]) <= 0 or int(layers["n_layers"]) < 1:
                reasons.append("malha: camada-limite com espessura ou número de camadas não positivo")
            if self.mesh.kind == "structured" and layers:
                reasons.append("malha: camada-limite muda a topologia e não existe numa estruturada")
        if int(self.mesh.partitions) < 1:
            reasons.append(f"malha: partitions = {self.mesh.partitions} não é um número de partições")
        return reasons

    def require(self) -> CaseDefinition:
        """``validate`` que levanta: é o que a fábrica de malha chama antes de gastar o primeiro segundo."""
        reasons = self.validate()
        if reasons:
            raise GeometryRejected(f"{self.name}: " + "; ".join(reasons))
        return self

    # -------------------------------------------------------------------------------- identidade e persistência
    def case_id(self) -> str:
        """O identificador de **conteúdo**: dois pedidos do mesmo caso dão o mesmo número.

        O nome e a proveniência ficam de fora de propósito: o mesmo corpo pedido por dois clientes é um caso, e o
        cache tem de dizer isso; já uma geometria que mudou um vértice é outro caso, mesmo com o mesmo nome.
        """
        payload = {
            "schema": CASE_SCHEMA,
            "dim": int(self.geometry.dim),
            "kind": "surfaces" if isinstance(self.geometry, SurfaceMesh) else "edges",
            "vertices": np.round(self.geometry.vertices, 9).tobytes().hex(),
            "connectivity": (self.geometry.triangles if isinstance(self.geometry, SurfaceMesh)
                             else self.geometry.segments).tobytes().hex(),
            "names": list(self.geometry.face_names if isinstance(self.geometry, SurfaceMesh)
                          else self.geometry.segment_names),
            "surfaces": {k: v.as_dict() for k, v in sorted(self.surfaces.items())},
            "components": {k: v.as_dict() for k, v in sorted(self.components.items())},
            "materials": {k: {"properties": {p: float(x) for p, x in sorted(m.properties.items())}}
                          for k, m in sorted(self.materials.items())},
            "mesh": self.mesh.as_dict(),
            "operating": {k: float(v) for k, v in sorted(self.operating.items())},
            "flow_axis": [float(v) for v in self.flow_axis],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {"schema": CASE_SCHEMA, "name": self.name, "case_id": self.case_id(),
                "geometry": self.geometry.as_dict(),
                "surfaces": {k: v.as_dict() for k, v in self.surfaces.items()},
                "components": {k: v.as_dict() for k, v in self.components.items()},
                "materials": {k: v.as_dict() for k, v in self.materials.items()},
                "mesh": self.mesh.as_dict(), "operating": {k: float(v) for k, v in self.operating.items()},
                "flow_axis": [float(v) for v in self.flow_axis],
                "characteristic_length_m": float(self.characteristic_length_m),
                "provenance": dict(self.provenance)}

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def read(cls, path: str | Path) -> CaseDefinition:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CaseDefinition:
        if payload.get("schema") not in (None, CASE_SCHEMA):
            raise ValueError(f"caso no formato {payload.get('schema')!r}, esperado {CASE_SCHEMA!r}")
        geometry = payload["geometry"]
        mesh = payload.get("mesh") or {}
        vertices = np.asarray(geometry["vertices"], dtype=float)
        if geometry.get("kind") == "edges":
            shape: SurfaceMesh | EdgeMesh = EdgeMesh(vertices=vertices,
                                                     segments=np.asarray(geometry["segments"], dtype=np.int64),
                                                     segment_names=tuple(geometry.get("segment_names") or ()),
                                                     source=geometry.get("source", ""))
        else:
            shape = SurfaceMesh(vertices=vertices,
                                triangles=np.asarray(geometry["triangles"], dtype=np.int64),
                                face_names=tuple(geometry.get("face_names") or ()),
                                source=geometry.get("source", ""))
        return cls(
            name=payload.get("name", ""),
            geometry=shape,
            surfaces={k: Surface(name=k, kind=v["kind"], component=v.get("component", ""),
                                 bc=BoundaryCondition(v["bc"]["kind"], dict(v["bc"].get("values") or {}),
                                                      v["bc"].get("note", "")))
                      for k, v in (payload.get("surfaces") or {}).items()},
            components={k: Component(k, v["material"], tuple(v.get("surfaces") or ()), v.get("note", ""))
                        for k, v in (payload.get("components") or {}).items()},
            materials={k: Material(k, dict(v.get("properties") or {}), v.get("note", ""))
                       for k, v in (payload.get("materials") or {}).items()},
            mesh=MeshSpec(kind=mesh.get("kind", "unstructured"), h_m=mesh.get("h_m", 0.05),
                          growth=mesh.get("growth", 1.2),
                          boundary_layer=dict(mesh.get("boundary_layer") or {}),
                          refinements=tuple(mesh.get("refinements") or ()),
                          partitions=int(mesh.get("partitions", 1)), solver=mesh.get("solver", "")),
            operating={k: float(v) for k, v in (payload.get("operating") or {}).items()},
            flow_axis=tuple(float(v) for v in payload.get("flow_axis", (1.0, 0.0, 0.0))),
            characteristic_length_m=float(payload.get("characteristic_length_m") or 0.0),
            provenance=dict(payload.get("provenance") or {}),
        )


def surface_kinds_for(bc_kind: str) -> tuple[str, ...]:
    """Em que tipos de superfície esta condição de contorno pode ser aplicada."""
    spec = BC_KINDS.get(bc_kind)
    if spec is None:
        raise KeyError(f"condição de contorno {bc_kind!r}; conhecidas: {', '.join(sorted(BC_KINDS))}")
    return tuple(spec["surfaces"])


# ----------------------------------------------------------------------------------- identificação de superfícies
def identify(geometry: SurfaceMesh | EdgeMesh, *, flow_axis: Sequence[float] = (1.0, 0.0, 0.0),
             symmetry_axes: Iterable[int] = (), tolerance_deg: float = 25.0) -> dict[str, dict[str, Any]]:
    """As superfícies de um corpo ou o contorno de um domínio 2-D, quando ninguém as nomeou.

    A regra é a do engenheiro, não a do CAD: um bloco de faces que compartilham aresta **e não fazem quina** entre si
    é uma superfície contínua; a normal dele diz se é a entrada, a saída, uma parede ou a lateral; a posição no eixo
    do escoamento separa entrada de saída. **Não** é uma classificação de física — quem sabe que aquela parede é
    aquecida é quem escreveu o caso —, e por isso o veredicto vem com a razão e com as medidas, para ser corrigido e
    não adivinhado.

    Um corpo fechado e convexo — a caixa, o cilindro — é o caso fácil: seis e três blocos. Uma peça com degrau ou com
    furo dá mais blocos, e é exatamente aí que a identificação importa: ela dá um ponto de partida nomeado em vez de
    "face 12", e o número de blocos vai no relatório para quem revisa ver se ele bate com o CAD.
    """
    axis = np.asarray(flow_axis, dtype=float)
    axis = axis / float(np.linalg.norm(axis)) if np.linalg.norm(axis) > 0 else np.array([1.0, 0.0, 0.0])
    cos_tol = float(np.cos(np.radians(tolerance_deg)))
    normals = geometry.face_normals()
    areas = geometry.areas() if isinstance(geometry, SurfaceMesh) else geometry.lengths()
    centroids = geometry.centroids()
    projection = float(np.max(centroids @ axis)) if len(centroids) else 0.0
    floor = float(np.min(centroids @ axis)) if len(centroids) else 0.0
    middle = 0.5 * (projection + floor)
    low, high = geometry.vertices.min(axis=0), geometry.vertices.max(axis=0)
    span = float(np.max(high - low)) or 1.0

    out: dict[str, dict[str, Any]] = {}
    counts = {"inlet": 0, "outlet": 0, "symmetry": 0, "wall": 0}
    for block in geometry.patch_components():
        f = np.asarray(block, dtype=int)
        weight = float(areas[f].sum())
        if weight <= 0:
            continue
        normal = normals[f].sum(axis=0) / weight
        length = float(np.linalg.norm(normal))
        normal = normal / length if length > 0 else np.array([0.0, 0.0, 1.0])
        centroid = centroids[f].mean(axis=0)
        aligned = float(normal @ axis)
        position = float(centroid @ axis)
        kind, reason = "wall", "normal não alinhada ao eixo do escoamento"
        if abs(aligned) >= cos_tol:
            if position <= middle:
                kind, reason = "inlet", f"normal alinhada ao eixo ({aligned:+.2f}) no lado de baixa coordenada"
            else:
                kind, reason = "outlet", f"normal alinhada ao eixo ({aligned:+.2f}) no lado de alta coordenada"
        elif list(symmetry_axes):
            for k in symmetry_axes:
                if abs(normal[k]) >= cos_tol:
                    coordinate = float(centroid[k])
                    if abs(coordinate - low[k]) <= 1e-9 * span or abs(coordinate - high[k]) <= 1e-9 * span:
                        kind, reason = "symmetry", f"plano de simetria normal ao eixo {k}, na fronteira do domínio"
                        break
        # o nome só é informativo se for estável: o contador segue a ordem dos blocos, que segue a das faces
        name = f"{kind}" if counts[kind] == 0 else f"{kind}_{counts[kind] + 1}"
        counts[kind] += 1
        out[name] = {"faces": f, "kind": kind, "area_m2": round(float(weight), 12),
                     "normal": [round(float(v), 6) for v in normal],
                     "centroid_m": [round(float(v), 12) for v in centroid], "reason": reason}
    report = {"patches": len(out), "dim": int(geometry.dim), "tolerance_deg": tolerance_deg,
              "flow_axis": [float(v) for v in axis],
              "extent_m": [round(float(v), 12) for v in np.ptp(geometry.vertices, axis=0)]}
    out["_report"] = report
    return out


def identify_surfaces(vertices: np.ndarray, triangles: np.ndarray, *, flow_axis: Sequence[float] = (1.0, 0.0, 0.0),
                      symmetry_axes: Iterable[int] = (), tolerance_deg: float = 25.0) -> dict[str, dict[str, Any]]:
    """O caso 3-D de :func:`identify`, para quem tem os vértices e os triângulos em vez do objeto."""
    return identify(SurfaceMesh(np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int64)),
                    flow_axis=flow_axis, symmetry_axes=symmetry_axes, tolerance_deg=tolerance_deg)


def identify_edges(vertices: np.ndarray, segments: np.ndarray, *, flow_axis: Sequence[float] = (1.0, 0.0, 0.0),
                   symmetry_axes: Iterable[int] = (), tolerance_deg: float = 25.0) -> dict[str, dict[str, Any]]:
    """O caso 2-D de :func:`identify`: o contorno de um domínio plano."""
    return identify(EdgeMesh(np.asarray(vertices, dtype=float), np.asarray(segments, dtype=np.int64)),
                    flow_axis=flow_axis, symmetry_axes=symmetry_axes, tolerance_deg=tolerance_deg)


# ------------------------------------------------------------------------------------------------ utilitários
def _components(n_items: int, groups: Iterable[Sequence[int]]) -> list[np.ndarray]:
    """Componentes ligados de um grafo dado por grupos de itens — union-find, sem dependência e sem ordem de dicionário.

    ``groups`` são os itens que estão ligados entre si: as três arestas de uma face, os três vértices de um triângulo.
    Devolve os itens de cada componente em ordem crescente, e a lista de componentes ordenada pelo menor item, para que
    dois chamados do mesmo corpo devolvam a mesma numeração.
    """
    parent = np.arange(n_items)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for group in groups:
        values = np.unique(np.asarray(group, dtype=int))
        for other in values[1:]:
            root_a, root_b = find(int(values[0])), find(int(other))
            if root_a != root_b:
                parent[root_b] = root_a
    roots = np.array([find(i) for i in range(n_items)])
    buckets: dict[int, list[int]] = {}
    for index, root in enumerate(roots):
        buckets.setdefault(int(root), []).append(index)
    return [np.asarray(buckets[key], dtype=int) for key in sorted(buckets)]
