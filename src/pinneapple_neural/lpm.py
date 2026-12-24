"""Large Physics Model (LPM) building blocks: one model for a whole design space.

Definition used (a commercial physics-AI platform, "Vocabulary of Physics AI", 2026): an LPM is "a single trained model
that covers a design space wide enough to stand in for many individual simulations". In practice
(a commercial physics-AI platform SHIFT models; "Demystifying Physics AI: the five stages to scale"; "How Large Physics
Models gain spatial context") that means:

1. **spatial context** for every query point:
   - multi-scale neighbourhoods (fine radius -> local curvature, coarse radius -> where on the
     body the point is), as GeoTransolver's multi-scale ball queries do;
   - Fourier positional encoding of coordinates against the spectral bias toward smooth
     functions (Tancik et al., "Fourier features let networks learn high frequency functions",
     NeurIPS 2020, arXiv:2006.10739);
2. **a geometry code** shared by all points of a design (permutation-invariant pooling, DeepSets:
   Zaheer et al., NeurIPS 2017, arXiv:1703.06114) and conditioning on operating parameters;
3. **query independence** for native point-query backbones; external surface operators have their own query contract;
4. **uncertainty and out-of-distribution flags on every prediction** (deep-ensemble heads,
   Lakshminarayanan et al. 2017, arXiv:1612.01474; distance of the geometry code to the
   training designs);
5. **fine-tuning** on a few new simulations instead of retraining.

Two backbones are available. ``"mlp"`` (default) is the compact per-query MLP of the first
release. ``"attention"`` adds cross-attention from every query to the surface points of its own
design (:class:`PointAttention`) — the geometry-aware transformer of the production LPMs
(Transolver: Wu et al., ICML 2024, arXiv:2402.02366; GeoTransolver: Herde et al., 2025,
arXiv:2507.13822; AB-UPT: 2025, arXiv:2505.18781), at a cost quadratic in the surface samples.
The native geometry-token backbone (``geotokens``, alias ``smart``) and optional PhysicsNeMo surface backbones
(``physicsnemo_domino``, ``physicsnemo_geotransolver``) use the same heads, fitting and OOD interface.
The backbones train either one design at a time (:func:`fit`) or in padded batches
(:func:`stack_designs` + ``fit(..., batch_designs=N)``), which is what makes a design space of
~1000 simulations trainable; :func:`ellipse_design_space` builds such a space with the exact
potential-flow answer, so scaling can be measured without a solver.
"""
from __future__ import annotations

import math
import pickle
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

__all__ = [
    "Design",
    "DesignBatch",
    "FourierEncoding",
    "GeometryEncoder",
    "LargePhysicsModel",
    "LPM_BACKBONES",
    "canonical_backbone",
    "PointAttention",
    "design_space",
    "ellipse_design_space",
    "fit",
    "multiscale_neighbourhood",
    "shape_profile",
    "stack_designs",
]

#: Tag of the mid-fit checkpoint ``fit`` writes when it is given a ``checkpoint_dir``; it identifies the file's shape,
#: not a published artefact.
CHECKPOINT_SCHEMA = "pinneapple.lpm.fit_checkpoint/1"

LPM_BACKBONES = ("mlp", "attention", "geotokens", "physicsnemo_domino", "physicsnemo_geotransolver")
_BACKBONE_ALIASES = {"smart": "geotokens", "domino": "physicsnemo_domino",
                     "geotransolver": "physicsnemo_geotransolver"}


def canonical_backbone(name: str) -> str:
    """Resolve documented architecture aliases; never silently select a different model."""
    name = _BACKBONE_ALIASES.get(name, name)
    if name not in LPM_BACKBONES:
        raise ValueError(f"unknown LPM backbone {name!r}; choose from {LPM_BACKBONES} (or 'smart')")
    return name


def shape_profile(points, normals, bins: int = 16, n_pontos: int = 64) -> torch.Tensor:
    """Descritor de forma determinístico, para o alarme de fora da faixa — **não** para a rede.

    O código de geometria da rede é uma média (e um máximo) de uma MLP sobre os pontos, e média sobre pontos não vê
    arranjo: medido, triplicar a contagem de aletas de um dissipador move o código 0,07 do espaçamento típico entre
    corpos de treino, e uma razão de área 2,4× move 0,51. Este descritor existe porque uma biblioteca não pode
    perguntar "este corpo é novo?" com um indicador que não distingue corpos.

    A largura do vetor depende da dimensão do corpo — ``2·bins + 5`` em 3-D e ``2·bins + 4`` em 2-D —, porque o bloco
    dos eixos principais tem uma coluna por eixo. Quem empilha perfis de famílias de dimensões diferentes tem de
    acomodar as duas larguras; dentro de uma família a largura é constante.

    Três blocos, todos invariantes a translação e rotação mas **não** a forma:

    - **D2** — o histograma das distâncias entre pares de pontos da superfície (Osada et al., 2002), normalizado pela
      maior distância da própria nuvem: conta quanto da superfície está perto de si mesma, que é o que muda quando se
      triplica o número de aletas ou se engrossa um perfil;
    - **eixos principais** — os valores singulares normalizados pelo maior (a proporção do corpo) e o tamanho da
      amostra em milhares de pontos (nesta biblioteca a amostragem é por feição, então a contagem carrega arranjo);
    - **orientação das normais** — um histograma da componente |n_x|: uma chapa tem uma direção, um corpo aletado tem
      muitas.

    Custa O(n²) numa subamostra fixa de ``n_pontos`` e não tem peso treinável: dois corpos iguais dão o mesmo vetor
    em qualquer máquina, e o resultado não depende de semente.
    """
    pts = points.detach().cpu().float()
    if pts.shape[0] < 3:
        # a largura do descritor é a do caminho completo — D2 (bins) + eixos (3) + tamanho (1) + normais (bins) +
        # giro (1) —, e não ``bins + 4``: um vetor mais curto só para o corpo pequeno quebra a pilha que o empilha
        return torch.zeros(2 * bins + 5, dtype=torch.float32)
    idx = torch.linspace(0, pts.shape[0] - 1, min(n_pontos, pts.shape[0])).long()
    amostra = pts[idx]
    pares = torch.cdist(amostra, amostra)[torch.triu_indices(len(amostra), len(amostra), offset=1).unbind()]
    alcance = pares.max().clamp_min(1e-9)
    d2 = torch.histc(pares / alcance, bins=bins, min=0.0, max=1.0)
    d2 = d2 / d2.sum().clamp_min(1e-9)
    centrado = pts - pts.mean(0)
    singulares = torch.linalg.svdvals(centrado)[:3]
    eixos = singulares / singulares.max().clamp_min(1e-9)
    tamanho = torch.tensor([float(pts.shape[0]) / 1000.0])
    nrm = normals.detach().cpu().float()
    if nrm.numel():
        unitarias = nrm / nrm.norm(dim=1, keepdim=True).clamp_min(1e-9)
        a = unitarias.abs()
        orientacao = torch.histc(a[:, 0], bins=bins, min=0.0, max=1.0)
        orientacao = orientacao / orientacao.sum().clamp_min(1e-9)
        # o quanto a normal **gira** ao longo da superfície: uma chapa tem pouca rotação, um perfil curvo tem mais.
        # É o que distingue uma curvatura três vezes maior quando a distribuição de pontos mal se move — medido no
        # aerofólio, 1,21 só com o D2 e 2,35 com esta coluna
        giro = torch.tensor([float(torch.linalg.svdvals(unitarias - unitarias.mean(0)).max())])
    else:
        orientacao = torch.zeros(bins)
        giro = torch.zeros(1)
    return torch.cat([d2, eixos, tamanho, orientacao, giro])


class FourierEncoding(nn.Module):
    """x -> [x, sin(2^k pi x), cos(2^k pi x)] for k = 0..n_freq-1 (per coordinate)."""

    def __init__(self, n_freq: int = 6, include_input: bool = True):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(n_freq, dtype=torch.float32))
        self.include_input = include_input

    def out_dim(self, d: int) -> int:
        return d * (2 * len(self.freqs) + int(self.include_input))

    def forward(self, x):
        z = x[..., None] * self.freqs
        parts = [torch.sin(z).flatten(-2), torch.cos(z).flatten(-2)]
        return torch.cat(([x] if self.include_input else []) + parts, dim=-1)


def _multiscale(query, points, normals, point_mask, radii: Sequence[float]):
    """Batched :func:`multiscale_neighbourhood`: (B,Q,d), (B,P,d), (B,P,d), (B,P) -> (B,Q,R*(2d+1))."""
    d2 = torch.cdist(query, points) ** 2  # (B, Q, P)
    feats = []
    total = (point_mask.sum(1) if point_mask is not None else torch.full((query.shape[0],), points.shape[1],
                                                                        device=query.device)).clamp_min(1)
    for r in radii:
        w = (d2 <= r * r).to(query.dtype)
        if point_mask is not None:
            w = w * point_mask[:, None, :].to(query.dtype)
        cnt = w.sum(-1, keepdim=True)  # (B, Q, 1)
        safe = cnt.clamp_min(1.0)
        mean_off = torch.einsum("bqp,bpd->bqd", w, points) / safe - query
        mean_n = torch.einsum("bqp,bpd->bqd", w, normals) / safe
        feats += [mean_off / r, mean_n, cnt / total[:, None, None].to(query.dtype)]
    return torch.cat(feats, dim=-1)


def multiscale_neighbourhood(query, points, normals, radii: Sequence[float]):
    """Per query point and radius: mean offset to neighbours, mean neighbour normal, occupancy.

    query (Q,d), points (P,d), normals (P,d) -> (Q, len(radii) * (2d + 1)). Invariant to the
    order of ``points`` and independent for each query point.
    """
    return _multiscale(query[None], points[None], normals[None], None, radii)[0]


class GeometryEncoder(nn.Module):
    """DeepSets: per-point MLP on (position, normal) then mean+max pooling -> geometry code.

    With a ``mask`` (masked positions of a padded batch) the pooling ignores the padding, so a
    design pooled inside a batch gets the same code as on its own.
    """

    def __init__(self, d: int, width: int = 64, code: int = 32):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(2 * d, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, code))

    def forward(self, points, normals, mask=None):
        single = points.dim() == 2
        pts, nrm = (points[None], normals[None]) if single else (points, normals)
        h = self.phi(torch.cat([pts, nrm], dim=-1))  # (B, P, W)
        if mask is None:
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        w = mask.to(h.dtype)[..., None]
        mean = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
        mx = h.masked_fill(~mask[..., None], float("-inf")).max(1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        code = self.rho(torch.cat([mean, mx], dim=-1))
        return code[0] if single else code


class PointAttention(nn.Module):
    """Cross-attention from each query token to the surface points of its own design.

    The geometry-aware transformer block of the production LPMs: every query reads the sampled
    surface (position, normal) of the design it belongs to, keys of other designs in the same
    batch are masked out. ``h`` (B,Q,W) in and out, so it drops after the trunk of
    :class:`LargePhysicsModel`.
    """

    def __init__(self, dim: int, width: int, heads: int = 4):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(2 * dim, width), nn.GELU(), nn.Linear(width, width))
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, h, points, normals, point_mask=None):
        keys = self.emb(torch.cat([points, normals], dim=-1))
        pad = None if point_mask is None else ~point_mask
        a, _ = self.attn(self.norm1(h), keys, keys, key_padding_mask=pad, need_weights=False)
        h = h + a
        return h + self.ff(self.norm2(h))


@dataclass
class Design:
    """One simulation of the design space: its geometry, operating point and a target field."""

    points: torch.Tensor  # (P, d) surface samples
    normals: torch.Tensor  # (P, d)
    query: torch.Tensor  # (Q, d) where the field is known/predicted
    params: torch.Tensor  # (p,) operating parameters (may be empty)
    target: torch.Tensor | None = None  # (Q, f)
    # (Q, R*(2d+1)) multiscale neighbourhood features, when they were computed once and stored: the geometry does not
    # change during a fit, so rebuilding the same distance matrix on every step is pure waste. ``stack_designs``
    # carries them into the batch and the model reads them instead of recomputing.
    local: torch.Tensor | None = None
    provenance: dict | None = None  # JSON-serializable per-case source evidence; not a model feature

    @classmethod
    def ellipse(cls, a: float, b: float, n: int = 128) -> Design:
        """Ellipse ``x = a cos t, y = b sin t`` (``n`` points) in a uniform stream along x, with its exact Cp.

        Surface speed of potential flow past an ellipse (Milne-Thomson, *Theoretical Hydrodynamics*, 5th ed.,
        1968, §9.61): ``q / U = (a + b) |sin t| / sqrt(a^2 sin^2 t + b^2 cos^2 t)``; target ``Cp = 1 - (q/U)^2``
        at the surface points (query = points), no operating parameters, outward unit normals.
        """
        th = torch.linspace(0, 2 * math.pi, n + 1)[:-1]
        pts = torch.stack([a * torch.cos(th), b * torch.sin(th)], 1)
        nrm = torch.stack([b * torch.cos(th), a * torch.sin(th)], 1)
        nrm = nrm / nrm.norm(dim=1, keepdim=True)
        q = (a + b) * torch.sin(th).abs() / torch.sqrt(a ** 2 * torch.sin(th) ** 2 + b ** 2 * torch.cos(th) ** 2)
        return cls(pts, nrm, pts, torch.zeros(0), (1 - q ** 2)[:, None])

    @classmethod
    def square(cls, s: float = 1.0, n: int = 128) -> Design:
        """Square ``[-s, s]^2`` sampled by ``n`` points (counter-clockwise from ``(-s, -s)``), outward normals,
        no target (an out-of-distribution probe for a smooth-body design space)."""
        pts, nr = [], []
        for u in torch.linspace(0, 4, n + 1)[:-1].tolist():
            k, f = int(u), u - int(u)
            pts.append([(-s + 2 * s * f, -s), (s, -s + 2 * s * f), (s - 2 * s * f, s), (-s, s - 2 * s * f)][k])
            nr.append([(0, -1), (1, 0), (0, 1), (-1, 0)][k])
        P = torch.tensor(pts)
        return cls(P, torch.tensor(nr, dtype=torch.float32), P, torch.zeros(0), None)


@dataclass
class DesignBatch:
    """Several designs padded to a common surface-query count, trained in one pass.

    Built by :func:`stack_designs`; the masks tell the pooling, the neighbourhoods and the
    attention which entries are real, so a design trained inside a batch sees exactly what it
    would see alone.
    """

    points: torch.Tensor  # (B, P, d)
    normals: torch.Tensor  # (B, P, d)
    point_mask: torch.Tensor  # (B, P) bool
    query: torch.Tensor  # (B, Q, d)
    query_mask: torch.Tensor  # (B, Q) bool
    params: torch.Tensor  # (B, p)
    target: torch.Tensor | None = None  # (B, Q, f)
    local: torch.Tensor | None = None  # (B, Q, R*(2d+1)) cached neighbourhood features

    @property
    def batch_size(self) -> int:
        return int(self.points.shape[0])

    def to(self, device) -> DesignBatch:
        """Move every tensor (but not the dataclass) to ``device``."""
        def move(t):
            return None if t is None else t.to(device)

        return DesignBatch(move(self.points), move(self.normals), move(self.point_mask), move(self.query),
                           move(self.query_mask), move(self.params), move(self.target), move(self.local))


def stack_designs(designs: Sequence[Design], device=None) -> DesignBatch:
    """Pad a list of designs into one :class:`DesignBatch` (zero padding + masks)."""
    if not designs:
        raise ValueError("stack_designs needs at least one design")
    dev = torch.device(device) if device is not None else designs[0].points.device
    B = len(designs)
    dim = designs[0].points.shape[1]
    P = max(len(d.points) for d in designs)
    Q = max(len(d.query) for d in designs)
    p_dim = max(int(d.params.numel()) for d in designs)
    fields = next((d.target.shape[1] for d in designs if d.target is not None), None)

    points = torch.zeros(B, P, dim, device=dev)
    normals = torch.zeros(B, P, dim, device=dev)
    point_mask = torch.zeros(B, P, dtype=torch.bool, device=dev)
    query = torch.zeros(B, Q, dim, device=dev)
    query_mask = torch.zeros(B, Q, dtype=torch.bool, device=dev)
    params = torch.zeros(B, p_dim, device=dev)
    target = torch.zeros(B, Q, fields, device=dev) if fields is not None else None
    width = next((int(d.local.shape[1]) for d in designs if d.local is not None), 0)
    local = torch.zeros(B, Q, width, device=dev) if width else None
    for i, d in enumerate(designs):
        p, q = len(d.points), len(d.query)
        points[i, :p] = d.points.to(dev)
        normals[i, :p] = d.normals.to(dev)
        point_mask[i, :p] = True
        query[i, :q] = d.query.to(dev)
        query_mask[i, :q] = True
        if d.params.numel():
            params[i, :d.params.numel()] = d.params.to(dev)
        if target is not None and d.target is not None:
            target[i, :q] = d.target.to(dev)
        if local is not None and d.local is not None:
            local[i, :q] = d.local.to(dev)
    if local is not None and any(d.local is None for d in designs):
        local = None                      # all or nothing: a half-cached batch would mix two feature pipelines
    return DesignBatch(points, normals, point_mask, query, query_mask, params, target, local)


def ellipse_design_space(n: int, *, n_points: int = 64, a_range: tuple[float, float] = (0.6, 1.4),
                         b_range: tuple[float, float] = (0.6, 1.4), seed: int = 0,
                         device=None) -> list[Design]:
    """``n`` ellipse designs sampled from the family, each with its exact potential-flow Cp.

    A design space with no solver in the loop: the answer is analytic (Milne-Thomson §9.61, see
    :meth:`Design.ellipse`), so a large-scale run measures the model, not a data pipeline.
    """
    g = torch.Generator().manual_seed(seed)
    a = a_range[0] + (a_range[1] - a_range[0]) * torch.rand(n, generator=g)
    b = b_range[0] + (b_range[1] - b_range[0]) * torch.rand(n, generator=g)
    designs = [Design.ellipse(float(ai), float(bi), n_points) for ai, bi in zip(a, b, strict=True)]
    return [d if device is None else Design(d.points.to(device), d.normals.to(device), d.query.to(device),
                                            d.params.to(device), None if d.target is None else d.target.to(device))
            for d in designs]


#: ``design_space`` is :func:`ellipse_design_space` under the generic name used by callers that
#: only need "a design space of ``n`` simulations".
design_space = ellipse_design_space


def _surface_normals(points, normals, query):
    """Nearest surface normal for each query, independent of query order and padding."""
    if torch.equal(points, query):
        return normals
    with torch.no_grad():
        indices = [torch.cdist(q.float(), points.float(), compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                   for q in query.split(max(1, 1_000_000 // len(points)))]
    return normals[torch.cat(indices)]


class LargePhysicsModel(nn.Module):
    """One model for a whole design space.

    ``backbone="mlp"`` (default) is the per-query MLP of the first release; ``backbone="attention"``
    adds ``attn_layers`` :class:`PointAttention` blocks so every query reads the surface of its
    design. Everything else — the ensemble heads, the OOD reference — is shared.

    ``encoder`` escolhe como a nuvem de pontos vira código de geometria: ``deepsets`` é a de produção (uma MLP por
    ponto e média+máximo), e ``profile``, ``spectral`` e ``graph`` são as candidatas de
    :mod:`pinneapple_neural.lpm_encoders`. A comparação entre elas é medida, não argumentada — ver
    ``docs/campaign/representacoes.md``.
    """

    def __init__(self, dim: int, n_fields: int, n_params: int = 0, radii: Sequence[float] = (0.1, 0.4, 1.2),
                 n_freq: int = 6, width: int = 128, code: int = 32, n_heads: int = 5,
                 backbone: str = "mlp", attn_heads: int = 4, attn_layers: int = 2,
                 encoder: str = "deepsets", smart_latent_tokens: int = 64, smart_sample_points: int = 128,
                 smart_surface: bool = False):
        super().__init__()
        backbone = canonical_backbone(backbone)
        self.backbone = backbone
        self.smart_latent_tokens = smart_latent_tokens
        self.smart_sample_points = smart_sample_points
        if smart_surface and backbone != "geotokens":
            raise ValueError("smart_surface requires the smart/geotokens backbone")
        self.smart_surface = smart_surface
        self._smart_seed = None
        #: a representação da nuvem de pontos: ``deepsets`` (a de produção), ``profile``, ``spectral`` ou ``graph``
        self.encoder = encoder
        self.radii = tuple(radii)
        self.enc = FourierEncoding(n_freq)
        from .lpm_encoders import build_encoder

        self.geo = build_encoder(encoder, dim, code=code)
        if backbone in ("mlp", "attention"):
            local = self.enc.out_dim(dim) + len(self.radii) * (2 * dim + 1)
            self.trunk = nn.Sequential(nn.Linear(local + code + n_params, width), nn.GELU(),
                                       nn.Linear(width, width), nn.GELU())
            self.blocks = nn.ModuleList(
                [PointAttention(dim, width, attn_heads)
                 for _ in range(attn_layers if backbone == "attention" else 0)])
        else:
            if dim not in (2, 3):
                raise ValueError(f"{backbone} requires 2-D or 3-D geometry")
            if attn_layers < 1 or attn_heads < 1 or width % attn_heads:
                raise ValueError("operator backbones require positive layers/heads and width divisible by heads")
            if backbone == "geotokens":
                from .architectures.neural_operators.geotokens import GeometryTokenOperator

                if min(smart_latent_tokens, smart_sample_points) < 1:
                    raise ValueError("Smart token and sample counts must be positive")
                # The geometry code is part of the conditioning so it remains learned for the OOD signature.
                self.smart = GeometryTokenOperator(
                    out_dim=width, dim=width, blocks=attn_layers, heads=attn_heads,
                    latent_tokens=smart_latent_tokens, sample_points=smart_sample_points,
                    n_params=n_params + code, node_features=3,
                )
            else:
                from .lpm_stages.training import DoMINOMember, GeoTransolverMember

                # These adapters already own PhysicsNeMo's input contracts. The operator is registered as a
                # torch child module, so gradients, optimizer, device placement and checkpoints use the LPM fit.
                # Their constructor seeds torch; isolate that from initialization of the other ensemble layers.
                with torch.random.fork_rng(devices=[]):
                    try:
                        if backbone == "physicsnemo_domino":
                            member = DoMINOMember(n_params=n_params, n_fields=width, width=width,
                                                  seed=torch.initial_seed(), device_name="cpu")
                        else:
                            member = GeoTransolverMember(n_params=n_params, n_fields=width, n_hidden=width,
                                                       n_layers=attn_layers, n_head=attn_heads,
                                                       seed=torch.initial_seed(), device_name="cpu")
                    except ImportError as exc:
                        raise ImportError(
                            f"{backbone} requires the compatible optional PhysicsNeMo installation"
                        ) from exc
                self.external = member.model
                self._external_member = member
                self.external_geo = nn.Linear(code, width)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, n_fields))
                                    for _ in range(n_heads)])
        self.register_buffer("train_codes", torch.zeros(0, code))
        self.register_buffer("param_lo", torch.zeros(n_params))
        self.register_buffer("param_hi", torch.zeros(n_params))
        # o limiar do alarme: nasce em 1,5 (a regra declarada) e é calibrado no conjunto de validação
        self.register_buffer("ood_factor", torch.tensor([1.5]))
        # 1 quando a assinatura guarda os parâmetros **normalizados pela faixa de treino**, 0 quando cru
        self.register_buffer("ood_params_normalized", torch.tensor([0.0]))
        # a régua única da versão anterior; mantida só para um ``model.pt`` antigo continuar carregando (as réguas
        # de forma e condição são medidas na hora, de `train_codes`, e não precisam de buffer)
        self.register_buffer("ood_ref", torch.tensor(0.0))
        # quantas colunas do fim da assinatura são o perfil de forma de `shape_profile` (0 = checkpoint anterior a ele)
        self.register_buffer("ood_shape_dim", torch.tensor(0))
        # média e desvio de cada coluna do perfil no treino: sem padronizar, a coluna de rotação (ordem 10) domina a
        # distância e o histograma (ordem 0,1) não pesa nada
        self.register_buffer("ood_profile_mean", torch.zeros(0))
        self.register_buffer("ood_profile_std", torch.zeros(0))

    def _members_batch(self, b: DesignBatch) -> torch.Tensor:
        """Ensemble members for a padded batch: (H, B, Q, f)."""
        Q = b.query.shape[1]
        g = self.geo(b.points, b.normals, b.point_mask)  # (B, code)
        if self.backbone not in ("mlp", "attention"):
            h = self._operator_features(b, g)
            return torch.stack([hd(h) for hd in self.heads])
        # the neighbourhood features are cached when the dataset was written with the same radii as this model; a
        # cache of another width is not this model's features and is recomputed rather than trusted
        width = len(self.radii) * (2 * b.query.shape[-1] + 1)
        neighbourhood = b.local if b.local is not None and b.local.shape[-1] == width else None
        if neighbourhood is None:
            neighbourhood = _multiscale(b.query, b.points, b.normals, b.point_mask, self.radii)
        local = torch.cat([self.enc(b.query), neighbourhood], -1)
        cond = [g[:, None, :].expand(-1, Q, -1)]
        if b.params.numel():
            cond.append(b.params[:, None, :].expand(-1, Q, -1))
        h = self.trunk(torch.cat([local] + cond, dim=-1))
        for blk in self.blocks:
            h = blk(h, b.points, b.normals, b.point_mask)
        return torch.stack([hd(h) for hd in self.heads])  # (H, B, Q, f)

    def _operator_features(self, b: DesignBatch, codes: torch.Tensor) -> torch.Tensor:
        """Feed real (unpadded) geometry to each operator, then pad its field for the shared loss.

        GeoTokens accepts separate query points and geometry. PhysicsNeMo's existing LPM
        surface adapters only accept queries on the supplied surface in its original order;
        refuse other queries rather than returning an incorrectly aligned field.
        """
        features = []
        for i in range(b.batch_size):
            points = b.points[i, b.point_mask[i]]
            normals = b.normals[i, b.point_mask[i]]
            query = b.query[i, b.query_mask[i]]
            params = b.params[i]
            if self.backbone == "geotokens":
                def as3d(x):
                    return torch.nn.functional.pad(x, (0, 3 - x.shape[-1]))

                # Training re-samples each block; evaluation is reproducible independently of batch padding.
                self.smart.seed = self._smart_seed if self.training else 0
                local = None
                if self.smart_surface:
                    # A common transform preserves aspect ratios and relative query positions.
                    lo, hi = points.amin(0), points.amax(0)
                    center = (hi + lo) * 0.5
                    scale = (hi - lo).amax().clamp_min(1e-6)
                    local = _surface_normals(points, normals, query)
                    points, query = (points - center) / scale, (query - center) / scale
                h = self.smart(as3d(query)[None], geometry=as3d(points)[None],
                               geometry_features=as3d(normals)[None],
                               features=None if local is None else as3d(local)[None],
                               params=torch.cat([params, codes[i]])[None]).y[0]
            else:
                if points.shape != query.shape or not torch.equal(points, query):
                    raise ValueError(f"{self.backbone} currently requires queries equal to the surface points")
                if self.backbone == "physicsnemo_domino" and len(points) <= self._external_member.neighbors:
                    raise ValueError("DoMINO requires more surface points than its neighbor count")
                design = Design(points, normals, query, params)
                bundle = {k: v.to(points.device) for k, v in self._external_member.bundle(design).items()}
                if self.backbone == "physicsnemo_domino":
                    _, field = self.external(bundle)
                else:
                    field = self.external(**bundle)
                h = field[0] + self.external_geo(codes[i])
            if h.shape != (len(query), self.heads[0][0].in_features):
                raise ValueError(f"{self.backbone} returned an unexpected field shape: {tuple(h.shape)}")
            features.append(torch.nn.functional.pad(h, (0, 0, 0, b.query.shape[1] - len(query))))
        return torch.stack(features)

    def _on_device(self, x: Design) -> Design:
        """The design on the model's device (a CPU probe evaluated on an MPS/CUDA model)."""
        dev = self.heads[0][0].weight.device
        if x.points.device == dev:
            return x
        return Design(x.points.to(dev), x.normals.to(dev), x.query.to(dev), x.params.to(dev),
                      None if x.target is None else x.target.to(dev))

    def _members(self, x) -> torch.Tensor:
        """(H, Q, f) for one :class:`Design`, (H, B, Q, f) for a :class:`DesignBatch`."""
        if isinstance(x, Design):
            return self._members_batch(stack_designs([self._on_device(x)]))[:, 0]
        return self._members_batch(x)

    def forward(self, x) -> torch.Tensor:
        """Ensemble mean: (Q, f) for a :class:`Design`, (B, Q, f) for a :class:`DesignBatch`."""
        return self._members(x).mean(0)

    @torch.no_grad()
    def predict(self, x: Design) -> dict[str, torch.Tensor]:
        """Mean, ensemble std (epistemic spread) and an OOD report for this design."""
        m = self._members(x)
        return {"mean": m.mean(0), "std": m.std(0), **self.ood(x)}

    @torch.no_grad()
    def _ood_score(self, x: Design) -> tuple[float, list[str]]:
        """O quanto este desenho está longe do treino, medido em **duas** réguas: a forma e a condição de operação.

        A assinatura é um vetor só, mas somar forma e condição num único número esconde uma das duas: numa família que
        roda quatro condições por corpo, a distância típica entre desenhos de treino é a distância entre condições, e um
        corpo de forma inédita com uma condição conhecida fica *dentro* dessa escala — passa como se fosse conhecido.
        Medido: dois corpos claramente diferentes ficam a 0,007–0,021 no código de geometria, contra ~0,5 do
        espalhamento das condições. Aqui cada bloco é dividido pela **sua própria** escala, e o alarme atende a
        qualquer um que passe do limite.

        A forma é medida em **dois** vetores porque o código da rede, sendo uma média sobre pontos, não vê arranjo
        (medido: triplicar as aletas move o código 0,07 do espaçamento típico). O segundo é :func:`shape_profile`, que
        não é treinável e existe só para esta pergunta.
        """
        if len(self.train_codes) < 2:
            return 0.0, ["no training reference stored"], False
        x = self._on_device(x)
        code = self.geo(x.points, x.normals)
        tc = self.train_codes
        reasons: list[str] = []
        # duas causas diferentes cabem no mesmo alarme, e o cartão tem de poder separá-las: um desenho cujo parâmetro
        # cai fora do que o treino cobriu **extrapola** (o modelo está sendo perguntado sobre outro regime), e um
        # desenho cuja assinatura está longe é **fora da distribuição** (forma ou arranjo que o acervo não tinha).
        # Antes as duas viravam `ood: true` com a mesma cara, e um desenho com escore 0,02 contra limiar 1,5 aparecia
        # sinalizado sem que o registro dissesse por quê.
        extrapolates = False
        if x.params.numel() and len(self.param_lo):
            out = (x.params < self.param_lo) | (x.params > self.param_hi)
            if bool(out.any()):
                reasons.append(f"operating parameters {out.nonzero().ravel().tolist()} outside the trained range")
                extrapolates = True

        n_forma = int(self.ood_shape_dim)
        n_codigo = code.shape[-1]
        n_condicao = max(0, tc.shape[-1] - n_codigo - n_forma)
        tem_parametros = bool(x.params.numel()) and n_condicao > 0
        codigos = tc[:, :n_codigo]
        perfis = tc[:, n_codigo + n_condicao:] if n_forma else None
        perfil = (self._standardize_profile(shape_profile(x.points, x.normals).to(code.device, code.dtype))
                  if n_forma else None)
        nota = 0.0
        escala_codigo = self._reference(codigos)
        if escala_codigo > 0.0:                      # 0 quando o acervo não varia forma: a régua não opina
            nota = max(nota, float(torch.cdist(code[None], codigos)[0].min() / escala_codigo))
        if perfil is not None and perfis is not None and perfil.numel() == perfis.shape[-1]:
            # um ``model.pt`` gravado com outra versão do perfil tem outra largura: comparar seria erro de forma, e
            # ignorar em silêncio seria pior — o bloco fica de fora e o cartão mostra `ood_shape_dim` diferente
            escala_perfil = self._reference(perfis)
            if escala_perfil > 0.0:
                nota = max(nota, float(torch.cdist(perfil[None], perfis)[0].min() / escala_perfil))
        elif perfil is not None:
            perfil = None                      # larguras diferentes: o bloco não opina nesta versão do checkpoint

        params = x.params.to(code.dtype) if tem_parametros else None
        if params is not None:
            if float(self.ood_params_normalized) > 0.5:
                params = self._normalize_params(params)
            parametros = tc[:, n_codigo:n_codigo + n_condicao]
            escala_condicao = self._reference(parametros)
            if escala_condicao > 0.0:
                nota = max(nota, float(torch.cdist(params[None], parametros)[0].min() / escala_condicao))
        if nota == 0.0 and not reasons:
            # nenhum dos blocos varia no treino (o caso de um acervo de um corpo só): volta à régua única
            assinatura = torch.cat([code] + ([params] if params is not None else [])
                                   + ([perfil] if perfil is not None else []))
            nota = float(torch.cdist(assinatura[None], tc)[0].min() / self._reference(tc))
        return nota, reasons, extrapolates

    def _reference(self, bloco: torch.Tensor, quantil: float = 0.5) -> float:
        """A escala do "longe" num bloco: a distância mediana entre dois desenhos de treino distintos daquele bloco.

        Já foi o 95º percentil da distância ao vizinho mais próximo, e isso quebra sempre que o acervo repete o mesmo
        projeto com pequenas variações — o reservatório guarda um único código de geometria para 539 entradas e varia
        só o passo de tempo, então *todo* desenho de treino tem um quase-duplicado ao lado, o vizinho mais próximo cai
        para o passo do tempo, e a referência encolhe até o alarme acusar 98 de 98 desenhos. A mediana entre pares
        não depende de quase-duplicatas: ela mede o tamanho do espaço de projeto, que é a escala em que "longe" faz
        sentido. Um bloco que não varia no treino devolve 0, e quem chama trata 0 como "esta régua não opina".

        ``quantil`` fica exposto porque a régua pode ser o quartil de baixo em vez da mediana, mas o padrão é a
        mediana: no aerofólio completo, o percentil 25 e a mediana dão o mesmo valor (0,225) porque a distribuição das
        distâncias entre perfis é degenerada, e um ajuste que não muda nada não deve ser o padrão.
        """
        unicos = torch.unique(bloco.detach().cpu(), dim=0)
        if len(unicos) < 2:
            return 0.0
        passo = max(1, len(unicos) // 1200)          # a referência é aritmética de CPU: o acervo não cabe na GPU
        amostra = unicos[::passo]
        pares = torch.cdist(amostra, amostra).fill_diagonal_(float("nan"))
        return float(torch.nanquantile(pares, 0.5))

    @torch.no_grad()
    def ood(self, x: Design, factor: float | None = None) -> dict[str, object]:
        """Distância do **desenho** — geometria e operação — ao mais próximo do treino, contra o limiar calibrado.

        A assinatura é o código de geometria seguido dos parâmetros. Só o código está errado sempre que a família
        varre o parâmetro sobre uma nuvem de pontos fixa (o carro varre o ângulo da traseira nos mesmos pontos): aí
        todos os desenhos têm o mesmo código, a referência colapsa para uma linha e a regra nunca dispara — que é
        exatamente como o carro respondia com confiança a casos que não conhecia.

        ``factor`` sobrepõe o limiar calibrado; sem ele vale o que :meth:`calibrate_ood` escolheu no conjunto de
        validação, e o padrão de 1,5 quando não houve calibração.
        """
        if len(self.train_codes) < 2:
            # sem referência não há alarme nem absolvição: a resposta é "não sei", e ela não pode virar "está tudo bem"
            return {"ood": False, "ood_score": 0.0, "reasons": ["no training reference stored"],
                    "extrapolates": False, "threshold": float(self.ood_factor)}
        score, reasons, extrapolates = self._ood_score(x)
        limiar = float(factor if factor is not None else float(self.ood_factor))
        if score > limiar:
            reasons.append(f"the design is {score:.2f}x farther from the training designs than the alarm allows "
                           f"({limiar:.2f}x)")
        return {"ood": bool(reasons), "ood_score": score, "reasons": reasons, "extrapolates": extrapolates,
                "threshold": limiar}

    @torch.no_grad()
    def calibrate_ood(self, holdout: list[Design], target: float = 0.10, floor: float = 1.5) -> float:
        """Escolhe o limiar do alarme no conjunto de validação, e devolve o valor.

        Calibrar aqui é o que separa um alarme de um palpite: o limiar é o quantil que deixa passar ``target`` dos
        desenhos de validação — corpos que o modelo nunca viu mas que **estão** dentro da distribuição. Um limite
        que dispara neles é um alarme que grita com o normal, e alarme assim é desligado pelo operador na primeira
        semana. O piso de 1,5 impede que uma validação fácil torne o alarme frouxo.
        """
        if len(holdout) < 2:
            return float(self.ood_factor)
        scores = sorted(self._ood_score(x)[0] for x in holdout)
        indice = min(len(scores) - 1, max(0, int(round((1.0 - target) * (len(scores) - 1)))))
        limiar = max(floor, scores[indice])
        self.ood_factor = torch.tensor([limiar], device=self.ood_factor.device)
        return float(limiar)

    @torch.no_grad()
    def remember_training_set(self, designs: list[Design], batch_size: int = 256) -> None:
        """Store the geometry codes (and the parameter range) of the training designs, for OOD.

        The stored codes are **distinct**: a design space runs several operating points on the same body, and those
        share a geometry code exactly. Keeping the duplicates would put a large share of zero at the bottom of the
        nearest-neighbour distances the OOD rule measures itself against, which shrinks the reference toward zero
        and makes every held-out body look far outside the training set. Deduplicating first keeps that reference at
        the spacing between *different* bodies, which is what "farther from the training designs than usual" means.
        """
        if not designs:
            raise ValueError("remember_training_set needs the training designs")
        dev = self.train_codes.device
        codes = [self.geo(b.points, b.normals, b.point_mask)
                 for b in (stack_designs(designs[i:i + batch_size], device=dev)
                           for i in range(0, len(designs), batch_size))]
        stacked = torch.round(torch.cat(codes).detach().cpu(), decimals=6)
        if designs[0].params.numel():
            # a assinatura é geometria **e** operação: uma família que varre o parâmetro sobre uma nuvem de pontos
            # fixa teria um único código para todos os desenhos, e a referência viraria uma linha só
            P = torch.stack([d.params.detach().cpu() for d in designs])
            self.param_lo, self.param_hi = P.min(0).values.to(dev), P.max(0).values.to(dev)
            # os parâmetros entram normalizados pela faixa de treino. Em unidade crua eles dominam a soma — vazão de
            # 7.589 contra um código de geometria de ordem 1 — e a geometria some da assinatura; além disso, 0,1 num
            # parâmetro que varia de 1 a 3 e 0,1 num que varia de 26 a 7.589 passam a valer o mesmo, que é o que
            # "fora da faixa" quer dizer
            stacked = torch.cat([stacked, self._normalize_params(P.to(dev)).detach().cpu()], dim=1)
            self.ood_params_normalized = torch.tensor([1.0], device=dev)
        else:
            self.ood_params_normalized = torch.tensor([0.0], device=dev)
        # o perfil de forma entra no fim da assinatura: o código da rede é o que ela aprendeu, e este é o que o
        # alarme consegue ler — ver `shape_profile` para o motivo de não ser o mesmo vetor
        perfis = torch.stack([shape_profile(d.points, getattr(d, "normals", torch.zeros(0, 3))) for d in designs])
        self.ood_profile_mean = perfis.mean(0).to(dev)
        self.ood_profile_std = perfis.std(0).clamp_min(1e-6).to(dev)
        stacked = torch.cat([stacked, torch.round(self._standardize_profile(perfis.to(dev)), decimals=6)
                             .detach().cpu()], dim=1)
        self.ood_shape_dim = torch.tensor(int(perfis.shape[1]), device=dev)
        self.train_codes = torch.unique(stacked, dim=0).to(dev)

    def _standardize_profile(self, perfil: torch.Tensor) -> torch.Tensor:
        """O perfil em unidades de espalhamento de treino, coluna a coluna. Sem `ood_profile_std` (checkpoint antigo),
        o perfil volta como está."""
        if len(self.ood_profile_std) != perfil.shape[-1]:
            return perfil
        return (perfil - self.ood_profile_mean.to(perfil.device, perfil.dtype)) / \
            self.ood_profile_std.to(perfil.device, perfil.dtype)

    def _normalize_params(self, p: torch.Tensor) -> torch.Tensor:
        """O parâmetro como fração da faixa treinada: 0 no mínimo de treino, 1 no máximo, 1,2 fora dela."""
        if len(self.param_lo) == 0 or len(self.param_hi) == 0:
            return p
        lo, hi = self.param_lo.to(device=p.device, dtype=p.dtype), self.param_hi.to(device=p.device, dtype=p.dtype)
        return (p - lo) / (hi - lo).clamp_min(1e-8)


def fit(model: LargePhysicsModel, designs: list[Design], *, epochs: int = 2000, lr: float = 2e-3,
        freeze_geometry: bool = False, seed: int = 0, batch_designs: int | None = None,
        device=None, on_epoch: Callable[[int, float], None] | None = None,
        checkpoint_dir: str | Path | None = None, checkpoint_every_s: float = 900.0,
        loss: str = "mse", weight_decay: float = 0.0) -> list[float]:
    """Train (or fine-tune with ``freeze_geometry=True``) on a list of designs.

    Bagging: each ensemble head sees its own bootstrap resample of the designs (fixed per call),
    so the spread between heads reflects how much the training designs constrain a prediction.
    ``batch_designs`` walks the designs that many per backward (padded and masked, so the result
    per design is the same as training it alone) and steps the optimizer once per epoch; what it
    bounds is the memory of a backward, which is what makes ~1000 designs trainable. ``None`` puts
    every design in a single chunk and is only reasonable for a handful of them.

    ``on_epoch(epoch, loss)`` is called after every epoch, ``epoch`` counted from 1, and is how a caller reports
    progress on a fit that runs for hours; the default ``None`` costs one comparison per epoch and writes nothing.

    ``checkpoint_dir`` makes the fit survive being killed: ``fit.pt`` is rewritten there at most every
    ``checkpoint_every_s`` seconds and after the last epoch, carrying the weights, the optimizer and scheduler state and
    the loss history, and a later call that finds it continues from the next epoch instead of from zero. The file is
    removed when the fit reaches ``epochs``, so a finished run leaves nothing behind to resume. A checkpoint whose
    recipe does not match this call — designs, epochs, batch size, learning rate or seed — is ignored and replaced,
    because resuming a different run's state would report one fit's loss history as another's.

    ``loss`` escolhe o que o gradiente persegue: ``"mse"`` (o padrão) é o erro quadrático médio por desenho, e
    ``"relative"`` divide o erro de cada desenho pela energia do próprio alvo antes de somar. A diferença aparece
    quando a norma do campo varia muito entre desenhos: no absoluto, os de alvo grande dominam o gradiente e os de
    alvo pequeno ficam perto de zero; no relativo, todos pesam igual — que é a métrica que o cartão publica. A
    perda não muda o número medido, só o que o treino decide olhar; os dois ficam no histórico, e o cartão registra
    qual rodou.
    """
    g = torch.Generator().manual_seed(seed)
    if loss not in ("mse", "relative"):
        raise ValueError(f"loss must be 'mse' or 'relative', not {loss!r}")
    if freeze_geometry and model.backbone not in ("mlp", "attention"):
        raise ValueError("freeze_geometry is not defined for the operator backbones; use a full fine-tune")
    model.train()
    for p in model.geo.parameters():
        p.requires_grad_(not freeze_geometry)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr,
                           weight_decay=float(weight_decay or 0.0))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n, H = len(designs), len(model.heads)
    counts = torch.stack([torch.bincount(torch.randint(0, n, (n,), generator=g), minlength=n) for _ in range(H)])
    weights = counts.float() / counts.sum(1, keepdim=True)  # (H, n)
    if device is None:
        device = model.heads[0][0].weight.device
    elif torch.device(device) != model.heads[0][0].weight.device:
        model.to(device)
    size = n if batch_designs is None else max(1, min(int(batch_designs), n))
    chunks = [list(range(i, min(i + size, n))) for i in range(0, n, size)]
    recipe = {"n_designs": n, "epochs": int(epochs), "batch_designs": size, "lr": float(lr), "seed": int(seed),
              "freeze_geometry": bool(freeze_geometry), "loss": loss, "weight_decay": float(weight_decay or 0.0)}
    if model.backbone not in ("mlp", "attention"):
        recipe.update(backbone=model.backbone, smart_latent_tokens=model.smart_latent_tokens,
                      smart_sample_points=model.smart_sample_points)
        if model.smart_surface:
            recipe["smart_surface"] = True
    state_path = None if checkpoint_dir is None else Path(checkpoint_dir) / "fit.pt"
    hist: list[float] = []
    first = 1
    if state_path is not None and state_path.exists():
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except (RuntimeError, ValueError, EOFError, OSError, pickle.UnpicklingError):
            # A truncated, foreign or empty checkpoint is not resumable. Never fall back to unsafe loading.
            state = None
        if isinstance(state, dict) and state.get("recipe") == recipe:
            model.load_state_dict(state["model"])
            model.to(device)
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            hist = [float(v) for v in state["hist"]]
            first = min(int(state["epoch"]) + 1, epochs + 1)
        else:
            state_path.unlink(missing_ok=True)

    def _save(epoch: int) -> None:
        tmp = state_path.with_suffix(".tmp")
        torch.save({"schema": CHECKPOINT_SCHEMA, "recipe": recipe, "epoch": int(epoch), "hist": hist,
                    "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, tmp)
        tmp.replace(state_path)

    last_save = time.monotonic()
    for epoch in range(first, epochs + 1):
        if model.backbone == "geotokens":
            # A fresh subset per epoch and block, reproducible after an interrupted fit resumes.
            model._smart_seed = int(seed) + epoch
        opt.zero_grad()
        total = 0.0
        for idx in chunks:
            b = stack_designs([designs[i] for i in idx], device=device)
            pred = model._members_batch(b)  # (H, B, Q, f)
            fields = pred.shape[-1]
            m = b.query_mask.to(pred.dtype)[None, :, :, None]
            err = (((pred - b.target[None]) ** 2) * m).sum(dim=(-1, -2)) / (
                b.query_mask.sum(-1).clamp_min(1).to(pred.dtype)[None, :] * fields)  # (H, B)
            w = weights[:, idx].to(err.device)
            if loss == "relative":
                # a mesma lição do contato, na perda em vez de no campo: um erro quadrático absoluto é dominado pelos
                # desenhos cujo alvo tem norma grande, e os de alvo pequeno ficam perto de zero no gradiente. Dividir
                # pela energia de cada desenho faz todos pesarem igual em erro relativo, que é a métrica que o cartão
                # publica — e a perda passa a ser a média do que se mede, não uma proxy com outro peso
                energy = (((b.target[None]) ** 2) * m).sum(dim=(-1, -2)) / m.sum(dim=(-1, -2)).clamp_min(1)
                err = err / (energy + 1e-8)
            chunk = (w * err).sum() / H
            # One backward per chunk and one step per epoch is the same update as summing every chunk and calling
            # backward once — the gradient is additive — but only one chunk's graph is alive at a time. Summing the
            # graphs of pp_wing3d's 150 chunks (960 points, attention quadratic in them) reached 4.4 GB and the fit
            # was killed before it finished its first epoch.
            chunk.backward()
            total = total + chunk.detach()
        opt.step()
        sched.step()
        hist.append(float(total))
        # the checkpoint goes down before the progress callback: reporting is cosmetic, and a callback that throws
        # must not cost the epoch it was reporting on
        if state_path is not None and (time.monotonic() - last_save >= checkpoint_every_s or epoch == epochs):
            _save(epoch)
            last_save = time.monotonic()
        if on_epoch is not None:
            on_epoch(epoch, hist[-1])
    if state_path is not None and state_path.exists():
        state_path.unlink()                      # finished: nothing to resume, and a stale file would be resumed
    model.remember_training_set(designs)
    return hist
