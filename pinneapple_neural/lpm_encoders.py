"""As representações de geometria que o código do modelo pode usar, além da DeepSets que ele já usa.

O modelo condiciona o campo em duas coisas: os parâmetros de operação e **o corpo**. O corpo chega por uma nuvem de
pontos com normais, e a pergunta desta campanha é qual função dessa nuvem serve melhor — não em teoria, mas medida no
mesmo dado, no mesmo orçamento e na mesma divisão.

Quatro candidatas, e o que cada uma vê que as outras não:

``deepsets``
    a do modelo de produção: uma MLP por ponto e média+máximo. Invariante a permutação, e cega a **arranjo** — uma
    média sobre pontos não distingue um corpo com três aletas de um com nove se a superfície total for a mesma.
``profile``
    o descritor determinístico de :func:`pinneapple_neural.lpm.shape_profile` (histograma D2, eixos principais,
    orientação das normais) projetado por uma camada aprendida. Vê arranjo e proporção, e não tem noção de posição
    local: dois corpos com o mesmo histograma de distâncias dão o mesmo código.
``spectral``
    os autovalores da Laplaciana normalizada do grafo kNN da nuvem, mais o espectro de graus. Vê a **topologia** do
    grafo de vizinhança — conectividade, número de componentes, quão rápido o calor se espalha — e é invariante a
    permutação e a rotação; não vê onde a feição está no corpo.
``graph``
    duas camadas de passagem de mensagem no grafo kNN, com pooling. É a única que vê **vizinhança local com
    posição**: o que está perto do quê. Custa mais que as outras e é a que tem mais parâmetros.

Todas têm a mesma assinatura de :class:`~pinneapple_neural.lpm.GeometryEncoder` — ``(points, normals, mask=None)`` e
devolvem ``(B, code)``, ou ``(code,)`` para um corpo só —, então trocar de representação é trocar uma palavra na
receita, e a comparação é entre representações e não entre pipelines.

    python -m benchmarks.lpm_encoder_compare --out ~/lpm-encoders --families pp_car --epochs 150
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ENCODERS", "GraphEncoder", "ProfileEncoder", "SpectralEncoder", "build_encoder"]

ENCODERS = ("deepsets", "profile", "spectral", "graph")


def _masked(points: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``(B, P)`` de verdadeiro para ponto real; sem máscara, todos os pontos valem."""
    if mask is None:
        return torch.ones(points.shape[:2], dtype=torch.bool, device=points.device)
    return mask.to(torch.bool)


def _lexsorted_index(pontos: torch.Tensor) -> torch.Tensor:
    """Ordem canônica das coordenadas — lexicográfica, obtida por ordenações estáveis sucessivas.

    Uma representação de nuvem tem de dar o mesmo código para o mesmo **conjunto** de pontos, e subamostrar por
    índice não dá: quem embaralha a nuvem troca quais pontos entram na amostra, e o código muda sem que o corpo tenha
    mudado. Ordenar por (x, depois y, depois z) devolve uma ordem que só depende do conjunto, e a subamostra passa a ser
    uma função do corpo. Custa ``d`` ordenações e é o que torna a invariância a permutação exata em vez de aproximada.
    """
    idx = torch.arange(pontos.shape[0], device=pontos.device)
    for eixo in reversed(range(pontos.shape[-1])):
        idx = idx[torch.argsort(pontos[idx, eixo], stable=True)]
    return idx


def _subsample(pontos: torch.Tensor, normais: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` pontos igualmente espaçados na ordem canônica do corpo.

    A amostragem de superfície da biblioteca é por área e por feição, então um passo fixo na ordem canônica é uma
    amostra uniforme, determinística e invariante a permutação — e é o que mantém o grafo em O(n²) com n fixo em vez
    de O(P²) com P de 2048.
    """
    idx = _lexsorted_index(pontos)
    if pontos.shape[0] <= n:
        return pontos[idx], normais[idx]
    escolhidos = idx[torch.linspace(0, pontos.shape[0] - 1, n, device=pontos.device).round().long()]
    return pontos[escolhidos], normais[escolhidos]


def _knn_adjacency(points: torch.Tensor, k: int) -> torch.Tensor:
    """Adjacência binária simétrica do grafo kNN de **um** corpo, com auto-laço."""
    d2 = torch.cdist(points, points)                                     # (P, P)
    k = max(1, min(k, points.shape[0] - 1))
    vizinhos = d2.topk(k + 1, dim=-1, largest=False).indices            # inclui o próprio ponto
    adj = torch.zeros_like(d2, dtype=torch.bool)
    adj.scatter_(-1, vizinhos, True)
    adj = adj | adj.T
    return adj | torch.eye(points.shape[0], dtype=torch.bool, device=points.device)


def _por_corpo(points, normals, mask, n: int):
    """Itera ``(pontos, normais)`` de cada corpo do lote, já sem preenchimento e subamostrados."""
    single = points.dim() == 2
    pts, nrm = (points[None], normals[None]) if single else (points, normals)
    m = _masked(pts, mask)
    corpos = []
    for i in range(pts.shape[0]):
        validos = m[i]
        p = pts[i][validos] if not bool(validos.all()) else pts[i]
        q = nrm[i][validos] if not bool(validos.all()) else nrm[i]
        corpos.append(_subsample(p, q, n))
    return corpos, single


class ProfileEncoder(nn.Module):
    """O descritor de forma determinístico, projetado — a representação sem aprendizado sobre a nuvem."""

    def __init__(self, d: int, code: int = 32, bins: int = 16, hidden: int = 64):
        super().__init__()
        from .lpm import shape_profile

        self._profile = shape_profile
        self.bins = bins
        # o perfil tem uma coluna por eixo principal, e uma nuvem 2-D tem **dois** eixos: a largura do descritor é
        # 2·bins + 4 numa família 2-D e 2·bins + 5 numa 3-D. Fixar 2·bins + 5 quebrava no `pp_fin` com
        # "mat1 and mat2 shapes cannot be multiplied (32x36 and 37x64)" — o erro só aparece no primeiro laço do treino
        self.profile_dim = 2 * bins + 4 + (1 if d >= 3 else 0)
        self.proj = nn.Sequential(nn.Linear(self.profile_dim, hidden), nn.GELU(), nn.Linear(hidden, code))

    def forward(self, points, normals, mask=None):
        single = points.dim() == 2
        pts, nrm = (points[None], normals[None]) if single else (points, normals)
        m = _masked(pts, mask)
        perfis = []
        for i in range(pts.shape[0]):
            validos = m[i]
            pontos = pts[i][validos] if not bool(validos.all()) else pts[i]
            normais = nrm[i][validos] if not bool(validos.all()) else nrm[i]
            # o perfil subamostra por índice lá dentro, então a nuvem entra na ordem canônica: sem isso dois
            # embaralhamentos do mesmo corpo dão histogramas diferentes
            ordem = _lexsorted_index(pontos)
            perfis.append(self._profile(pontos[ordem], normais[ordem], bins=self.bins))
        out = self.proj(torch.stack(perfis).to(pts.dtype))
        return out[0] if single else out


class SpectralEncoder(nn.Module):
    """O espectro da Laplaciana normalizada do grafo kNN: a topologia da vizinhança, sem posição.

    Os autovalores de ``I − D^{-1/2} A D^{-1/2}`` contam a forma do grafo e não onde ele está: dois corpos com a mesma
    estrutura de vizinhança dão o mesmo espectro, mesmo que um esteja girado ou em outra escala. Mudar a topologia —
    abrir um furo, separar uma peça — move os autovalores pequenos, que é por onde a sonda topológica entra.
    """

    def __init__(self, d: int, code: int = 32, k: int = 8, n_eigs: int = 16, hidden: int = 64, n_pontos: int = 256):
        super().__init__()
        self.k, self.n_eigs, self.n_pontos = k, n_eigs, n_pontos
        #: ``2 · n_eigs`` autovalores (os menores e os maiores) + média e desvio do grau
        entrada = 2 * n_eigs + 2
        self.proj = nn.Sequential(nn.Linear(entrada, hidden), nn.GELU(), nn.Linear(hidden, code))

    def _spectrum(self, pontos: torch.Tensor) -> torch.Tensor:
        adj = _knn_adjacency(pontos, self.k).to(torch.float32)
        grau = adj.sum(-1).clamp_min(1.0)
        inv = grau.rsqrt()
        identidade = torch.eye(adj.shape[-1], device=adj.device)
        laplaciana = identidade - inv[:, None] * adj * inv[None, :]
        # a matriz é simétrica: `eigvalsh` não devolve vetores, que é tudo o que se quer, e é estável
        autovalores = torch.linalg.eigvalsh(laplaciana)
        m = min(self.n_eigs, autovalores.numel())
        menores, maiores = autovalores[:m], autovalores[-m:]
        if m < self.n_eigs:                          # corpo minúsculo: completa com zero em vez de mudar a largura
            menores = torch.cat([menores, torch.zeros(self.n_eigs - m, device=autovalores.device)])
            maiores = torch.cat([torch.zeros(self.n_eigs - m, device=autovalores.device), maiores])
        estat = torch.stack([grau.mean(), grau.std()])
        return torch.cat([menores, maiores, estat])

    def forward(self, points, normals, mask=None):
        corpos, single = _por_corpo(points, normals, mask, self.n_pontos)
        referencia = points if points.dim() == 2 else points
        espectros = []
        for pontos, _ in corpos:
            if pontos.shape[0] < 3:                  # um grafo de dois pontos não tem espectro que diga nada
                espectros.append(torch.zeros(2 * self.n_eigs + 2, device=referencia.device))
            else:
                espectros.append(self._spectrum(pontos))
        out = self.proj(torch.stack(espectros).to(referencia.dtype))
        return out[0] if single else out


class GraphEncoder(nn.Module):
    """Duas camadas de passagem de mensagem no grafo kNN, com média e máximo no empacotamento.

    É a representação que enxerga **vizinhança com posição**: a mensagem carrega ``x_j − x_i``, então o que o código
    guarda é o arranjo local (uma aresta viva, um canto, uma superfície lisa) e não só o agregado global. Custa
    O(n²) no grafo e tem mais parâmetros que as outras três.
    """

    def __init__(self, d: int, code: int = 32, k: int = 8, hidden: int = 64, n_pontos: int = 256):
        super().__init__()
        self.k, self.n_pontos = k, n_pontos
        self.msg = nn.ModuleList([
            nn.Sequential(nn.Linear(6 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden)),
            nn.Sequential(nn.Linear(6 * d + hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)),
        ])
        self.proj = nn.Linear(2 * hidden, code)

    def _code(self, pontos: torch.Tensor, normais: torch.Tensor) -> torch.Tensor:
        adj = _knn_adjacency(pontos, self.k).to(pontos.dtype)            # (P, P)
        grau = adj.sum(-1, keepdim=True).clamp_min(1.0)
        x = torch.cat([pontos, normais], -1)                             # (P, 2d)
        xi = x[:, None, :].expand(-1, pontos.shape[0], -1)               # x_i repetido em j
        xj = x[None, :, :].expand(pontos.shape[0], -1, -1)               # x_j repetido em i
        diferenca = xj - xi
        h = None
        for camada, bloco in enumerate(self.msg):
            entrada = [xi, xj, diferenca] if camada == 0 else [xi, xj, diferenca, h[None].expand(pontos.shape[0], -1, -1)]
            mensagens = bloco(torch.cat(entrada, -1)) * adj[..., None]
            agregado = mensagens.sum(1) / grau
            h = torch.nn.functional.gelu(agregado) if h is None else torch.nn.functional.gelu(agregado + h)
        return torch.cat([h.mean(0), h.max(0).values])

    def forward(self, points, normals, mask=None):
        corpos, single = _por_corpo(points, normals, mask, self.n_pontos)
        referencia = points
        codigos = [self._code(pontos, normais) for pontos, normais in corpos]
        out = self.proj(torch.stack(codigos).to(referencia.dtype))
        return out[0] if single else out


def build_encoder(name: str, d: int, code: int = 32) -> nn.Module:
    """A representação pedida, pronta para o :class:`~pinneapple_neural.lpm.LargePhysicsModel`."""
    if name == "deepsets":
        from .lpm import GeometryEncoder

        return GeometryEncoder(d, code=code)
    if name == "profile":
        return ProfileEncoder(d, code=code)
    if name == "spectral":
        return SpectralEncoder(d, code=code)
    if name == "graph":
        return GraphEncoder(d, code=code)
    raise ValueError(f"representação desconhecida {name!r}; as desta versão: {', '.join(ENCODERS)}")
