"""As representações de geometria: forma, invariância a permutação e o que cada uma enxerga.

O que estes testes fixam não é o erro de nenhuma delas — isso é medido em `benchmarks.lpm_encoder_compare.py` —, e sim
as propriedades que tornam a comparação legítima: mesmas formas de entrada e saída, o mesmo código para o mesmo corpo
independentemente da ordem dos pontos, e o mesmo resultado com e sem lote (um corpo avaliado sozinho não pode dar um
código diferente do que ele tem dentro de um lote empacotado).
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pinneapple_neural.lpm import LargePhysicsModel, shape_profile  # noqa: E402
from pinneapple_neural.lpm_encoders import ENCODERS, build_encoder  # noqa: E402


def _nuvem(n: int = 200, d: int = 3, seed: int = 0):
    gerador = torch.Generator().manual_seed(seed)
    pontos = torch.randn(n, d, generator=gerador)
    normais = torch.nn.functional.normalize(torch.randn(n, d, generator=gerador), dim=-1)
    return pontos, normais


@pytest.mark.parametrize("nome", ENCODERS)
def test_every_representation_has_the_same_contract(nome):
    enc = build_encoder(nome, d=3, code=16).eval()
    pontos, normais = _nuvem()
    lote_p = torch.stack([pontos, pontos * 1.1, pontos * 0.9])
    lote_n = torch.stack([normais, normais, normais])
    with torch.no_grad():
        lote = enc(lote_p, lote_n)
        sozinho = enc(lote_p[0], lote_n[0])
    assert lote.shape == (3, 16)
    assert sozinho.shape == (16,)
    assert torch.allclose(lote[0], sozinho, atol=1e-4), "o corpo no lote tem de dar o mesmo código sozinho"


@pytest.mark.parametrize("nome", ENCODERS)
def test_every_representation_is_invariant_to_point_order(nome):
    """Embaralhar a nuvem não é mudar o corpo — e um código que muda com a ordem não representa o corpo.

    As três candidatas subamostram a nuvem, e subamostrar por índice faria a ordem decidir **quais** pontos entram. A
    ordem canônica (lexicográfica) é o que torna a invariância exata em vez de aproximada.
    """
    enc = build_encoder(nome, d=3, code=16).eval()
    pontos, normais = _nuvem()
    ordem = torch.randperm(pontos.shape[0])
    with torch.no_grad():
        original = enc(pontos, normais)
        embaralhado = enc(pontos[ordem], normais[ordem])
    assert torch.allclose(original, embaralhado, atol=1e-4), f"{nome} depende da ordem dos pontos"


@pytest.mark.parametrize("nome", ENCODERS)
def test_every_representation_sees_a_different_body(nome):
    """Uma representação que dá o mesmo código para corpos diferentes não representa nada."""
    enc = build_encoder(nome, d=3, code=16).eval()
    a, na = _nuvem(seed=0)
    b, nb = _nuvem(seed=1)
    with torch.no_grad():
        assert not torch.allclose(enc(a, na), enc(b, nb), atol=1e-3), f"{nome} não distingue dois corpos"


def test_the_padded_batch_gives_the_same_code_as_the_clean_one():
    """O preenchimento de um lote empacotado não pode entrar no código — é o que a máscara existe para garantir."""
    for nome in ("profile", "spectral", "graph"):
        enc = build_encoder(nome, d=3, code=16).eval()
        pontos, normais = _nuvem(120)
        lote_p = torch.zeros(1, 200, 3)
        lote_n = torch.zeros(1, 200, 3)
        lote_p[0, :120], lote_n[0, :120] = pontos, normais
        mascara = torch.zeros(1, 200, dtype=torch.bool)
        mascara[0, :120] = True
        with torch.no_grad():
            com_mascara = enc(lote_p, lote_n, mascara)
            limpo = enc(pontos, normais)
        assert torch.allclose(com_mascara[0], limpo, atol=1e-4), f"{nome} lê o preenchimento"


def test_the_topological_representation_notices_a_body_in_two_pieces():
    """O espectro do grafo é a representação da topologia: duas peças separadas têm de mover os autovalores.

    Um corpo em duas componentes tem dois autovalores nulos em vez de um, e é isso que a sonda de separação mede. Se
    esta propriedade não valesse, a sonda topológica não estaria medindo topologia nenhuma.
    """
    from benchmarks.lpm_encoder_probes import separacao

    enc = build_encoder("spectral", d=3, code=16).eval()
    pontos, normais = _nuvem(200)
    separado, nsep = separacao(pontos, normais, deslocamento=3.0)
    with torch.no_grad():
        inteiro_v = enc(pontos, normais)
        separado_v = enc(separado, nsep)
    assert not torch.allclose(inteiro_v, separado_v, atol=1e-3)


def test_the_shape_profile_has_one_width_for_every_size_of_cloud():
    """Um corpo minúsculo devolvia um perfil mais curto, e empilhar perfis de tamanhos diferentes quebrava."""
    grande = shape_profile(torch.randn(64, 3), torch.randn(64, 3))
    pequeno = shape_profile(torch.randn(2, 3), torch.randn(2, 3))
    assert grande.numel() == pequeno.numel() == 2 * 16 + 5


@pytest.mark.parametrize("nome", ENCODERS)
def test_the_model_accepts_every_representation(nome):
    modelo = LargePhysicsModel(dim=3, n_fields=1, n_params=2, encoder=nome, code=16, width=32, attn_layers=1)
    assert modelo.encoder == nome
    assert sum(p.numel() for p in modelo.geo.parameters()) > 0


def test_an_unknown_representation_fails_with_the_names_it_knows():
    with pytest.raises(ValueError, match="representação desconhecida"):
        build_encoder("transformer", d=3, code=16)


@pytest.mark.parametrize("d", (2, 3))
def test_every_representation_works_in_two_and_three_dimensions(d):
    """A largura do perfil de forma depende da dimensão, e o descritor 2-D tem uma coluna a menos.

    `shape_profile` devolve um vetor por eixo principal: dois numa nuvem 2-D, três numa 3-D. Um `profile` com a
    largura 3-D fixa quebrava no `pp_fin` — família 2-D — com "mat1 and mat2 shapes cannot be multiplied (32x36 and
    37x64)", e só no primeiro laço do treino, que é o pior lugar possível para descobrir.
    """
    enc = build_encoder("profile", d=d, code=16).eval()
    pontos, normais = _nuvem(n=150, d=d)
    with torch.no_grad():
        codigo = enc(pontos, normais)
    assert codigo.shape == (16,)
    assert enc.profile_dim == (2 * 16 + 4 + (1 if d >= 3 else 0))
