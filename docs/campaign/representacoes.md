# As representações de geometria: o que cada uma enxerga, e o que isso custa

Corte: **30/11/2026**. Fontes: `python -m benchmarks.lpm_encoder_compare` e `python -m benchmarks.lpm_encoder_probes`.
Nenhum número aqui foi escrito à mão.

## Por que comparar

O modelo condiciona o campo em duas coisas: o ponto de operação e o corpo. O corpo chega por uma nuvem de pontos com
normais, e como essa nuvem vira código é uma decisão de representação — a campanha a tomou por herança, com a DeepSets
da primeira versão, e nunca a mediu contra alternativas. Este documento mede.

Quatro candidatas, em `pinneapple_neural/lpm_encoders.py`, todas com o mesmo contrato (`(points, normals, mask=None)` →
`(B, code)`), o que faz a comparação ser entre representações e não entre pipelines:

| representação | o que vê | o que não vê | custo |
|---|---|---|---|
| `deepsets` | uma MLP por ponto, média e máximo: a superfície como distribuição de vizinhanças locais | **arranjo**: uma média sobre pontos não distingue três aletas de nove se a área for a mesma | o mais barato |
| `profile` | o descritor determinístico de `shape_profile` (histograma D2, eixos principais, orientação das normais), projetado | posição local; dois corpos com o mesmo histograma dão o mesmo código | sem aprendizado sobre a nuvem |
| `spectral` | o espectro da Laplaciana normalizada do grafo kNN: conectividade, componentes, difusão | onde a feição está no corpo | `O(n²)` no grafo |
| `graph` | duas camadas de passagem de mensagem: vizinhança **com posição** | nada local, mas paga por isso | o mais caro |

## O que a comparação mede, e por quê

- **held-out** — o erro relativo L2 nos corpos que o treino não viu, a mesma régua do cartão de produção;
- **distância ao baseline de campo constante** — um erro de 0,13 é bom ou ruim conforme o baseline esteja em 0,14 ou
  0,90; sem esse divisor, a comparação entre representações é entre números soltos;
- **milissegundos por corpo** — `graph` custa `O(n²)` e a DeepSets é a mais barata: uma representação que melhora 5 %
  e custa 10× a consulta é uma decisão, não um ganho;
- **parâmetros do codificador** — erro melhor com quatro vezes mais parâmetros é capacidade, não representação.

O orçamento da tela é curto de propósito (150 épocas, uma semente): a pergunta é a **direção** de cada decisão, e uma
tela que roda em minutos se repete quando a receita mudar. O número que vale para 2027 é o do cartão de produção, com
o orçamento dele.

## As sondas: forma e topologia

O erro de held-out diz que a representação aprendeu o corpo que viu. Não diz o que ela faz quando o corpo muda um
pouco — nem quando muda de **estrutura**. Seis alterações, cada uma mexendo em uma coisa:

| sonda | tipo | o que faz |
|---|---|---|
| `escala` | geométrica | o corpo 5 % maior, em torno do centróide |
| `giro` | geométrica | 5° em torno de z, normais girando junto |
| `ruido` | geométrica | 1 % do espaçamento típico, em ruído |
| `chanfro` | geométrica | os 10 % de pontos mais próximos de uma quina vão para o plano do centróide |
| `furo` | **topológica** | 8 % dos pontos removidos em volta de um lugar: a vizinhança rarefaz, o grafo ganha fronteira |
| `separacao` | **topológica** | metade do corpo deslocada: o grafo passa a ter duas componentes |

Duas respostas por sonda, cada uma na sua régua:

- **Δcódigo** — o deslocamento do código de geometria dividido pelo **espaçamento típico entre os corpos de treino**.
  Sem esse divisor, 0,3 não quer dizer nada; com ele, quer dizer "isto é um terço do que separa dois corpos";
- **Δcampo** — o erro relativo L2 da previsão contra a previsão no corpo original.

## O que os números dizem

<!-- preenchido com a rodada; ver o JSON em ~/lpm-encoders/report e ~/lpm-campaign/report -->

## Limitações, e o que não foi medido

- **uma semente, uma família por tela.** A direção de cada decisão é o que se lê; a diferença entre duas representações
  a menos de um desvio entre sementes não é uma diferença.
- **a nuvem é a entrada, não a malha.** A topologia que a sonda de furo mede é a do grafo kNN da nuvem de superfície,
  não a do volume: um furo numa malha de volume aparece aqui como uma região rarefeita, e é o mais perto que a nuvem
  chega de dizer "gênero".
- **a rotação não é invariância de nenhuma delas** exceto, aproximadamente, do espectro. As posições absolutas entram
  no modelo de produção de propósito — é o que permite prever o campo no ponto (x, y, z) pedido.
- **o custo é de CPU nesta máquina.** Os milissegundos por corpo sob MPS são outra medida, e a MPS entra em disputa com
  outras sessões (ver `prontidao-lpm.md`).

## Candidatos para evolução

<!-- preenchido com a rodada -->
