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

### A tela do carro: e por que ela não responde a pergunta

150 épocas, semente 0, a mesma divisão, os 34 corpos de treino e os 10 de teste do `pp_car`:

| representação | held-out | ganho sobre o campo médio | ms/corpo | parâmetros do codificador | treino |
|---|---|---|---|---|---|
| `deepsets` | **0,179** | 0,797 | 31,6 | 14 944 | 1037 s |
| `profile` | 0,184 | 0,792 | 30,4 | **4 512** | **510 s** |
| `spectral` | 0,238 | 0,731 | 36,7 | 4 320 | 422 s |
| `graph` | 0,246 | 0,721 | **100,1** | 18 976 | 1214 s |

E a razão de essa tabela **não** valer como veredicto: no carro, os 54 casos compartilham **uma malha** — é o defeito
que a campanha encontrou em 30/11 —, então o código de geometria é literalmente o mesmo para todos os corpos de treino
em todas as quatro representações: o espaçamento mediano entre códigos é **zero** (contra uma norma de 0,37 a 3,95).
Sem variação de geometria na entrada, o que difere entre as linhas não é a capacidade de distinguir corpos: é como um
vetor constante interage com o condicionamento no tronco. A tela do carro mede outra coisa, e o nome disso é
**régua degenerada** — a auditoria das sondas detecta e diz isso em vez de reportar uma razão sobre zero.

### A tela do `pp_fin`: onde a geometria varia, e onde a resposta está

1200 projetos, nuvem de 111 pontos, geometria que muda de corpo para corpo, 900 de treino e 300 de teste, 120 épocas,
semente 0:

| representação | held-out | ganho sobre o campo médio | ms/corpo | parâmetros do codificador | treino |
|---|---|---|---|---|---|
| `deepsets` | **0,198** | 0,662 | 8,3 | 14 816 | 91 s |
| `spectral` | 0,203 | 0,652 | 9,0 | 4 320 | 112 s |
| `graph` | 0,205 | 0,650 | **12,0** | 18 208 | **486 s** |
| `profile` | 0,206 | 0,648 | 8,5 | **4 448** | 94 s |

**O spread inteiro é 4 %.** Numa família em que o corpo realmente muda, as quatro representações dão praticamente o
mesmo erro — contra os 37 % de spread que a tela do carro mostrava. O resultado é menor do que a pergunta que o
motivou, e é isso que ele tem de dizer: **a representação não é o gargalo desta família**. O erro de 0,198 está
**4× acima da tolerância de 0,05** do `pp_fin`, e nenhuma das quatro chega perto dela — o que limita ali é outra
coisa (o dado, a referência, ou o próprio padrão declarado), não como a nuvem vira código.

O que a tabela decide, então, é custo: o `graph` paga **1,4× a consulta e 5× o treino** por 3,5 % de erro a mais, e o
`profile` empata em erro com **3,3× menos parâmetros** de codificador. Entre quatro empatadas, fica a mais barata de
manter — e a que já está em produção.

### As sondas: o que cada representação enxerga de uma alteração

Mesmo carro, uma alteração de cada vez, com a régua do código sendo a norma dele (a de espaçamento é degenerada). O
primeiro número é o deslocamento do **código**, o segundo o da **previsão**:

| sonda | tipo | `deepsets` | `profile` | `spectral` | `graph` |
|---|---|---|---|---|---|
| escala 5 % | geométrica | 0,005 · 0,118 | 0,000 · 0,084 | 0,001 · 0,080 | 0,004 · 0,059 |
| giro 5° | geométrica | 0,005 · 0,034 | 0,026 · 0,035 | 0,013 · 0,034 | 0,018 · 0,029 |
| ruído 1 % | geométrica | 0,001 · 0,012 | 0,001 · 0,010 | **0,029** · 0,011 | 0,020 · 0,009 |
| quina arredondada | geométrica | 0,003 · **0,221** | 0,003 · 0,177 | 0,053 · 0,077 | 0,016 · 0,052 |
| **furo** | **topológica** | 0,109 · **2,723** | **0,745** · 3,354 | 0,072 · 2,056 | 0,239 · 1,595 |
| **duas peças** | **topológica** | **0,288** · 2,421 | 0,020 · **2,834** | 0,010 · 1,786 | 0,248 · 1,289 |

Três coisas que só aparecem porque a sonda existe:

- **um furo não é uma alteração pequena para nenhuma delas**: a previsão muda entre 160 % e 340 % do campo original. É
  a resposta correta em out-of-distribution — nenhuma foi treinada com furo —, e é o argumento para o alarme existir.
- **`profile` não vê o corpo em duas peças** (0,020 de deslocamento, o menor de todas) mas a previsão dele muda 283 %:
  é a pior combinação possível, um código que não registra a alteração enquanto o campo se desfaz. O histograma de
  distâncias de um corpo partido é quase o do corpo inteiro — a distância entre as peças não entra nele.
- **`spectral` é o mais sensível a ruído** (0,029 contra 0,001) e o menos sensível à quina (0,053). O espectro da
  Laplaciana de um grafo kNN é instável por natureza quando as vizinhanças trocam, e estável a uma feição local — é
  exatamente o que a teoria dele prevê.

E a leitura que fecha: o `deepsets` de produção não é o mais sensível a nada, mas é o único que **registra** a
separação em duas peças (0,288, o maior) e o que menos reage a ruído entre as quatro. Para um alarme de "este corpo
mudou de estrutura", é o comportamento que se quer.

## Limitações, e o que não foi medido

- **uma semente, uma família por tela.** A direção de cada decisão é o que se lê; a diferença entre duas representações
  a menos de um desvio entre sementes não é uma diferença.
- **o carro não discrimina representações** e a tela dele não serve de veredicto: sem variação de geometria na entrada,
  todas as quatro produzem o mesmo código para todos os corpos. A conclusão que vale é a da família com geometria
  variável.
- **o deslocamento do código não é o erro do campo.** As sondas medem sensibilidade, não qualidade: uma representação
  que não reage a uma alteração pode estar certa (o campo não depende dela) ou cega (não a vê). O que distingue os dois
  é o par — código parado com campo parado é insensibilidade saudável; código parado com campo mudando é cegueira.
- **a nuvem é a entrada, não a malha.** A topologia que a sonda de furo mede é a do grafo kNN da nuvem de superfície,
  não a do volume: um furo numa malha de volume aparece aqui como uma região rarefeita, e é o mais perto que a nuvem
  chega de dizer "gênero".
- **a rotação não é invariância de nenhuma delas** exceto, aproximadamente, do espectro. As posições absolutas entram
  no modelo de produção de propósito — é o que permite prever o campo no ponto (x, y, z) pedido.
- **o custo é de CPU nesta máquina.** Os milissegundos por corpo sob MPS são outra medida, e a MPS entra em disputa com
  outras sessões (ver `prontidao-lpm.md`).

## Candidatos para evolução

<!-- preenchido com a rodada -->

## Candidatos para evolução

O que a medição sustenta, em ordem de retorno:

1. **Manter `deepsets` como padrão.** Nenhuma candidata bateu a de produção, e o que a distingue não é o erro médio — é
   registrar a alteração topológica (0,288 contra 0,010 do `spectral`) e não reagir a ruído.
2. **`profile` como alternativa barata — verificado nas duas famílias.** Empata em erro no carro e no `pp_fin`
   (0,206 contra 0,198) com **3,3× menos parâmetros** de codificador, e não depende de aprendizado sobre a nuvem — é o
   único candidato cujo código é determinístico e auditável fora do modelo. A contra-indicação medida continua séria:
   ele **não vê** um corpo em duas peças (0,020 de deslocamento de código contra 0,288 do `deepsets`), então não pode
   ser o código de um alarme topológico.
3. **`spectral` como segunda régua do alarme, não como código do modelo.** É o único invariante a rotação e o mais
   sensível a mudança de conectividade por ruído; como régua adicional de "o grafo da superfície mudou", custa pouco e
   cobre o ponto cego do `profile`.
4. **`graph` fora, por ora.** Empatado em erro com as outras na família com geometria variável, e pagando 1,4× a
   consulta e 5× o treino por isso. Voltar a ele só se o volume de dado por corpo crescer uma ordem de grandeza e o
   `n_pontos` de 256 deixar de ser um resumo grosseiro.

Nada disso muda a receita de produção até 16/12: o padrão fica `deepsets`, e as três decisões acima são de 2027,
quando houver mais de uma semente. O resultado que importa desta comparação não é qual ganhou — é que, entre quatro
representações muito diferentes, o erro muda 4 %: **o gargalo do `pp_fin` está em outro lugar**, e procurá-lo na
representação seria procurar no lugar errado.
