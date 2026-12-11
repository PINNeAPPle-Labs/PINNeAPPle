A fábrica de datasets existe: um espaço de projeto entra, um plano reprodutível sai com a proveniência junto (#2023,
#2025). `pinneapple_data.factory` tem três peças e um comando. O espaço de projeto declara parâmetros com faixa
(inclusive escala logarítmica), tipo e unidade, e as restrições que fazem um projeto ser válido; a amostragem é o
Sobol' embaralhado do SciPy (ou latin hypercube), semeado — a mesma semente dá os mesmos projetos em qualquer máquina.
Os candidatos que uma restrição recusa são contados e o motivo é guardado, os duplicados caem por um hash estável da
geometria, e uma amostra que não chega ao `n` pedido levanta erro dizendo quantos foram recusados, por qual restrição,
em vez de devolver uma lista mais curta que viraria um dataset mais curto sem aviso.

A escolha do solver é uma matriz de capacidades por backend (OpenFOAM, FEniCSx, CalculiX, OPM Flow e as análises de
forma fechada) e um ranking determinístico e explicável: cada candidato é barrado pelos impedimentos e pontuado pelas
preferências declaradas, com a frase de cada ponto e de cada recusa na própria resposta — nada de modelo no meio. Uma
fidelidade abaixo da pedida é impedimento, não desconto. Sobra sempre a escolha e o *fallback* mais barato, e um
pedido que ninguém atende volta nomeando a recusa de cada um. O `plan` não roda solver: ele decide o que vai ser
rodado, escreve a tabela de projetos em CSV e grava o manifesto versionado (`pinneapple.dataset_factory/1`) com o
SHA-256 de cada artefato, o `digest()` do pedido e o ranking inteiro — `verify()` refaz o hash de tudo e diz o que
sumiu ou mudou.

As licenças andam com o espaço: `pipe` e `fin` são Apache-2.0, e o disco perfurado — a família geométrica do
`kiokoio/kioko-discs`, agora amostrada sobre faixas nossas — é CC-BY-NC-4.0, com a atribuição embutida e a recusa de
uso comercial antes de qualquer projeto ser sorteado. Guia em `docs/guides/dataset_factory.md`.
