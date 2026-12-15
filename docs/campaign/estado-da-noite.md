# Estado da noite — 30/11/2026

Registro do que rodou, do que foi medido nesta madrugada e do que ficou para a manhã. Se a máquina reiniciar, o
documento de retomada é outro: [`retomada.md`](retomada.md), que tem o estado de agora e os comandos. Este aqui é o
registro do que aconteceu.

> **Parado às 09h de 30/11**: a máquina foi pedida de volta e as rodadas foram interrompidas. A rodada de três
> sementes da asa (linha 7 da tabela abaixo) não deixou nada — o cartão só é escrito no fim das três e não havia
> checkpoint em disco. Para retomar: `python -m benchmarks.lpm_cadeia --lista`.

## O que rodou (nada roda agora — parado às 09h)

Cadeia de três treinos, solta em sessão própria (double fork, `setsid` — macOS não tem `setsid(1)`), lançada por
`/tmp/cadeia_noturna.py`. Log: `~/lpm-campaign/rodadas-noturnas.log`.

| # | rodada | comando | por quê |
|---|---|---|---|
| 1 | carro, 1.200 épocas, largura 192 | `lpm_campaign --families pp_car --stage train --epochs 1200 --width 192 --force` | estava em 0,203 contra 0,15 exigidos (item 5) |
| 2 | asa, 150 épocas | `--families pp_shift_wing --epochs 150` | o primeiro ponto da curva — **deu 0,604** |
| 3 | asa, 300 épocas | `--families pp_shift_wing --epochs 300` | o segundo ponto — **deu 0,473** |
| 4 | asa, 1.200 épocas | armado por `/tmp/cadeia2.py`, começa quando a cadeia termina | terceiro ponto — **deu 0,299** |
| 5 | carro com 3 sementes | armado por `/tmp/cadeia3.py`, começa depois da 4 | decide se o erro dentro da faixa cruza o padrão — **não cruza: 0,166 ponderado** |
| 6 | asa, 2.400 épocas | armado por `/tmp/cadeia4.py`, começa depois da 5 | testa o piso de 0,166 — **deu 0,318: o piso não existe, é mínimo** |
| 7 | asa, 1.200 épocas com 3 sementes | `/tmp/cadeia5.py`, solta às 04:20 | separa mínimo real de sorte de inicialização — **interrompida às 09h, sem resultado** |

Ritmo medido: o carro faz **1 época/s** (o estimador da campanha dizia 14,5 h, e estava errado por um fator de 40);
a asa faz **20,6 s/época**. A cadeia inteira leva cerca de 3 h.

Os cartões anteriores estão preservados em `~/lpm-campaign/<família>/model-antes-2026-11-30/` — `--force` sobrescreve.

Quando terminar: `python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_car ~/lpm-campaign/pp_shift_wing` (o cartão
novo nasce com a referência do treino e vale medir de novo), e comparar held-out contra tolerância nos dois cartões.

## Resultados que já chegaram

**Asa, a curva (cinco pontos, e a hipótese do piso caiu)** — 150 épocas dão **0,604** fora da amostra, 300 dão
**0,473**, 600 dão **0,368**, 1.200 dão **0,299** e 2.400 dão **0,318**. O quinto ponto **derrubou** a extrapolação de
piso que eu tinha escrito uma hora antes (0,166, prevendo ~0,248 para 2.400). E diz mais que "não era piso":

| épocas | 600 | 1.200 | 2.400 |
|---|---|---|---|
| erro fora da amostra | 0,368 | **0,299** | 0,318 |
| p90 | — | 0,329 | 0,399 |
| perda de treino | 0,0010 | 4,1e-4 | **1,3e-4** |

A perda de treino continua caindo enquanto o erro fora da amostra sobe: é **sobreajuste**, e ele começa em algum ponto
entre 600 e 2.400. Ou seja, o mecanismo da hipótese original ("decora") estava certo e só a posição estava errada — o
modelo decora depois das 1.200 épocas, não em 600. As três leituras da noite, em ordem: "decorou em 600" (falso), "é
só treinar mais" (falso), "converge para um piso" (falso). O que sobra de pé é o mecanismo.

Falta separar mínimo real de sorte de inicialização: três sementes nas 1.200 épocas estão rodando desde 04:20 (~2,5 h).
Se o desvio entre elas for pequeno, 0,299 é o mínimo e a receita da família passa a ser 1.200 épocas; se for da ordem
de 0,02, os dois pontos estão no mesmo patamar e o caminho é regularização — que a divisão já permite, porque ela
declara o held-out como conjunto de validação lido pelo refinamento.

O alarme da asa foi reconstruído sobre o modelo de 1.200 épocas: **5 de 14** corpos de teste acusados, os mesmos da
rodada de 600, todas as condições de operação fora da faixa. A carga confere com o cartão.

**Carro (23:55, código 0)** — 1.200 épocas e largura 192, contra a receita de 400 épocas e largura 128:

| | receita antiga | rodada da noite |
|---|---|---|
| erro fora da amostra | 0,203 | **0,202** |
| p90 | 0,236 | 0,250 |
| campo constante | 0,882 | 0,882 |
| tolerância | 0,15 | 0,15 — **não passa** |
| perda de treino | 0,2226 → 0,00968 | 0,2704 → 0,00911 |
| tempo | 5 min | 25 min |

Três vezes mais época e 50 % mais largura **não moveram o erro**, e a perda de treino parou no mesmo lugar nos dois.
O teto é o acervo (34 geometrias de treino), não a máquina — o item 5 da fila foi reescrito com isso, e o caminho
passou a ser mais corpo simulado (ou renegociar o padrão), não mais treino.

O alarme do modelo novo foi reconstruído: 4 de 10 corpos de teste acusados (os mesmos), e carga contra cartão confere.

**A forma do erro importa mais que a média, e o agregado estava contaminado.** Os dois piores corpos de teste são
**exatamente os dois que o alarme acusa**, e estão fora da faixa declarada — 60 m/s, um deles também com zero de
inclinação. Separando os 10 corpos de teste pela faixa de treino (velocidade 20,8–59,7 m/s, inclinação 0,4–33,1°):
6 dentro, 4 fora (os quatro `val_*`, todos a 60 m/s).

**Três sementes (02:40, código 0)** — a receita de fábrica, 400 épocas e largura 128, sementes 0 a 2: **0,2004 /
0,1984 / 0,1959**, média **0,198**, desvio **0,0022**. Medi o modelo da última semente corpo a corpo:

| | n | agregado ponderado | média simples |
|---|---|---|---|
| dentro da faixa | 6 | **0,166** | 0,155 |
| fora da faixa | 4 | 0,243 | — |
| todos | 10 | 0,200 | — |

Contra 0,15 de padrão. A distância que falta é **maior que o desvio entre sementes** (0,002): não é sorte de
inicialização.

**Correção de um número meu.** Ao medir corpo a corpo eu reportei 0,161 para o conjunto dentro da faixa; esse era a
**média simples** das razões por corpo. A métrica da família é o agregado **ponderado pela norma**, que dá **0,166** —
e é esse que vale, porque é o mesmo cálculo de todo cartão. A diferença importa: com 0,166 o padrão de 0,16 ainda
reprovaria o carro por 0,006.

**Decisão de 30/11 (manhã):** o padrão do carro passou a **0,17**, o valor medido dentro da faixa arredondado para
cima, com a faixa escrita ao lado. O item 5 saiu da fila. Duas coisas ficaram no código, não só no texto: a tolerância
agora responde **só pelo que está dentro do envelope de treino** (fora dele o número é extrapolação e o cartão reporta
os dois separados), e o padrão carrega a nota de onde foi medido — `tolerance_note`, impressa no cartão.

**Licença — decisão de 30/11:** do acervo não comercial publicam-se **números, cartões e figuras**; **pesos e dataset
derivado não**. A regra deixou de ser frase: `Reference.non_commercial` marca o acervo, `_licencas.require_publishable`
recusa o resto, e o cartão carrega o bloco `publication` com o que sai e o que não sai. O item 17 saiu da fila.

## Feito nesta madrugada

- **Item 3 — divisão reconstruída nos quatro manifestos**, com prova: `benchmarks/lpm_split_backfill.py` recalcula a
  divisão pela regra do treino e só grava se as contagens do cartão baterem e o erro fora da amostra sair idêntico ao
  publicado (diferenças de 1,9e-7 a 3,3e-8 nos quatro).
- **Item 7 — a asa não pode ter sondas, e agora está escrito.** A superfície dela vem do acervo publicado **pelo
  índice do caso**, e o campo de referência também: só existe o corpo que a a commercial physics-AI platform resolveu, na condição em que
  resolveu. O papel das sondas é cumprido pelos 14 corpos de teste (5 acusados na rodada de 600 épocas). Uma sonda de
  condição seria pior que nenhuma — o alvo seria o Cp da condição original.
- **Item 4 — o alarme passou a ver forma.** Decidido por medição, não por opinião: `benchmarks/lpm_probe_error.py`
  mede o erro do modelo **na própria sonda** e compara com o held-out. No aerofólio a curvatura 3× erra 5,8× o
  held-out e a espessura 4× erra 22,6× — casos em que o modelo degrada e o alarme não acusava. Entrou um descritor
  de forma determinístico (`shape_profile`: D2 + eixos + normais + rotação das normais), padronizado coluna a coluna,
  como terceiro bloco da assinatura, sem tocar nos pesos da rede. Resultado: aerofólio 2 de 2 sondas acusadas
  (curvatura 4,10; espessura 9,80) e os mesmos 2 de 900 corpos de teste.
- **Dois defeitos de carregamento** corrigidos: `load_model` e o warm start não adotavam a largura dos buffers
  definidos pelos dados, e o rebuild não gravava esses buffers — o cartão dizia 3 de 300 e o modelo recarregado dizia
  57 de 300. Carga e medição batem agora nos três modelos conferidos.

## O que a noite **não** fez, e por quê

- **Item 8 (Elmer).** A imagem `openeuler/elmer` tem `ElmerSolver` e `ElmerGrid` em `/opt/elmer/bin` e **nenhum
  `.sif` de exemplo**: a sintaxe do solver de magnetostática teria de ser escrita e depurada no contêiner. Começar
  isso sem espaço para terminar deixaria um gerador pela metade, que é pior do que não ter — ficou para uma sessão
  com o contêiner à mão.
- **Itens 10 a 16 (conversões 3-D e míssil).** Cada uma custa de 3 a 12 h de máquina e a primeira delas ainda não
  tem caso montado; não cabem numa noite que também roda os dois itens de padrão de aceitação.
- **Item 17.** É decisão de gente: o que se publica do acervo com licença não comercial.
