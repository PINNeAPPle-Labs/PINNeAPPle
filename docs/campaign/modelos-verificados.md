# Os sete modelos, verificados: divisão, semente, normalização, agrupamento e vazamento

Corte: **30/11/2026**. Fonte: `python -m benchmarks.lpm_model_audit --out ~/lpm-campaign`. É gerado do cartão, do
manifesto e do dataset em disco; nada aqui foi escrito à mão.

## O que a verificação faz

Nove checagens por família, cada uma com veredicto e o motivo em uma frase. Nenhuma delas precisa do modelo ajustado:
elas comparam o que o cartão **afirma** com o que o manifesto e o dataset **guardam**, e por isso rodam em segundos
sobre o acervo inteiro — o que permite tê-las como regressão em vez de auditoria manual.

| checagem | a pergunta | o defeito que pega |
|---|---|---|
| `split` | treino e teste partilham algum corpo? | divisão por desenho em vez de por corpo, o vazamento que parece generalização |
| `reproducible` | a divisão se refaz da regra declarada e dá as mesmas contagens? | o cartão que descreve uma divisão que ninguém consegue refazer |
| `declared_box` | a caixa declarada contém os valores que o manifesto guarda? | a caixa copiada errada, que desalinha normalização, alarme e cobertura |
| `seeds` | a semente do dataset e a do treino estão registradas? | o número que não se reproduz porque ninguém sabe de onde veio |
| `normalization` | o condicionamento gravado está em [0, 1]? | normalização esquecida, ou caixa estreita disfarçada de normalização |
| `grouping` | todo desenho de um corpo cai no mesmo lado? | quatro condições do mesmo corpo em lados opostos |
| `blind_geometry` | o corpo chega ao modelo, ou todos os corpos entram iguais? | o defeito do carro: nuvem idêntica e nenhum descritor |
| `leakage` | o teste travado ficou fora da validação e os corpos de refinamento fora do teste? | decisão lida no conjunto que depois foi publicado como evidência |
| `record` | o cartão traz tolerância, baseline e a régua do veredicto? | o erro publicado sem o número ao lado que o qualifica |

A divisão é **reconstruída**, não lida: a auditoria chama o `published_split` da família quando o dataset traz marcas e,
quando não traz, a mesma `_split_by_geometry` que o ajuste usa. Ler os marcadores do manifesto daria "bate" por
construção — o oposto de auditar.

## O resultado

| família | held-out | split | reprod. | caixa | sementes | normal. | agrup. | cega | vazam. | registro |
|---|---|---|---|---|---|---|---|---|---|---|
| `pp_airfoil` | 0,108 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `pp_car` | 0,130 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `pp_cavity_ghia` | 0,087 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `pp_fin` | 0,204 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `pp_nozzle` | 0,042 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `pp_reservoir_opm` | 0,157 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `pp_shift_wing` | 0,318 | ok | ok | **FALHA** | ok | **FALHA** | ok | ok | ok | ok |

Seis de sete passam. A sétima falha por um motivo nomeado, e as duas linhas vermelhas dela são o mesmo defeito.

## O defeito: a caixa declarada do `pp_shift_wing` não contém o acervo

A caixa declarada é a régua de três coisas ao mesmo tempo: a normalização do condicionamento (min-max pelos limites),
o escore de fora da faixa (a distância assinatura medida nessa mesma escala) e a cobertura publicada. Ela declarava:

| parâmetro | declarado | o acervo de 81 casos |
|---|---|---|
| `reynolds_mac_million` | 21,4 · 31,9 | **25,99 · 35,83** |
| `span_over_mac` | 7,987 · 9,666 | **5,893 · 9,810** |
| `alpha_deg` | 0,0204 · 3,9943 | 0,0177 · 3,9902 |

O Reynolds erra 44 % do vão e o span/mac erra 124 % — o acervo inteiro em cima do limite superior em um, e 2,1 unidades
abaixo do limite inferior no outro. A consequência medida: **51 dos 81 desenhos normalizavam para fora de [0, 1]** (o
span/mac ia a −1,247 e o Reynolds a 1,375). Os outros quatro parâmetros da família (`ar`, `sweep_c4_deg`, `mach`,
`alpha_deg`) batem com o acervo na casa decimal, o que mostra que a caixa foi montada a partir deste npz — só essas
duas colunas ficaram de uma leitura anterior.

Corrigido em `pinneapple_neural/lpm_shift_wing.py` com os limites medidos em `specs()`, e preso por
`tests/test_lpm_boxes.py`, que compara **toda família de dado real com o próprio acervo** e todo cartão de campanha em
disco com o seu manifesto. É a diferença entre corrigir e não voltar a acontecer.

Isto não é cosmético: o `pp_shift_wing` é a única família de comparação externa da campanha — a que serve de régua
para as outras — e é também a que tinha o pior alarme (`recall` 0,60 em `extrapolacao-e-cobertura.md`). Parte da
explicação estava aqui.

## A cauda: o p90 conta uma história que a média esconde

O erro médio esconde a forma da distribuição, e a razão entre o p90 e a média é um diagnóstico barato:

| família | desenhos de teste | média | p90 | p90 / média | descritores de corpo |
|---|---|---|---|---|---|
| `pp_airfoil` | 900 | 0,108 | **0,599** | **5,6** | nenhum |
| `pp_reservoir_opm` | 98 | 0,157 | 0,255 | 1,6 | três |
| `pp_nozzle` | 400 | 0,042 | 0,062 | 1,5 | nenhum |
| `pp_fin` | 300 | 0,204 | 0,261 | 1,3 | nenhum |
| `pp_shift_wing` | 14 | 0,318 | 0,400 | 1,3 | três |
| `pp_car` | 10 | 0,130 | 0,153 | 1,2 | dois |
| `pp_cavity_ghia` | 80 | 0,087 | 0,102 | 1,2 | nenhum |

Todas as famílias ficam entre 1,2 e 1,6 — uma cauda de distribuição normal —, menos o `pp_airfoil`, em **5,6**: um em
cada dez corpos held-out erra seis vezes a média. E o `pp_airfoil` é o que tem **novecentas formas distintas e nenhum
descritor de corpo**: a única coisa que diz ao modelo de que aerofólio se trata é a nuvem de pontos, lida por uma
média. É a mesma classe de defeito que o carro tinha, em menor grau porque ali a nuvem pelo menos muda de corpo para
corpo.

O experimento que isso nomeia — declarar descritores de forma (coeficientes CST, espessura, curvatura) para o
`pp_airfoil` e medir se o p90 cai — está na lista de candidatos, não no que foi feito.

## O que passou, e uma nota sobre a contagem de treino

`pp_reservoir_opm` e `pp_shift_wing` declaram, por escrito, que **validação entra no treino** depois que o ajuste
terminou (o número publicado é o do teste, que nenhuma decisão consultou). O cartão conta 441 e 67 desenhos de treino
onde o manifesto marca 343 e 53 — a diferença é exatamente a validação. A reconstrução confirma que é isso e não um
erro: a política declarada reproduz as contagens. É a diferença entre um número que parece errado e um número que está
documentado.

Nada foi encontrado em vazamento, agrupamento, sementes, geometria cega ou registro — inclusive no `pp_car`, que é o
caso onde o defeito existia e foi corrigido em 30/11 (a checagem `blind_geometry` existe para ele).

## A regressão

| arquivo | o que fixa |
|---|---|
| `tests/test_lpm_model_audit.py` | 9 testes: cada checagem quebra de propósito, uma de cada vez, e a checagem certa tem de acusar |
| `tests/test_lpm_boxes.py` | a caixa declarada de toda família real contém o seu acervo; todo cartão de campanha em disco contém o seu manifesto |
| `tests/test_lpm_extrapolation_audit.py` | 4 testes: a aritmética dos dois erros, da matriz de confusão e da cobertura |

Um teste que só confirma que o acervo atual passa não prova que a checagem funciona — prova que hoje está tudo bem. Por
isso os testes da auditoria **quebram o cartão de propósito**: contam a validação como treino, põem um corpo dos dois
lados, estreitam a caixa, compartilham a nuvem de pontos entre corpos e apagam a tolerância.

## Como regenerar

```
python -m benchmarks.lpm_model_audit --out ~/lpm-campaign --json ~/lpm-campaign/report/modelos.json
```

O JSON traz, por família, as nove checagens com veredicto e detalhe — e é o insumo do `docs/campaign/prontidao-lpm.md`
para o critério "código revisado" e "reprodutibilidade demonstrada".
