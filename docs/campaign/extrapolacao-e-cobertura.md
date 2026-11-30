# Extrapolação: os dois erros, o alarme e a cobertura da caixa

Corte: **30/11/2026**. Fonte: `python -m benchmarks.lpm_extrapolation_audit --out ~/lpm-campaign`. É gerado dos
cartões e dos manifestos em disco; nenhum número aqui foi escrito à mão.

## Por que separar

O erro do held-out mistura duas perguntas diferentes. "O modelo acerta onde eu olhei" é interpolação: o corpo e a
condição estão dentro do que o treino cobriu. "O modelo acerta onde eu **não** olhei" é extrapolação, e é outra
afirmação — às vezes verdadeira, nunca garantida. Um único número agregado não distingue as duas, e a média das duas
pode parecer boa escondendo que uma delas é ruim.

O rótulo não é escolha de ninguém: um desenho extrapola quando algum parâmetro dele cai fora do mínimo/máximo que o
**treino** cobriu. É a mesma régua de `remember_training_set`, reconstruída do manifesto.

## O que os sete modelos dizem

O erro de cada lado é o **L2 agrupado** — `sqrt(Σ erro² / Σ norma²)`, a mesma conta de `evaluate`, e o número que o
cartão publica. A coluna "média" é a média dos erros **por desenho**, que é outra coisa: ela dá o mesmo peso a um corpo
de alvo pequeno, onde qualquer desvio é um erro relativo grande. No `pp_airfoil` as duas são 0,107 e 0,257 para o mesmo
modelo, e no `pp_fin` a relação se inverte (0,204 e 0,140) — publicar uma sem dizer qual é publicar um número que
ninguém consegue comparar com o do cartão.

| família | interpolação (n · agrupado · média) | p90 | extrapolação (n · agrupado) | TP | FN | FP | recall | cobertura |
|---|---|---|---|---|---|---|---|---|
| `pp_airfoil` | 898 · **0,107** · 0,257 | 0,599 | 2 · 0,798 | 2 | 0 | 0 | 1,00 | 1,00 |
| `pp_car` | 6 · 0,133 · 0,131 | 0,153 | 4 · 0,126 | 4 | 0 | 0 | 1,00 | 0,79 |
| `pp_cavity_ghia` | 79 · 0,085 · 0,084 | 0,102 | 1 · 0,264 | 1 | 0 | 0 | 1,00 | 0,99 |
| `pp_fin` | 300 · **0,204** · 0,140 | 0,261 | — | 0 | 0 | 3 | — | 1,00 |
| `pp_nozzle` | 399 · 0,042 · 0,039 | 0,062 | 1 · 0,039 | 1 | 0 | 0 | 1,00 | 1,00 |
| `pp_reservoir_opm` | — | — | 98 · 0,157 | 98 | 0 | 0 | 1,00 | 0,48 |
| `pp_shift_wing` | 9 · 0,331 · 0,338 | 0,469 | 5 · 0,296 | 3 | **2** | 4 | **0,60** | 0,80 |

TP/FN/FP são do **alarme** contra o rótulo: verdadeiro positivo é acusar quem extrapola, falso negativo é deixar
passar, falso positivo é acusar quem estava coberto. A linha do `pp_shift_wing` é a do modelo **anterior** à correção
da caixa declarada (ver `modelos-verificados.md`): o reajuste com a caixa certa está em curso.

## O que os números dizem, sem enfeite

- **Cinco dos sete alarmes estão calibrados** (recall 1,00): nenhuma extrapolação passou em silêncio.
- **`pp_shift_wing` erra dos dois lados**: deixa passar 2 dos 5 desenhos que extrapolam (recall 0,60) **e** acusa 4 dos
  9 que estavam cobertos. É a única família da comparação externa, e é justamente a que o cartão declara com
  `probes_total: 0` (ela não define sondas próprias). Este é o buraco a fechar: a família que serve de régua externa é
  a que tem o alarme mais fraco — e a caixa declarada dela estava errada (ver `modelos-verificados.md`), o que
  desalinha justamente o escore que o alarme usa.
- **`pp_fin` tem três falsos positivos** e nenhuma extrapolação no teste. Acusar um desenho coberto ensina quem usa o
  alarme a ignorá-lo; três em trezentos é 1 % — mas vale ver o que eles são. Os três estão a 1,64 contra limiar 1,5, ou
  seja, raspando, e **um deles erra 0,434** quando a família inteira está em 0,204: para a
  pergunta que importa em produção — "vou errar aqui?" — o alarme acertou naquele. O rótulo de extrapolação é sobre a
  caixa do treino, e um corpo dentro da caixa pode ser difícil por outro motivo. As duas contas medem coisas
  diferentes: `recall` mede cobertura do espaço de projeto, e a taxa de falso positivo medida no erro mediria risco.
- **O erro de extrapolação não é sempre pior.** Em `pp_car` (0,126 contra 0,133) e `pp_nozzle` (0,039 contra 0,042)
  extrapolar custa o mesmo que interpolar; em `pp_airfoil` custa **7,5×** no número do cartão (0,798 contra 0,107) e
  3× na média por desenho (0,798 contra 0,257) — a diferença entre essas situações é o que um único número agregado
  escondia. Vale a ressalva do tamanho: são **dois** desenhos de extrapolação no aerofólio, e dois desenhos não fazem
  uma distribuição.
- **`pp_reservoir_opm` é todo extrapolação** (98 de 98): as entradas de teste são passos de tempo fora do que o treino
  viu, e o erro de 0,157 é um erro de extrapolação inteiro, não uma média.

## A cobertura da caixa

`covered_fraction` é o vão que o treino cobriu sobre o vão que a família declara, por parâmetro; `box_fraction` é o
produto (a fração do volume). Pressão e vazão ficam destacadas no JSON, em `coverage.pressure_and_flow`.

Duas famílias não cobrem a caixa que anunciam: `pp_reservoir_opm` **0,48** e `pp_car` **0,79** — no carro porque o
acervo publicado não preenche os cantos da caixa (as 4 condições a 60 m/s são justamente as de teste). Isso não é
defeito do pipeline, mas muda o que se pode prometer: um modelo daquela família vale onde foi treinado, e o cartão
passa a ter o número.

A cobertura é medida na escala da caixa declarada, e isso a torna refém dela: uma caixa estreita faz a cobertura
parecer uma coisa que não é. O `pp_shift_wing` declarava Reynold de 21,4 a 31,9 milhões e span/mac de 7,987 a 9,666
para um acervo de 26,0 a 35,8 e 5,893 a 9,810 — a caixa errada que a auditoria dos modelos (`modelos-verificados.md`)
encontrou e que foi corrigida em `pinneapple_neural/lpm_shift_wing.py`. **A linha do `pp_shift_wing` nesta tabela é
anterior à correção**: os 0,83 de cobertura e o `recall` 0,60 saíram de uma normalização que punha 51 dos 81 desenhos
fora de [0, 1], e a tabela é regerada depois do reajuste.

## Como regenerar

```
python -m benchmarks.lpm_extrapolation_audit --out ~/lpm-campaign --json ~/lpm-campaign/report/extrapolacao.json
```

O JSON traz, por família, os dois erros, a matriz de confusão, o recall, a taxa de falso positivo, a cobertura por
parâmetro e o desenho a desenho com o rótulo e o escore do alarme.
