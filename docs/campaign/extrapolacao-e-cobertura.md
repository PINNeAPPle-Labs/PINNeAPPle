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

| família | interpolação (n, erro) | extrapolação (n, erro) | TP | FN | FP | recall | cobertura da caixa |
|---|---|---|---|---|---|---|---|
| `pp_airfoil` | 10 · 0,257 | 2 · 0,794 | 2 | 0 | 0 | 1,00 | 1,00 |
| `pp_car` | 6 · 0,131 | 4 · 0,122 | 4 | 0 | 0 | 1,00 | 0,79 |
| `pp_cavity_ghia` | 39 · 0,084 | 1 · 0,264 | 1 | 0 | 0 | 1,00 | 0,99 |
| `pp_fin` | 12 · 0,140 | — | 0 | 0 | 3 | — | 1,00 |
| `pp_nozzle` | 39 · 0,039 | 1 · 0,039 | 1 | 0 | 0 | 1,00 | 1,00 |
| `pp_reservoir_opm` | — | 98 · 0,170 | 98 | 0 | 0 | 1,00 | 0,48 |
| `pp_shift_wing` | 11 · 0,304 | 5 · 0,242 | 3 | **2** | 0 | **0,60** | 0,83 |

TP/FN/FP são do **alarme** contra o rótulo: verdadeiro positivo é acusar quem extrapola, falso negativo é deixar
passar, falso positivo é acusar quem estava coberto.

## O que os números dizem, sem enfeite

- **Cinco dos sete alarmes estão calibrados** (recall 1,00): nenhuma extrapolação passou em silêncio.
- **`pp_shift_wing` tem dois falsos negativos** — o alarme deixa passar 2 dos 5 desenhos que extrapolam. É a única
  família da comparação externa, e é justamente a que o cartão declara com `probes_total: 0` (ela não define sondas
  próprias). Este é o buraco a fechar: a família que serve de régua externa é a que tem o alarme mais fraco.
- **`pp_fin` tem três falsos positivos** e nenhuma extrapolação no teste. Acusar um desenho coberto ensina quem usa o
  alarme a ignorá-lo; três em três denominadores de 300 é 1 % — mas vale ver o que eles são. Os três estão a 1,64
  contra limiar 1,5, ou seja, raspando, e **um deles erra 0,434** quando a família inteira está em 0,140: para a
  pergunta que importa em produção — "vou errar aqui?" — o alarme acertou naquele. O rótulo de extrapolação é sobre a
  caixa do treino, e um corpo dentro da caixa pode ser difícil por outro motivo. As duas contas medem coisas
  diferentes: `recall` mede cobertura do espaço de projeto, e a taxa de falso positivo medida no erro mediria risco.
- **O erro de extrapolação não é sempre pior.** Em `pp_car` (0,122 contra 0,131) e `pp_nozzle` (igual), extrapolar
  custa o mesmo que interpolar; em `pp_airfoil` custa **3×** (0,794 contra 0,257). A diferença entre essas duas
  situações é o que o número agregado escondia.
- **`pp_reservoir_opm` é todo extrapolação** (98 de 98): as entradas de teste são passos de tempo fora do que o treino
  viu, e o erro de 0,170 é um erro de extrapolação inteiro, não uma média.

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
