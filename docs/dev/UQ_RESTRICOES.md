# Incerteza sob restrição física: hard, soft, e o que cada estimador realmente entrega

Pergunta: **um modelo com restrição física dura é mais confiável do que um com restrição mole, e a incerteza
estimada percebe isso?** Este documento responde com números medidos, não com as suposições que motivaram a
pergunta.

Corte: **11/12/2026**. Fonte: `run_benchmark(...)` para os dois casos manufacturados, gravado bloco a bloco em JSON
(`BenchmarkResult.to_dict()`, um arquivo por caso × restrição). Nenhum número aqui foi escrito à mão: as tabelas são
geradas dos JSONs por um script que só formata. O caminho curto para reproduzir é
`python examples/constraint_uncertainty/run.py`, que roda o caso 1-D com orçamento pequeno e grava o manifesto.

## 1. O protocolo

Um caso **manufacturado** (solução exata conhecida, então "cobertura" é medida contra a verdade e não contra um
solver de referência que carregaria o próprio erro):

| caso | equação | solução exata | condição de contorno |
|---|---|---|---|
| `poisson_1d_lift` | `u'' = -pi^2 sin(pi x)` | `u = sin(pi x) + x/2` | Dirichlet **não homogênea**: `u(0)=0`, `u(1)=1/2` |
| `poisson_2d_sine` | `lap u = -2 pi^2 u` | `u = sin(pi x) sin(pi y)` | Dirichlet **homogênea exata** no contorno do quadrado |

Dois modelos por caso, **idênticos em tudo menos a restrição** (arquitetura, otimizador, épocas, pontos de
colocação, semente):

* **soft** — a condição de contorno entra como termo de penalidade na perda (`ConditionSpec(kind="dirichlet")`);
* **hard** — um ansatz de função de distância `u = a(x)·net(x) + lift(x)`, com `a` nula no contorno
  (`pinneapple_physics.symbolic_pde.bc.HardBC`). A condição é satisfeita *exatamente* em toda avaliação.

Sete estimadores, todos ajustados no **mesmo** split de calibração e medidos nos **mesmos** pontos de teste que o
treino e a calibração nunca viram:

| método | retreina? | o que consome |
|---|---|---|
| `laplace_last_layer` | não | uma passada no split de calibração + uma inversa `(h+1)x(h+1)` |
| `laplace_diagonal` | não | um backward por ponto de calibração, um por ponto de teste |
| `mc_dropout` | não | n passadas estocásticas (a rede é **treinada com dropout**, então é MC dropout de verdade) |
| `conformal` | não | resíduos absolutos no split de calibração (largura constante) |
| `conformal_residual` | não | o resíduo da EDP como escala local, calibrável conformemente |
| `ensemble_3`, `ensemble_5` | **sim** | 3 ou 5 modelos treinados de forma independente |

Duas decisões de honestidade que o protocolo carrega:

* o split de calibração é usado **duas vezes e nunca para a mesma coisa**: cada método é *ajustado* em metade dele,
  e o fator de reescala de um parâmetro é *ajustado* na outra metade. As colunas `cov_re`/`x` mostram a cobertura
  depois desse fator: um fator longe de 1 significa "escala errada", cobertura ainda curta depois dele significa
  "forma errada" — duas falhas diferentes, e é por isso que as duas colunas existem;
* o `prior_precision` do Laplace **não é fixado no chute**: `select_prior_precision` escolhe por verossimilhança
  cruzada sobre o split de calibração. Comparar um Laplace com λ = 1 arbitrário contra um conformal calibrado
  mediria a escolha de λ, não o estimador.

## 2. O que a restrição dura faz com a incerteza

A propriedade central, e a razão de existir o parâmetro `output_scale` em `LaplaceUQ`: para o ansatz
`u(x) = a(x)·(W phi(x) + b) + c(x)`, a derivada da predição em relação a `W` é `a(x)·phi(x)`, não `phi(x)`. Com `a`
entrando no desenho de mínimos quadrados, a variância do método delta,

    Var[u(x)] = a(x)^2 * phi(x)^T Sigma phi(x),

**se anula exatamente onde a restrição é imposta**. O estimador "sabe" que ali o modelo não pode errar, porque não
pode: a restrição não é uma crença sobre a resposta, é uma identidade da arquitetura.

A coluna `w_bnd/w` (largura média no contorno sobre a largura média no interior) mede isso diretamente. O
experimento corrigiu a suposição que motivou a pergunta, em dois pontos:

* **não é uma propriedade do Laplace.** Todo estimador cuja largura é uma função da *sensibilidade da saída aos
  pesos* herda o colapso: o Laplace diagonal (jacobiano pelo modelo inteiro), o MC dropout e os ensembles também dão
  `w_bnd/w = 0.000` no caso duro. A razão é a mesma nos três — no contorno a saída não depende mais dos pesos.
* **o estimador por resíduo da EDP é o único que reage à restrição sem ser por construção — e reage mal.** Ele varia
  (`w_bnd/w` de 0.68 a 5.18 conforme o bloco), e nos casos duros tende a alargar onde o modelo está exatamente
  certo: o resíduo da *equação* é grande no contorno justamente porque o ansatz fixa o valor e não a equação.
* só o **conformal de largura constante** devolve exatamente a mesma largura em todo lugar (`w_bnd/w = 1.000`, por
  construção): ele não vê o contorno nem para mais nem para menos.

A lição não é "o Laplace é esperto" e sim a inversa: **a informação do contorno entra na incerteza pela arquitetura,
não pelo estimador**. Quem propaga incerteza de pesos herda a restrição de graça; quem calibra uma largura em dados
não herda nada.

## 3. Resultados

Configuração da rodada: `hidden_dim=32`, `n_layers=3`, `512` pontos de colocação fixos, `n_cal=256` (metade ajuste,
metade aferição), `n_test=800`, `n_boundary=300`, `mc_samples=64`, `max_fit_points=128`, uma thread
(`num_threads=1`), semente 0.

O orçamento de treino é escolhido **por precisão equivalente, não por épocas iguais**: 1200 épocas no 1-D
(`relL2` 9.7e-4 soft, 5.6e-4 hard) e 3000 no 2-D (4.6e-3 soft, 8.4e-4 hard). Comparar estimadores sobre um modelo
que ainda não convergiu mede o otimizador, não a incerteza; e o custo de chegar à mesma precisão passa a ser parte
do resultado, reportado na tabela de custo. Máquina ociosa nesta rodada (load ~2 em 10 núcleos); os segundos são
desta máquina e desta arquitetura.


### 3.1 O que a restrição dura faz com o campo

No mesmo orçamento a restrição dura **ganha nas duas frentes**: é mais precisa e a condição de contorno é exata, não
aproximada. Não é de graça — o ansatz tem de ser bem condicionado (ver §3.4) —, mas, condicionado, custa o mesmo
que a penalidade.

| caso | restrição | épocas | treino do modelo base [s] | relL2 | resíduo da EDP | violação da CC |
|---|---|---:|---:|---:|---:|---:|
| poisson_1d_lift | soft | 1200 | 32.7 | 9.65e-04 | 8.6e-02 | 1e-03 |
| poisson_1d_lift | hard | 1200 | 37.4 | 5.56e-04 | 3.0e-02 | 1e-16 |
| poisson_2d_sine | soft | 3000 | 61.6 | 4.59e-03 | 4.3e-01 | 2e-02 |
| poisson_2d_sine | hard | 3000 | 38.1 | 8.39e-04 | 1.6e-01 | 1e-16 |

### 3.2 O que a restrição dura faz com a incerteza

`w_bnd/w` separa os estimadores em três grupos, e o padrão se repete nos quatro blocos:

* **colapso (0.000)** — Laplace última camada, Laplace diagonal, MC dropout, ensemble de 3, ensemble de 5. Todos
  propagam incerteza de pesos, e no contorno a saída deixou de depender deles;
* **nenhuma informação (1.000 exato)** — o split conformal de largura constante, por construção;
* **responde, mas sem direção certa (0.68 a 5.18)** — o conformal sobre o resíduo da EDP é o único que reage à
  restrição sem ser por construção, e reage de forma inconsistente: alarga no contorno em três blocos (5.12 e 5.18
  nos soft, 3.47 no 2-D duro) e estreita no 1-D duro (0.679). Nos casos duros ele aponta para onde o modelo está
  *exatamente certo* — o resíduo da equação é maior ali justamente porque o ansatz impõe o valor e não a equação. É
  o que explica o pior NLL de toda a tabela: +7.05 no 2-D duro.

### 3.3 Cobertura, calibração e custo

Três leituras que os números sustentam:

1. **Só o split conformal acerta a cobertura "de fábrica" nos quatro blocos** — 0.896, 0.899, 0.905, 0.887 para 90 %
   nominal, e é o mais barato em tudo: zero ajuste, 0.001–0.002 ms por mil pontos.
2. **O Laplace de última camada subcobre mais quanto melhor o modelo.** 0.619/0.511 no 1-D e 0.704/0.666 no 2-D —
   e sempre pior no caso duro, que é o modelo *mais* preciso. A razão é que a variância de ruído que alimenta a
   posterior é a variância do resíduo: quando o modelo melhora, a largura encolhe mais rápido que o erro. É a
   limitação de sempre do Laplace (erro correlacionado não é ruído i.i.d.), medida aqui.
3. **O ensemble é o mais caro e o menos calibrado por unidade de custo.** No 1-D soft, 3 membros custam 68.6 s
   (2.1x) e cobrem 0.660; 5 membros custam 121.5 s (3.7x) e cobrem 0.739. Os membros compartilham o viés: o desvio
   entre eles é ~1/4 do erro, e um fator de 4.45 é o que a recalibração precisa para consertar.

E uma coluna que muda a conclusão sobre recalibração: **um único fator positivo leva todos os sete métodos a
0.88–0.95 em todos os blocos**. Ou seja, a *forma* das larguras é razoável; o que está errado é a *escala* — e ela
é errada em direções opostas (fatores de 0.22 a 4.45), o que nenhuma escolha de hiperparâmetro única explicaria.

### 3.5 Tabelas medidas


#### 1-D  `u = sin(pi x) + x/2`


**soft** — modelo base: `relL2 = 9.65e-04`, resíduo da EDP `8.6e-02`, violação da CC `1e-03`

| método | treino [s] | +modelos | ajuste [s] | latência [ms/1k] | cobertura 90% | IC95 | largura | cobertura contorno | `w_bnd/w` | ECE | NLL | resíduo EDP | violação CC | cov. reescalada | fator |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laplace (última camada) | 32.7 | 0 | 0.09 | 0.00858 | 0.619 | [0.58, 0.65] | 1.38e-03 | 1.000 | 3.002 | 0.140 | -4.21 | 8.6e-02 | 1e-03 | 0.904 | 2.67 |
| Laplace (diagonal, todos) | 32.7 | 0 | 3.11 | 0.997 | 1.000 | [1.00, 1.00] | 1.16e-02 | 1.000 | 0.998 | 0.172 | -4.69 | 8.6e-02 | 1e-03 | 0.902 | 0.29 |
| MC dropout | 32.7 | 0 | 0.01 | 0.259 | 1.000 | [1.00, 1.00] | 2.06e-02 | 1.000 | 1.141 | 0.199 | -4.16 | 8.6e-02 | 1e-03 | 0.922 | 0.22 |
| split conformal | 32.7 | 0 | 0.00 | 0.00187 | 0.896 | [0.87, 0.92] | 3.44e-03 | 1.000 | 1.000 | 0.071 | -5.54 | 8.6e-02 | 1e-03 | 0.909 | 1.03 |
| conformal s/ resíduo | 32.7 | 0 | 0.00 | 0.0118 | 0.922 | [0.90, 0.94] | 9.50e-03 | 1.000 | 5.123 | 0.089 | -4.03 | 8.6e-02 | 1e-03 | 0.880 | 0.66 |
| ensemble de 3 | 68.6 | 2 | 0.00 | 0.00532 | 0.660 | [0.63, 0.69] | 2.18e-03 | 1.000 | 0.695 | 0.215 | 3.04 | 8.6e-02 | 1e-03 | 0.899 | 4.45 |
| ensemble de 5 | 121.5 | 4 | 0.00 | 0.0134 | 0.739 | [0.71, 0.77] | 3.16e-03 | 1.000 | 0.767 | 0.311 | -4.91 | 8.6e-02 | 1e-03 | 0.892 | 1.78 |


**hard** — modelo base: `relL2 = 5.56e-04`, resíduo da EDP `3.0e-02`, violação da CC `1e-16`

| método | treino [s] | +modelos | ajuste [s] | latência [ms/1k] | cobertura 90% | IC95 | largura | cobertura contorno | `w_bnd/w` | ECE | NLL | resíduo EDP | violação CC | cov. reescalada | fator |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laplace (última camada) | 37.4 | 0 | 0.27 | 0.0127 | 0.511 | [0.48, 0.55] | 7.89e-04 | 1.000 | 0.000 | 0.363 | -4.65 | 3.0e-02 | 1e-16 | 0.899 | 2.28 |
| Laplace (diagonal, todos) | 37.4 | 0 | 14.47 | 2.25 | 1.000 | [1.00, 1.00] | 7.81e-03 | 1.000 | 0.000 | 0.219 | -5.29 | 3.0e-02 | 1e-16 | 0.930 | 0.25 |
| MC dropout | 37.4 | 0 | 0.02 | 0.314 | 1.000 | [1.00, 1.00] | 1.15e-02 | 1.000 | 0.000 | 0.207 | -4.90 | 3.0e-02 | 1e-16 | 0.884 | 0.22 |
| split conformal | 37.4 | 0 | 0.00 | 0.00139 | 0.899 | [0.88, 0.92] | 1.71e-03 | 1.000 | 1.000 | 0.281 | -6.11 | 3.0e-02 | 1e-16 | 0.882 | 0.99 |
| conformal s/ resíduo | 37.4 | 0 | 0.06 | 0.0113 | 0.912 | [0.89, 0.93] | 4.61e-03 | 1.000 | 0.679 | 0.179 | -3.16 | 3.0e-02 | 1e-16 | 0.907 | 0.98 |
| ensemble de 3 | 96.6 | 2 | 0.00 | 0.00502 | 0.557 | [0.52, 0.59] | 1.19e-03 | 1.000 | 0.000 | 0.373 | -5.30 | 3.0e-02 | 1e-16 | 0.921 | 2.09 |
| ensemble de 5 | 135.0 | 4 | 0.00 | 0.0105 | 1.000 | [1.00, 1.00] | 1.55e-03 | 1.000 | 0.000 | 0.286 | -6.55 | 3.0e-02 | 1e-16 | 0.897 | 0.78 |


#### 2-D  `u = sin(pi x) sin(pi y)`


**soft** — modelo base: `relL2 = 4.59e-03`, resíduo da EDP `4.3e-01`, violação da CC `2e-02`

| método | treino [s] | +modelos | ajuste [s] | latência [ms/1k] | cobertura 90% | IC95 | largura | cobertura contorno | `w_bnd/w` | ECE | NLL | resíduo EDP | violação CC | cov. reescalada | fator |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laplace (última camada) | 61.6 | 0 | 0.05 | 0.00553 | 0.704 | [0.67, 0.73] | 4.29e-03 | 0.560 | 1.545 | 0.068 | -4.33 | 4.3e-01 | 2e-02 | 0.920 | 1.87 |
| Laplace (diagonal, todos) | 61.6 | 0 | 1.65 | 0.539 | 0.955 | [0.94, 0.97] | 1.01e-02 | 0.733 | 0.991 | 0.078 | -4.58 | 4.3e-01 | 2e-02 | 0.896 | 0.69 |
| MC dropout | 61.6 | 0 | 0.01 | 0.119 | 0.583 | [0.55, 0.62] | 3.32e-03 | 0.540 | 1.993 | 0.105 | -3.36 | 4.3e-01 | 2e-02 | 0.887 | 2.15 |
| split conformal | 61.6 | 0 | 0.00 | 0.00146 | 0.905 | [0.88, 0.92] | 7.23e-03 | 0.603 | 1.000 | 0.046 | -4.67 | 4.3e-01 | 2e-02 | 0.895 | 0.92 |
| conformal s/ resíduo | 61.6 | 0 | 0.00 | 0.0135 | 0.914 | [0.89, 0.93] | 3.51e-02 | 0.957 | 5.177 | 0.114 | -1.56 | 4.3e-01 | 2e-02 | 0.879 | 0.72 |
| ensemble de 3 | 176.0 | 2 | 0.00 | 0.00489 | 0.710 | [0.68, 0.74] | 4.79e-03 | 0.923 | 2.854 | 0.183 | -2.27 | 4.3e-01 | 2e-02 | 0.951 | 3.06 |
| ensemble de 5 | 262.9 | 4 | 0.00 | 0.0074 | 0.919 | [0.90, 0.94] | 5.97e-03 | 0.987 | 2.723 | 0.156 | -5.03 | 4.3e-01 | 2e-02 | 0.934 | 1.06 |


**hard** — modelo base: `relL2 = 8.39e-04`, resíduo da EDP `1.6e-01`, violação da CC `1e-16`

| método | treino [s] | +modelos | ajuste [s] | latência [ms/1k] | cobertura 90% | IC95 | largura | cobertura contorno | `w_bnd/w` | ECE | NLL | resíduo EDP | violação CC | cov. reescalada | fator |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laplace (última camada) | 38.1 | 0 | 0.05 | 0.00589 | 0.666 | [0.63, 0.70] | 8.07e-04 | 1.000 | 0.000 | 0.304 | -5.91 | 1.6e-01 | 1e-16 | 0.900 | 1.60 |
| Laplace (diagonal, todos) | 38.1 | 0 | 1.59 | 0.474 | 0.965 | [0.95, 0.98] | 4.31e-03 | 1.000 | 0.000 | 0.170 | -5.81 | 1.6e-01 | 1e-16 | 0.890 | 0.53 |
| MC dropout | 38.1 | 0 | 0.01 | 0.0928 | 0.906 | [0.88, 0.92] | 1.54e-03 | 1.000 | 0.000 | 0.231 | -6.43 | 1.6e-01 | 1e-16 | 0.894 | 0.95 |
| split conformal | 38.1 | 0 | 0.00 | 0.00107 | 0.887 | [0.86, 0.91] | 1.34e-03 | 1.000 | 1.000 | 0.231 | -6.37 | 1.6e-01 | 1e-16 | 0.936 | 1.12 |
| conformal s/ resíduo | 38.1 | 0 | 0.00 | 0.0109 | 0.882 | [0.86, 0.90] | 4.25e-03 | 1.000 | 3.471 | 0.168 | 7.05 | 1.6e-01 | 1e-16 | 0.904 | 1.25 |
| ensemble de 3 | 113.9 | 2 | 0.00 | 0.00441 | 0.825 | [0.80, 0.85] | 2.07e-03 | 1.000 | 0.000 | 0.265 | -3.26 | 1.6e-01 | 1e-16 | 0.936 | 2.42 |
| ensemble de 5 | 190.9 | 4 | 0.00 | 0.0078 | 0.940 | [0.92, 0.95] | 2.65e-03 | 1.000 | 0.000 | 0.183 | -6.31 | 1.6e-01 | 1e-16 | 0.899 | 0.88 |


#### custo e precisão do modelo base

| caso | restrição | épocas | treino do modelo base [s] | relL2 | resíduo da EDP | violação da CC |
|---|---|---:|---:|---:|---:|---:|
| poisson_1d_lift | soft | 1200 | 32.7 | 9.65e-04 | 8.6e-02 | 1e-03 |
| poisson_1d_lift | hard | 1200 | 37.4 | 5.56e-04 | 3.0e-02 | 1e-16 |
| poisson_2d_sine | soft | 3000 | 61.6 | 4.59e-03 | 4.3e-01 | 2e-02 |
| poisson_2d_sine | hard | 3000 | 38.1 | 8.39e-04 | 1.6e-01 | 1e-16 |


## 3.4 Três erros desta rodada, e o que eles custaram

Registrados porque cada um mudou uma conclusão, e porque os três são armadilhas para quem repetir o experimento:

1. **A função de distância do ansatz estava fora do grafo.** `torch.as_tensor(case.distance(x.detach().numpy()))`
   corta a dependência em `x`, então o resíduo treinado virava `a·net''` em vez de `a''·net + 2a'·net' + a·net''`.
   O modelo duro convergia para a solução de *outra* equação: `relL2 = 0.39` em 1200 épocas e `0.31` em 3000, uma
   convergência lenta e no lugar errado. Com o grafo preservado, **1200 épocas dão `2.0e-4`** e 6000 dão `1.3e-4`.
   A conclusão provisória "o ansatz duro é mais difícil de otimizar" era **falsa** — e era um bug meu, não do
   método.
2. **Um caso manufacturado cuja traço no contorno não era exatamente o dado imposto.** A solução tipo bump vale
   `3.7e-6` na borda, mas o ansatz impõe zero: toda largura que corretamente colapsa no contorno pontuava cobertura
   zero ali. Trocado por `sin(pi x) sin(pi y)`, cujo traço é exatamente zero.
3. **Largura exatamente zero contra um erro de 1e-16.** `|u_exato - u_modelo| <= 0` é falso quando a diferença é o
   último bit de um float; a cobertura no contorno do modelo duro saía `0.477` em vez de `1.000`. A comparação agora
   tem uma tolerância de `1e-9` da escala do campo, documentada em `_measure`.

## 4. Onde isso vive na biblioteca

Nada aqui é código de exemplo. Os dois estimadores novos são módulos de `pinneapple_analysis.uncertainty` e
satisfazem o contrato `MeanStdHead` (`mean_std`, `intervals`, `coverage`) — o mesmo dos heads de ensemble, MC dropout,
conformal e processo gaussiano —, então entram em `build_head` e no `UQFramework` que já existia, sem uma segunda
interface:

| método | classe | o que precisa além do modelo |
|---|---|---|
| `"laplace"` | `LaplaceHead` sobre `LaplaceUQ` | `X_cal=`, `y_cal=`; opcionais `scope=`, `prior_precision=`, `output_scale=` |
| `"residual"` | `ResidualScaleHead` | `residual_fn=`, `X_cal=`, `y_cal=`; opcionais `alpha=`/`level=`, `floor_ratio=`, `violation_fn=`, `ansatz_scale=` |
| `"conformal_groups"` | `GroupConformalHead` | `group_fn=`, `X_cal=`, `y_cal=`; opcional `min_group=` |

```python
from pinneapple_analysis.uncertainty import UQFramework

fw = UQFramework.fit(model, method="laplace", X_cal=X_cal, y_cal=y_cal,
                     scope="last_layer",
                     output_scale=case.distance)     # o ansatz duro, quando houver
print(fw.assess(X_test, y_test).render())        # cobertura, ECE, custo, veredito
```

O `output_scale=` é o §2 em forma de API: é ele que faz a largura sumir onde a restrição dura fixa o valor. O
framework registra com o que a largura foi ajustada em `fw.fitted["laplace"]` (`scope`, `noise_variance`,
`prior_precision`, `output_scale`) e `fw.fitted["residual"]` (`q`, `floor`, `alpha`), para que o registro de uma
medição diga o que foi calibrado. O benchmark em si (`run_benchmark`) é o que compara os métodos; o framework é o que
leva um deles para produção.

## 5. Limitações (o que este benchmark não mostra)

* ~~**Um caso por face de uma caixa.**~~ A §10 acrescentou um caso com contorno curvo e distância numérica. A
  limitação que resta é outra, e está lá: o ansatz duro não transfere para essa geometria por um motivo ainda não
  diagnosticado, então o caso mede a exatidão e o custo, não uma comparação limpa de precisão.
* **A verdade é manufacturada.** É o que permite medir cobertura sem herdar o erro de um solver, e ao mesmo tempo
  torna a "verdade" mais lisa do que qualquer dado experimental.
* **O ruído de observação é zero.** Todo o erro do modelo é epistêmico. Numa aplicação com dados ruidosos, o
  `noise_variance` do Laplace tem uma parte realmente aleatória para estimar, e a decomposição
  aleatória/epistêmica (`decompose_uncertainty`) passa a fazer sentido — aqui ela não é o ponto.
* **Um único orçamento de treino por modelo.** Os números de custo são desta máquina (CPU, macOS) e desta
  arquitetura (MLP modificado, 32x3); a razão entre os custos se mantém, os valores absolutos não viajam.
* **A cobertura é marginal.** É o que o conformal garante; cobertura por região é reportada à parte (contorno), e
  uma garantia condicional ao ponto não é oferecida por nenhum dos métodos.

## 6. Próximos passos nomeados (todos cumpridos na §7-§10)

1. **Um resíduo que saiba da restrição** — *feito, §7.* O estimador por resíduo é o único que localiza o erro e o único que
   aponta para o lado errado no caso duro, porque usa só o resíduo da equação. A escala natural é
   `|r(x)| + w_bc·|u(x) - g(x)|`, que é zero no contorno do modelo duro e não no do mole — e é exatamente o que
   `pinneapple_physics.constraint_engine` já sabe medir. É a mudança de maior retorno: daria ao método mais barato
   (0.01 ms/1k) a informação que hoje só a arquitetura carrega.
2. **Laplace com estrutura completa por camada** (Kronecker/full em vez de diagonal) — *feito, §8, e o Kronecker já
   respondeu à pergunta* —, para separar "a diagonal era o
   problema" de "a aproximação de Laplace era o problema" — hoje a diagonal custa 200-2000x a latência do conformal
   e ainda assim precisa de um fator de 0.25 a 0.53.
3. **Geometria com contorno não analítico** (STL, malha) — *feito, §10.* A função de distância passa a ser numérica e
   o erro dela entra na incerteza. É onde o ansatz duro deixa de ser de graça e onde o §3.1 pode se inverter.
4. **Cobertura condicional**, não só marginal — *feito, §9:* o `conformal_study` por região corrige a largura onde
   ela falha (contorno do modelo mole: 0.542 → 0.925 no 2-D), não apenas diagnostica.

---

# Segunda rodada: os quatro próximos passos, medidos (2026-12-11, noite)

Os quatro itens do §6 viraram código, teste e medida no mesmo dia. Todos os números são do mesmo protocolo do §1:
orçamento por precisão equivalente (1200 épocas no 1-D, 3000 no 2-D, 1500 no anel), a mesma metade de calibração para
todos os métodos, e a partição de teste que nenhum viu. Tudo se reproduz com
`python examples/constraint_uncertainty/run.py --case <caso>` ou chamando `run_benchmark` direto.

## 7. A escala de resíduo que sabe da restrição (§6.1)

A previsão do §6.1 estava **meio certa**, e a metade errada importa. O estimador por resíduo não falhava no modelo
**mole** — ali o resíduo da equação já cresce no contorno, porque a penalidade deixa erro ali, e a cobertura de
contorno já era 0.907 no 2-D soft. Ele falhava no modelo **duro**, e por um motivo que o termo `|u - g|` não alcança:
no modelo duro `|u - g|` é zero no contorno, então somá-lo não muda nada. O que faltava era o contrário — um termo que
*descontasse* o resíduo da equação onde o ansatz toma conta. Por isso a escala ganhou dois fatores, não um:

```
s(x) = rho(x)·|r(x)| + w_bc·|u(x) - g(x)| + floor        rho(x) = a(x) / mediana(a > 0)
```

`a(x)` é a função de distância do ansatz duro (a mesma que o Laplace já recebe como `output_scale`), `w_bc` é
escolhido — pelo menor valor que atinge a cobertura nominal na partição de contorno, não pelo que minimiza a largura
(que é degenerado: minimizar `q·s` sempre devolve `w_bc = 0`) — e o quantil conformal continua na partição de
calibração que todos os outros métodos recebem, para que a garantia seja sobre a mesma população.

| bloco | `w_bnd/w` antes | `w_bnd/w` depois | NLL antes | NLL depois | cobertura |
|---|---:|---:|---:|---:|---:|
| 1-D soft | 5.444 | 5.444 (w_bc = 0) | +2.120 | +2.120 | 0.915 |
| 1-D hard | 1.302 | **0.011** | -2.894 | **-3.518** | 0.916 |
| 2-D soft | 4.470 | 5.029 (w_bc > 0) | +0.191 | +0.191 | 0.886 |
| 2-D hard | 3.852 | **0.006** | -1.650 | **-2.878** | 0.903 |

Duas leituras. A primeira: no modelo duro o termo `rho` faz o que devia — a largura no contorno cai de 3.9x a 0.006x a
do interior, e o NLL melhora em ambos os casos duros, porque a escala parou de apontar para os pontos que o ansatz
reproduz na precisão da máquina. A segunda: `w_bc` só sai de zero onde o resíduo sozinho não resolvia. No 2-D soft ele
sai (cobertura de contorno 0.907 → 1.000, ao custo de alargar 12% ali), no 1-D soft não sai — e o método **não muda
nada** onde não precisa mudar, que é a propriedade que se quer de um parâmetro calibrado.

## 8. Laplace com estrutura por camada (§6.2)

`scope="kron"` (KFAC, Martens & Grosse 2015; Ritter et al. 2018) guarda um bloco `G (x) A` por camada afim: segundo
momento dos gradientes de saída vezes segundo momento das entradas, com uma passada de volta por ponto — o mesmo
número de passadas da diagonal, álgebra diferente. O `1/n` em `(Σ g gᵀ)(x)(Σ a aᵀ)/n` é toda a história: com uma
saída e uma camada os fatores são exatos, e o teste prende o KFAC ao posterior de última camada em forma fechada com
tolerância de 1e-6. A pergunta do §6.2 tem resposta:

| bloco | última camada | diagonal (`scope="all"`) | KFAC (`scope="kron"`) | NLL do KFAC |
|---|---:|---:|---:|---:|
| 1-D soft | 0.547 | 1.000 | **0.829** | -5.249 (o melhor dos três) |
| 1-D hard | 0.471 | 1.000 | **0.893** | -5.471 |
| 2-D soft | 0.727 | 0.963 | **0.879** | -4.691 |
| 2-D hard | 0.634 | 0.992 | **0.915** | -6.504 |

**A diagonal era o problema, não a aproximação de Laplace.** O KFAC chega perto do nominal nos quatro blocos sem
recalibração nenhuma (o fator que a diagonal precisa é 0.25-0.69 e o do KFAC fica perto de 1), com latência igual ou
menor que a da diagonal (0.257 contra 0.356 ms/1k no 2-D soft) porque ele inverte duas matrizes pequenas por camada em
vez de carregar um gradiente por parâmetro. A última camada continua subcobrindo (0.471-0.727): ela é exata na sua
própria aproximação e herda a variância de ruído do resíduo, que encolhe mais rápido que o erro quando o modelo
melhora. Isso é limitação da *variância de ruído*, não da estrutura.

## 9. Cobertura por região (§6.4)

`GroupConformalHead` é conformal de Mondrian: um quantil por grupo, um fallback declarado para grupo que a calibração
não sustenta (`min_group`, e o motivo fica em `fell_back` em vez de virar silêncio), e `coverage_by_group` para auditar
a afirmação em dados que o head nunca viu. O grupo do benchmark é a região — interior e contorno.

| bloco | split conformal, contorno | por região, contorno | custo em largura |
|---|---:|---:|---:|
| 2-D soft | 0.542 | **0.925** | `w_bnd/w` 1.000 → 3.039 |
| 2-D hard | 1.000 | 1.000 | 0.000 |
| 1-D soft | 1.000 | 1.000 | 0.279 |
| 1-D hard | 1.000 | 1.000 | 0.000 |

É o único método que acerta o contorno do 2-D soft **sem** ser construído a partir da arquitetura: o split conformal de
largura constante cobre 0.542 ali com 0.914 no total, e a região leva o contorno a 0.925 pagando 3x de largura no
contorno e nada no interior. A cobertura total não se move (0.914), que é o ponto: a garantia marginal não foi
comprada com a condicional, ela foi *distribuída*.

## 10. Contorno que não é caixa (§6.3)

`annulus_radial` é a mesma equação num anel, com a distância ao contorno medida numa polilinha de 128 segmentos por
círculo. O erro da geometria é a sagitta `R(1 - cos(pi/n))` ≈ `3.0e-4` no círculo unitário, e ele entra na condição de
contorno do modelo duro, que é `a(x)·net(x)`: medido, **`1e-16` no retângulo e `2.4e-3` no anel**. O "exato" do §3.1 é
exato até a malha com que a distância foi medida.

| anel, 1500 épocas | penalidade (soft) | ansatz duro |
|---|---:|---:|
| `relL2` | 0.107 | **0.845** |
| violação da CC | 1.6e-01 | **2.4e-03** |
| treino do modelo base [s] | 13.4 | **66.8** |

O que o caso também mostrou, e não estava previsto: **o ansatz duro não converge nesse anel** (`relL2` 0.845 contra
0.107 da penalidade), e isso *não* é o erro da geometria. Com a distância analítica exata o erro de campo continua em
0.63, e com uma distância suave (soft-min, sem o vinco do `min` no eixo medial) em 0.78 — a mesma ordem de grandeza do
0.845 medido com a polilinha, o que descarta o erro da malha e o vinco como causa. Duas escolhas de solução
manufacturada foram testadas e rejeitadas no caminho, e as duas dizem algo sobre o ansatz: `u = log(r/a)` (harmônica,
com Dirichlet não homogêneo) exige um *lift* cujo laplaciano a rede cancela através de `a`, e `u = (r-a)(b-r)` tem
resíduo `-16 + 6/r`, que não se anula no contorno — em ambos a rede teria de crescer como `1/a` na parede. A solução
adotada, `u = C(r-a)³(b-r)³`, anula `u`, `u'` e `u''` no contorno, e ainda assim o modelo duro para em 0.845.

A hipótese que sobra é o termo cruzado `2∇a·∇net` do resíduo: com a distância normalizada para inclinar 4, ele
multiplica o gradiente da rede por 8, e num problema radial com curvatura forte o gradiente do loss fica rígido na
direção radial. Fica nomeada e **não** verificada — o que se pode dizer com o que foi medido é que a exatidão do
ansatz duro no contorno é exata até a malha, e que a transferência dele para uma geometria curva não é de graça por
outro motivo, ainda sem diagnóstico fechado.

## 11. O que continua aberto

* A causa do travamento do ansatz duro no anel (hipótese `2∇a·∇net`, não medida).
* O `scope="kron"` só foi comparado nos dois retângulos; no anel ele não foi rodado.
* A calibração de região usa duas regiões (interior, contorno). Uma partição mais fina (por face, por distância à
  parede) é o passo seguinte, e o `min_group` é o que vai limitar quantas cabem.
