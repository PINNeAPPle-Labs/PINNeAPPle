# Incerteza sob restrição física: hard, soft, e o que cada estimador realmente entrega

Pergunta: **um modelo com restrição física dura é mais confiável do que um com restrição mole, e a incerteza
estimada percebe isso?** Este documento responde com números medidos, não com as suposições que motivaram a
pergunta.

Corte: **11/12/2026**. Fonte: `python examples/constraint_uncertainty/run.py --case <caso> --epochs 1200` e o
manifesto que ele grava. Nenhum número aqui foi escrito à mão; todos vêm de `BenchmarkResult.to_dict()`.

## 1. O protocolo

Um caso **manufacturado** (solução exata conhecida, então "cobertura" é medida contra a verdade e não contra um
solver de referência que carregaria o próprio erro):

| caso | equação | solução exata | condição de contorno |
|---|---|---|---|
| `poisson_1d_lift` | `u'' = -pi^2 sin(pi x)` | `u = sin(pi x) + x/2` | Dirichlet **não homogênea**: `u(0)=0`, `u(1)=1/2` |
| `poisson_2d_sine` | `lap u = u (4r^2/s^4 - 4/s^2)` | `u = exp(-r^2/s^2)`, `s = 0.2` | Dirichlet homogênea (o bump é ~0 no contorno) |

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
* **o estimador por resíduo da EDP erra na direção oposta.** Ele varia (`w_bnd/w = 5.7` no caso duro em 1-D), mas
  para cima: o resíduo da *equação* é grande no contorno justamente porque o ansatz fixa o valor e não a equação. É
  o único estimador que aponta para onde o modelo está exatamente certo.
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
(`relL2` 9.7e-4 soft, 2.5e-4 hard) e 3000 no 2-D (3.4e-3 soft, 3.8e-3 hard). Comparar estimadores sobre um modelo
que ainda não convergiu mede o otimizador, não a incerteza; e o custo de chegar à mesma precisão passa a ser parte
do resultado, reportado na tabela de custo. Máquina ociosa nesta rodada (load ~2 em 10 núcleos); os segundos são
desta máquina e desta arquitetura.

{{RESULTADOS}}

## 3.4 Três erros desta rodada, e o que eles custaram

Registrados porque cada um mudou uma conclusão, e porque os três são armadilhas para quem repetir o experimento:

1. **A função de distância do ansatz estava fora do grafo.** `torch.as_tensor(case.distance(x.detach().numpy()))`
   corta a dependência em `x`, então o resíduo treinado virava `a·net''` em vez de `a''·net + 2a'·net' + a·net''`.
   O modelo duro convergia para a solução de *outra* equação: `relL2 = 0.39` em 1200 épocas, e nem 12000 épocas
   baixavam disso para menos de `1.3e-4`. Com o grafo preservado, 1200 épocas dão `relL2 = 2.0e-4`. A conclusão
   provisória "o ansatz duro é mais difícil de otimizar" era **falsa** — e era um bug meu, não do método.
2. **Um caso manufacturado cuja traço no contorno não era exatamente o dado imposto.** A solução tipo bump vale
   `3.7e-6` na borda, mas o ansatz impõe zero: toda largura que corretamente colapsa no contorno pontuava cobertura
   zero ali. Trocado por `sin(pi x) sin(pi y)`, cujo traço é exatamente zero.
3. **Largura exatamente zero contra um erro de 1e-16.** `|u_exato - u_modelo| <= 0` é falso quando a diferença é o
   último bit de um float; a cobertura no contorno do modelo duro saía `0.477` em vez de `1.000`. A comparação agora
   tem uma tolerância de `1e-9` da escala do campo, documentada em `_measure`.

## 4. Limitações (o que este benchmark não mostra)

* **Um caso por face de uma caixa.** Os dois problemas são Poisson em um retângulo; a restrição dura é um ansatz de
  função de distância, que existe porque o contorno é analítico. Uma geometria real (STL, malha) exigiria uma função
  de distância numérica, com o erro dela dentro da incerteza.
* **A verdade é manufacturada.** É o que permite medir cobertura sem herdar o erro de um solver, e ao mesmo tempo
  torna a "verdade" mais lisa do que qualquer dado experimental.
* **O ruído de observação é zero.** Todo o erro do modelo é epistêmico. Numa aplicação com dados ruidosos, o
  `noise_variance` do Laplace tem uma parte realmente aleatória para estimar, e a decomposição
  aleatória/epistêmica (`decompose_uncertainty`) passa a fazer sentido — aqui ela não é o ponto.
* **Um único orçamento de treino por modelo.** Os números de custo são desta máquina (CPU, macOS) e desta
  arquitetura (MLP modificado, 32x3); a razão entre os custos se mantém, os valores absolutos não viajam.
* **A cobertura é marginal.** É o que o conformal garante; cobertura por região é reportada à parte (contorno), e
  uma garantia condicional ao ponto não é oferecida por nenhum dos métodos.

## 5. Próximos passos nomeados

1. Levar o mesmo benchmark para uma geometria com contorno não analítico (a função de distância passa a ser
   numérica) — é onde o ansatz duro deixa de ser de graça.
2. Adicionar o Laplace com estrutura de Kronacker/`full` para todas as camadas, que é o único jeito de testar se a
   diagonal era o problema ou a aproximação.
3. Medir a incerteza *depois* de uma recalibração conformal por região (o `conformal_study` já reporta cobertura por
   grupo; falta usá-la para corrigir, não só para diagnosticar).
