# A fila do programa de surrogates

Registro vivo do que falta no caminho dos surrogates: o que o dono do produto pediu para resolver, o que a medição
mostrou que não fecha, e o critério de cada item. A ordem não é a do desejo, é a da dependência: o alarme antes da
confiança, a confiança antes da escala.

**Regra que vale para tudo aqui:** um item só sai desta lista com o número medido ao lado — held-out, taxa de acerto
do alarme, contagem de famílias convertidas. O que não tiver número fica aberto com o motivo escrito.

## 1. O alarme de "fora da faixa" não funciona no caso do carro

- **O que é.** O `pp_car` não levanta o alarme de fora da distribuição: nas dez sondas de OOD, zero alarmes. Hoje o
  modelo responde com confiança a um caso que ele não conhece.
- **Por que é o primeiro.** É o que separa uma ferramenta de um chute bem-vestido. Um surrogate que acerta 80 % e
  avisa quando não sabe é utilizável; um que acerta 80 % e não avisa entrega o erro com cara de resultado.
- **Onde.** `pinneapple_neural/lpm_surrogates.py` (o detector) e o cartão de cada modelo (`card.json`, campo `ood`);
  o caso que falha é `~/lpm-campaign/pp_car/model/card.json`.
- **Critério de pronto.** As dez sondas do `pp_car` acusam fora da faixa (ou a sonda que não acusar tem a razão
  escrita), e o alarme **não** dispara nos casos de validação que estão dentro da faixa.
- **Estado.** o defeito foi encontrado e corrigido, e a causa era mais funda que o limiar: o detector guardava a
  assinatura dos desenhos de treino como **só a geometria**, e no carro a nuvem de pontos é a mesma em todos os
  desenhos — o que varia é o ângulo da traseira e a altura do solo. As dez rodadas colapsavam num único código, o
  detector, com menos de duas assinaturas, respondia `no training reference stored` e o alarme nunca tocava.
  - **Correção:** a assinatura passou a ser código de geometria **mais** os parâmetros (`LargePhysicsModel.
    remember_training_set`), e o limiar passou a ser calibrado no conjunto de validação (`calibrate_ood`) em vez de
    ser a constante 1,5 — um limite fixo ou grita com o corpo normal ou nunca toca.
  - **Recalibrado sem retreinar** com `python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_car`, que reconstrói a
    assinatura a partir do dataset que já estava em disco e regrava o cartão. Pesos intocados.
  - **Medido no `pp_car`:** assinaturas 1 → 34; sondas acusadas **2 de 10** (as duas na velocidade 60 m/s, fora da
    faixa treinada); validação acusada 4 de 10 — e as quatro têm, de fato, um parâmetro fora da faixa de treino
    (conferido: 4 de 10). Antes: 0 de 10, com o motivo escrito.
  - As oito sondas que ainda passam estão **dentro** da caixa treinada (são rodadas de borda, não de fora): acusá-las
    seria alarme falso. O critério de pronto passa a ser o que se pode cobrar — toda sonda fora da faixa é acusada.
- **Falta.** Rodar a recalibragem nas outras famílias (é o mesmo comando por diretório) e, quando o `pp_shift_wing`
  terminar, na rodada dele — o processo em memória ainda é o código anterior.

## 2. O padrão de aceitação do carro não foi atingido

- **O que é.** Held-out do `pp_car` em 0,203 contra a tolerância de 0,15 da família.
- **Por que importa.** É o único caso 3-D com dado de solver real (a campanha do Ahmed body, 54 rodadas) e ele não
  passa. Enquanto não passa, a rota do carro é o solver, não o surrogate — e o cartão tem de dizer isso.
- **Onde.** A família `pp_car` (tolerância e campo) e o treino da campanha; a comparação é `held_out.error` contra
  `family.tolerance`.
- **Critério de pronto.** Ou o erro cai para ≤ 0,15 com o treino documentado, ou a tolerância muda por decisão
  registrada (o que é uma decisão de engenharia, não um ajuste de número).
- **Estado.** aberto (0,203 medido em 600 épocas).

## 3. Seis dos oito casos precisam da simulação tridimensional montada

- **O que é.** Dos oito casos alinhados com os modelos da Luminary, dois já rodam (asa e carro) e seis precisam da
  geometria paramétrica, da malha confiável e da conferência contra a literatura. É trabalho de engenharia, não de
  software: cada caso é um solver, uma malha e uma referência.
- **Quais.** Os seis que faltam converter, na ordem do `SUROGATE_ORDER` de `pinneapple_neural/lpm_surrogates.py`.
- **Critério de pronto (por caso).** Geometria paramétrica gerada de um conjunto de parâmetros; malha com estudo de
  convergência; caso resolvido e conferido contra a literatura (ou contra a própria referência fechada); dataset com
  procedência; modelo treinado com held-out dentro da tolerância.
- **Estado.** aberto, 2 de 8 prontos.

## 4. Um acervo de referência não pode virar produto

- **O que é.** O corpus do SHIFT-Wing é `cc-by-nc-4.0`, do repositório fechado da Luminary. Ele serve para medir e
  comparar — não para ser redistribuído nem para virar dado de produto.
- **O que isso proíbe.** Empacotar o corpus, publicar o dataset, treinar um modelo que seja entregue como produto
  derivado do acervo sem a licença permitir.
- **O que isso permite.** Usar como régua: o número comparável, o mesmo espaço de projeto, a mesma pergunta.
- **Onde.** O cabeçalho de `benchmarks/lpm_shift_wing.py`, a procedência no `.npz` e o campo `licence` do cartão.
- **Critério de pronto.** O cartão de `pp_shift_wing` diz a licença do dado e o que o modelo pode e não pode ser
  usado para; e não existe artefato publicado que redistribua o acervo.
- **Estado.** a **regra já está no código**: `pinneapple_neural/lpm_stages/shift.py` fixa `USAGE = "validation-only"`,
  `require_validation_usage` recusa qualquer outro uso e `lpm_stages/card.py` não escreve cartão com uso fora de
  `validation-only`. Falta o que é decisão, não código: o que se publica a partir do modelo, e a nota de licença na
  página do relatório.

## 5. Não temos caso de míssil

- **O que é.** O mapa tem avião e asa; o míssil é o mesmo programa com outro corpo (ogiva, aleta, alongamento), e
  ainda não é uma família nossa.
- **Por que não é só um nome.** O corpo esbelto muda o regime (ângulo de ataque alto, escoamento cruzado, aleta em
  painel), então não é a família da asa com outro parâmetro: é outra geometria paramétrica e outra malha.
- **Onde.** Entra em `pinneapple_neural/lpm_roadmap.py` como família a criar, com o solver e as entradas declaradas,
  e depois no catálogo com o mesmo contrato das outras.
- **Critério de pronto.** Família no catálogo com geometria paramétrica, solver nomeado, campo, referência e
  tolerância — antes de qualquer treino.
- **Estado.** metade feita: entrou em `pinneapple_neural/lpm_roadmap.py` como `EXTRAS["missile"]` (solver, entradas,
  saídas, custo e o porquê), separado das 68 da referência para não corromper a comparação. Falta a família no
  catálogo: geometria paramétrica do corpo esbelto, caso de verificação contra a literatura (força lateral) e a
  malha — as três dependem de rodar o solver, e não cabem num lote de código.

## O que já está na fila de execução e não é destes cinco

- `pp_shift_wing` completo rodando (600 épocas, o benchmarking da Luminary).
- O `PINNEAPPLE_COMMIT` da imagem da API e a tela do Studio.
- As 42 famílias reduzidas que faltam converter (fora do alinhamento Luminary, integradas ao catálogo quando a vez
  delas chegar).
