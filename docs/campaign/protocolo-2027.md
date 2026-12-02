# Protocolo de execução de 2027 — travado em 30/11/2026

Este documento é a configuração de execução que a campanha de 2026 devia deixar pronta: o que roda, com que orçamento,
com que sementes, contra que critério de aceitação, e o que invalida uma rodada. É curto de propósito e **não se
negocia durante a execução** — mudar qualquer item aqui no meio de uma rodada transforma a comparação entre famílias
em comparação entre protocolos.

O que ele **não** é: uma promessa de resultado. Nenhuma família cabe na tolerância por decreto; o cartão mede e diz.

## 1. O que roda

As doze famílias de `benchmarks/lpm_recipes.json` com receita `full`, que são as que têm acervo ou solver por trás:

| família | corpos | condições por corpo | épocas | largura |
|---|---|---|---|---|
| `pp_fin` | 400 | 3 | 600 | 128 |
| `pp_nozzle` | 400 | 4 | 600 | 128 |
| `pp_exchanger` | 600 | 3 | 600 | 128 |
| `pp_bracket` | 200 | 2 | 600 | 128 |
| `pp_wing3d` | 400 | 3 | 600 | 128 |
| `pp_nozzle3d` | 400 | 4 | 600 | 128 |
| `pp_fin3d` | 300 | 2 | 600 | 128 |
| `pp_exchanger3d` | 250 | 2 | 600 | 128 |
| `pp_bracket3d` | 150 | 1 | 600 | 128 |
| `pp_airfoil_cfd` | 120 | 3 | 700 | 128 |
| `pp_reservoir_opm` | acervo publicado | — | 500 | 128 |
| `pp_shift_wing` | acervo publicado | 1 | 600 | 128 |

`pp_car`, `pp_airfoil` e `pp_airfoil_rans` já têm cartão medido e entram só na **repescagem** (seção 6). As outras
quarenta e tantas famílias de `lpm_recipes.json` são de programa 2 e não são modelo de 2027: rodam quando houver dado,
e o protocolo delas será outro.

## 2. Como roda

```
python -m benchmarks.lpm_campaign --out <dir> --families <nomes> --replicates 3 --device <dev> --detach <log>
```

- **uma família por vez**, nada em paralelo dentro da mesma máquina: a campanha já serializa, e a razão é medida — duas
  rodadas em paralelo disputam o acelerador e uma delas degrada em ordem de grandeza (MPS de 2,4 s/época para 39 s/época
  com outro processo do mesmo usuário na GPU).
- **acelerador**: CPU para as famílias 2-D pequenas e para qualquer rodada de conferência; MPS ou CUDA quando a máquina
  estiver **dedicada**. O `environment` do cartão registra qual foi, então a procedência não se perde.
- **três sementes** (`--replicates 3`): o cartão publica o desvio entre elas, e uma diferença menor que o desvio não é
  diferença. Sem as três, a rodada não entra na comparação.
- **divisão publicada quando existe**, e a regra da semente quando não. O `pp_reservoir_opm` e o `pp_shift_wing` contam
  a validação no treino depois do ajuste, e isso está escrito no cartão de cada um.
- **nada de `--locked`** nas famílias de divisão publicada: o teste que os autores definiram não se divide de novo.

## 3. O que se mede, e onde

Todo número vem do cartão, e cada um tem uma conta só:

| número | conta | para que serve |
|---|---|---|
| `held_out.relative_l2` | `sqrt(Σ erro² / Σ norma²)` sobre o teste | a afirmação de acurácia: é o número que compara com a tolerância |
| `held_out.relative_l2_p90` | p90 dos erros **por desenho** | a cauda; infla quando o alvo é pequeno, e por isso vem com o de baixo |
| `held_out.relative_l2_p90_shared_scale` | p90 do erro sobre o alvo RMS do conjunto | a cauda numa escala comum aos desenhos |
| `held_out.constant_field_baseline_relative_l2` | a mesma conta com o campo médio | o piso: um modelo que não bate isso não é modelo |
| `held_out.tolerance_basis` | `inside_envelope` ou `aggregate` | sobre qual número o veredicto responde |
| `ood` / `extrapolation` | matriz de confusão contra o envelope do treino | se o alarme acusa quem extrapola |
| `gates` | acurácia, conservação, fronteira, resíduo (VeriPhysics) | se o campo respeita a física que a família declara |
| `engineering` | a métrica que o engenheiro lê (Cl, Δp, resistência térmica) | se o campo certo dá o número certo |

Regra de leitura, e ela vale para 2027: **os dois erros relativos nunca se comparam entre si**. A média por desenho e o
agrupado diferem por um fator de 2,4 no `pp_airfoil`; publicar um ao lado do outro sem dizer qual é foi o defeito que a
campanha de 2026 corrigiu.

## 4. Critério de aceitação

Uma família entra no catálogo de 2027 quando **as quatro** condições valem, e nenhuma delas é negociável por família:

1. `within_tolerance` verdadeiro na base que o cartão declara;
2. `held_out.relative_l2` ao menos **20 % abaixo** do baseline de campo constante — abaixo disso o modelo é um
   arredondamento caro;
3. os gates de VeriPhysics que a família declara passam, e os que ela não declara aparecem como "não declarado", nunca
   como "passou";
4. as três sementes rodaram e o desvio entre elas está no cartão.

Família que não cumpre fica **medida e fora do catálogo**, com o motivo no cartão. Não se ajusta a tolerância para
caber: a tolerância é uma afirmação sobre o que o uso exige, e mudá-la para caber inverte a direção da evidência.

## 5. O que invalida uma rodada

- mudar a divisão, a semente do dataset ou a receita em relação a este documento;
- rodar duas famílias em paralelo na mesma máquina;
- treinar sobre um dataset gerado antes de o cartão registrar o `environment` da geração;
- publicar um número que não esteja no cartão (planilha, mensagem, relatório à mão);
- comparar duas famílias com orçamentos diferentes e chamar a diferença de mérito.

## 6. Repescagem: o que já está medido e pode ser refeito sem redesenho

`pp_car` (0,1304 com a receita de 400 épocas), `pp_airfoil` (0,108) e `pp_airfoil_rans` (0,057 no orçamento cheio) têm
cartão com número, tolerância e régua. Se a máquina de 2027 folgar antes das doze, eles voltam com três sementes e o
mesmo protocolo — mas não são o caminho crítico.

## 7. As duas perguntas que 2027 herda sem resposta

1. **`pp_shift_wing` está em 0,347 contra uma tolerância de 0,15.** O cartão anterior tinha 0,318 com 2400 épocas, um
   valor que não está na receita do repositório — ou seja, o número antigo não era reproduzível do repositório e o novo
   é. A família é a única régua externa da campanha; fechá-la exige mais dado ou mais orçamento, e as duas são decisão
   de quem paga a máquina.
2. **`pp_fin` está em 0,198 contra uma tolerância de 0,05**, e as quatro representações de geometria empatam dentro de
   4 % nele — o que diz que o limitador não é como a nuvem vira código. Antes de gastar época, procure no dado, na
   referência ou no padrão declarado.

## Como este documento se prende ao que foi medido

Cada afirmação acima sai de um arquivo do repositório: `docs/campaign/modelos-verificados.md` (as nove checagens e os
sete cartões), `extrapolacao-e-cobertura.md` (os dois erros, o alarme, o excesso e a cobertura), `representacoes.md`
(as quatro representações e as sondas), `carro-o-erro-de-0-20.md` (o caso da representação) e os JSON ao lado deles.
Nada é estimativa, e o que é estimativa diz isso.
