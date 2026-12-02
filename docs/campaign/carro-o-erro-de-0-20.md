# O carro: por que o erro parou em 0,20, e o que o moveu

Corte: **30/11/2026**. Família: `pp_car` (Ahmed body, Cp na superfície, campanha RANS de 54 casos deste repositório).
Padrão declarado: 0,17 medido dentro do envelope; a meta de campanha era 0,15.

## O diagnóstico, antes dos experimentos

O que a campanha já sabia: 400, 1.200 e 2.400 épocas; largura 128 e 192; três sementes com desvio 0,0022 — nada
movia o erro fora da amostra (0,198–0,203), enquanto a perda de treino ia a 0,0096. A leitura registrada foi "o
gargalo é cobertura, não época". Cobertura é metade: são 34 corpos de treino e não há como pedir mais ao acervo
publicado.

A outra metade estava no **condicionamento**, e é um defeito, não uma limitação de dado. A campanha guardou **uma
malha** para os 54 casos: a nuvem de 1.751 pontos e as 21 features locais são **idênticas** em todos os desenhos
(conferido: `torch.allclose(pontos[0], pontos[-1]) == True`). E `AhmedBody` não declarava
`geometry_features` — então o vetor de condicionamento do modelo era **um número**: a velocidade normalizada. A
inclinação da traseira e a folga do solo, que são o corpo, ficavam no manifesto e não chegavam à rede.

O modelo recebia o mesmo corpo 44 vezes e era perguntado sobre campos diferentes. Ele fez o que podia: decorou os 34
de treino (perda 0,0096) e generalizou para a velocidade, não para a forma.

**O conserto** (`pinneapple_neural/lpm_families_industry.py`): `geometry_features = {"slant_deg", "clearance_mm"}` e
`geometry_feature_values()`, que é o gancho que o pipeline já tinha e que a docstring do `lpm_pipeline` já avisava
("uma família que omite um parâmetro de que o campo depende dá ao modelo dois corpos que ele não consegue
distinguir, e o ajuste paga por isso").

## O experimento

Dataset regenerado com o condicionamento de três valores (velocidade, inclinação, folga — todos já normalizados em
[0,1] pelos limites declarados), divisão publicada preservada (34 treino / 10 teste, os 10 do acervo). Receita do
catálogo: 400 épocas, largura 128, três sementes.

| rodada | condicionamento | held-out (agregado) | dentro do envelope | semente |
|---|---|---|---|---|
| campanha, 30/11 | velocidade | 0,2004 | 0,166 | 3 (desvio 0,0022) |
| este experimento | velocidade + inclinação + folga | **0,1304 ± 0,0028** | **0,1335** | 3 (0,1303 / 0,1332 / 0,1276) |

O erro caiu **35 %** com o mesmo dado, a mesma receita e a mesma divisão — e o desvio entre sementes continua 2,8×10⁻³,
vinte vezes menor que a distância até o padrão antigo, o que diz que o ganho não é sorte de inicialização. A meta de
0,15 fica atrás. E, o que é mais informativo: os quatro corpos que extrapolam (60 m/s) passaram a errar **0,1255**,
ou seja, o modelo deixou de tratar velocidade nova como corpo desconhecido, porque agora sabe de que corpo se trata.

O alarme também mudou de comportamento, e para melhor: ele acusava **2 de 10** sondas de fora da faixa; agora acusa
**10 de 10**. A assinatura de distância passou a carregar a inclinação e a folga, então um corpo de forma que o treino
não viu deixa de se esconder atrás de uma velocidade conhecida — que era exatamente o defeito que a reconstrução do
alarme tinha nomeado e não conseguia fechar por falta de um descritor de forma.

A perda de treino subiu de 0,0096 para 0,0041 no mesmo orçamento, e isso não é o mérito: era o sintoma. Com a
geometria no condicionamento, o modelo tem o que aprender; sem ela, só tinha o que decorar.

## Arquitetura, perda e representação, na mesma divisão e no mesmo orçamento

`benchmarks/lpm_car_variants.py`, 150 épocas, semente 0, o mesmo dataset (a 150 épocas nada está convergido — o que se
compara é a **direção** de cada decisão, não o valor final):

| variante | o que muda | held-out | dentro do envelope |
|---|---|---|---|
| `largura64` | largura 64 em vez de 128 | **0,1729** | 0,1704 |
| `perda_relativa` | erro de cada desenho dividido pela energia do próprio alvo | **0,1890** | 0,1856 |
| `baseline` | a receita do catálogo | 0,2142 | 0,2087 |
| `sem_geometria` | os descritores continuam no vetor, mas viram constante | 0,2193 | 0,2058 |
| `mlp` | backbone MLP no lugar de atenção | 0,2396 | 0,2321 |

As duas decisões que ajudam apontam para o mesmo lado, e é o lado que o diagnóstico previu: **com 34 corpos, o modelo
tem capacidade demais**. Menos largura melhora 19 % no mesmo orçamento; uma perda que não deixa os desenhos de campo
grande dominarem o gradiente melhora 12 %. Trocar atenção por MLP piora 12 %, então a atenção não é o problema.

O controle é o que fecha o argumento. A 150 épocas, com e sem os descritores de corpo dão o **mesmo** resultado
(0,2142 e 0,2193): a essa altura nenhum dos dois aprendeu. A 400 épocas, com descritores dá **0,1304** e sem eles
**0,2004**. Ou seja: o orçamento de treino só compra alguma coisa quando o modelo sabe de que corpo se trata — o que
é a explicação de a campanha ter concluído, com razão aparente, que mais época não ajudava.

Isso não substitui a correção da representação: nenhuma dessas variantes, sozinha, chega perto do que os descritores de
corpo fizeram (0,1304 com a receita do catálogo). O que elas dizem é o que fazer **depois** — e que a próxima rodada de
2027 deve começar por largura menor e perda relativa, não por mais época.

## O que fica registrado de qualquer forma

- O erro dentro do envelope é a afirmação que a tolerância faz; o agregado mistura os quatro corpos a 60 m/s, que
  extrapolam. O cartão passou a registrar qual número respondeu pela tolerância (`tolerance_basis`) e o veredicto do
  agregado separado (`within_tolerance_aggregate`) — antes lia-se `within_tolerance: true` ao lado de 0,200 contra
  0,17 e parecia contradição.
- O alarme de fora da faixa separava mal as duas causas: quatro corpos apareciam sinalizados com escore 0,02 contra
  limiar 1,5 porque a causa era a **faixa de operação**, não a distância da assinatura. `ood()` devolve
  `extrapolates`, e o cartão conta `held_out_extrapolating` e `held_out_flagged_by_distance` separados.
- O ponto de equilíbrio do `pp_car` usava 1,5 ms como "tempo do solver", que é o tempo de **ler** o campo em disco.
  Com o custo do caso declarado pela família (523 s: 12,21 h de parede para 84 casos em `results/costs.json`), a
  conta fica: inferência ~0,02 s, speedup ~3 × 10⁴, N* ≈ 45 consultas.
