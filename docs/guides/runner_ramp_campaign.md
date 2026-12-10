# O experimento das rampas como pipeline

O canal de corrida foi medido numa campanha (R0, o canal sem rampa, mais as variantes V02–V06 do CAD). Duas partes já
estavam na biblioteca: `pinneapple_design.geometry.runner_ramp` descreve as cinco variantes em coordenadas globais e
`validar()` as confere contra as alturas publicadas do CAD; `pinneapple_simulation.pipelines.field_lines` tem as linhas
de amostragem, as janelas e o pós-processamento. O que faltava era o experimento inteiro num só lugar.

```python
from pinneapple_simulation.pipelines.runner_ramp_campaign import plano, executar, comparar_referencia

p = plano(casos=["R0", "V02", "V03", "V04", "V05", "V06"])
p["casos"]            # a ordem em que foram pedidos
p["validacao_cad"]    # o pior desvio medido contra o CAD publicado, e a tolerância
executar(p, "saida", n_procs=8)
```

## `plano()` — o que prova que dois lados rodam o mesmo experimento

`plano()` não toca em solver nenhum e não depende do relógio nem da máquina. Duas chamadas com os mesmos argumentos
devolvem o mesmo dicionário, e `digesto(plano())` é o mesmo `sha256` nos dois lados. É isso que faz dele citável num
relatório: um plano, não uma descrição de plano.

| Chave | O que traz |
|---|---|
| `casos` | R0 e as variantes do CAD, na ordem pedida |
| `geometria` | por caso: o canal (R0) ou os parâmetros da rampa, em metros |
| `validacao_cad` | o pior desvio das alturas contra o CAD publicado, e a tolerância de 3 mm |
| `malha` | tamanho de fundo, de parede, camadas, níveis de refino e se as células internas são removidas |
| `linhas` | as oito linhas: quatro na especificação (a 0,575 m), quatro a 10 mm da parede |
| `janelas` | início, fim, `dt_amostragem`, `t_fim` |
| `entrada` | a condição de entrada, com unidade |
| `pos_processamento` | as funções de `field_lines` que fecham a conta |

## `executar()` — sem solver, ele diz o que falta

Sem `interFoam` no `PATH`, `executar()` devolve `status="missing_solver"`, a lista `falta` e não escreve nada. Com o
solver, escreve `plano.json` na pasta e devolve `status="ready"`; a chamada ao caso nativo continua sendo a do estudo
de CFD, que este módulo não duplica.

## A referência

`REFERENCIA_R0` traz os quatro picos de `k` que a campanha mediu para o canal sem rampa, a 0,575 m da entrada, com a
tolerância que o próprio estudo declarou para uma repetição do mesmo caso. `comparar_referencia(medido)` devolve o que
ficou dentro, o que ficou fora com o desvio, e o que a rodada **não mediu** — ausente não é dentro da tolerância.
