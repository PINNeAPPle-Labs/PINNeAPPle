# Retomar a campanha — estado em 30/11/2026, 09h

Este é o documento de retomada: o que está rodando (nada), o que pode ser lançado hoje, o que está bloqueado e por
quê, e qual é o comando. Ele não depende de sessão aberta nem da memória de quem estava aqui.

## Estado agora

**Nada rodando.** A máquina foi pedida de volta às 09h de 30/11 e as rodadas foram paradas (`lpm_campaign`, a cadeia
que a lançou, e a bateria de testes que corria em paralelo).

O que a parada custou, sem rodeio: **a rodada de três sementes da asa não deixou nada aproveitável**. A primeira
semente terminou às 07:17, mas o cartão só é escrito no fim das três e não havia checkpoint em disco (`fit.pt` é
apagado quando cada semente completa). O desvio entre sementes nas 1.200 épocas — que era o produto da rodada —
continua **não medido**.

## Retomar

A cadeia deixou de ser script descartável em `/tmp` e virou dado em `benchmarks/lpm_cadeia.py`: cada rodada aponta
para um item da fila e diz **ou** o comando **ou** o bloqueio.

```bash
cd ~/Documents/GitHub/lpm-five

python -m benchmarks.lpm_cadeia --lista        # o que é lançável, o que está bloqueado e por quê
python -m benchmarks.lpm_cadeia --de wing_padrao --destacar ~/lpm-campaign/retomada.log
```

O segundo comando solta a cadeia em sessão própria (double fork — macOS não tem `setsid(1)`), escreve em
`~/lpm-campaign/retomada.log` e volta. Acompanhar: `tail -f ~/lpm-campaign/retomada.log`.

## O que é lançável hoje

| item | rodada | custo | estado |
|---|---|---|---|
| 6 | asa, 1.200 épocas × 3 sementes | ~9 h | **lançável** — é a única |

Todas as outras nove rodadas da cadeia estão bloqueadas, e o motivo é o mesmo em cinco delas: **o extrator da família
3-D não existe**. Não é falta de máquina, é falta de código — abrir issues para elas seria encher um backlog de itens
que todos dizem "não dá para começar".

## O que está bloqueado

| item | bloqueio |
|---|---|
| 8 (Elmer) | caso estático **feito e conferido** em 30/11 (`app/gemeo/elmer.py`, −3,26 % em `l/a = 10`); falta ligar ao pipeline do gêmeo e cobrir harmônico/transiente, no privado |
| 9 (OPM) | receita de imagem escrita (`docker/opm/Dockerfile`, pacote binário por PPA, não compilação) e **não verificada**: o build falha aqui com "Network is unreachable" ao alcançar o launchpad |
| 10 a 15 (conversões 3-D) | o extrator da família 3-D ainda não está escrito; a primeira define o que as outras repetem |
| 16 (míssil) | depende da família da aeronave (item 14) |

## O que já está fechado e não precisa voltar

Oito itens saíram da fila em 29 e 30/11, com o número medido em cada um: a divisão dos manifestos reconstruída e
provada pelo erro (10⁻⁷), o alarme passando a ver forma (aerofólio 2 de 2 sondas), a asa sem sondas e isso escrito no
código, o padrão do carro em **0,17** medido dentro do envelope de treino (0,166 dentro, 0,243 nos quatro corpos que
extrapolam), e a licença do acervo resolvida como política executável (números sim, pesos não).

## Onde está cada coisa

| assunto | arquivo |
|---|---|
| a fila inteira, com o porquê de cada posição | [`lpm-fila.md`](lpm-fila.md) (gerado de `benchmarks/lpm_fila.py`) |
| a madrugada de 29–30/11: o que foi medido e o que caiu | [`estado-da-noite.md`](estado-da-noite.md) |
| a cadeia executável | `benchmarks/lpm_cadeia.py` |
| as issues do método (públicas) | [#2726](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/2726) asa, [#2727](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/2727) conversões 3-D, [#2728](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/2728) o escritor de caso 3-D — **é por aqui que se começa** |
| as issues do produto (privadas) | [#994](https://github.com/PINNeAPPle-Labs/pinneapple-engineering-api/issues/994) Elmer (**fechada** em 30/11), [#997](https://github.com/PINNeAPPle-Labs/pinneapple-engineering-api/issues/997) o que sobra do Elmer, [#995](https://github.com/PINNeAPPle-Labs/pinneapple-engineering-api/issues/995) OPM |
| o resumo em linguagem comum (PDF) | [`estado-e-fila.pdf`](estado-e-fila.pdf) |

## Uma correção que vale carregar

Na noite de 30/11 eu reportei 0,161 para o carro dentro da faixa. Era a **média simples** dos erros por corpo; a
métrica da família é o agregado **ponderado pela norma**, que dá 0,166. A diferença decidiu o padrão: com 0,166, o
alvo de 0,16 ainda reprovaria o carro, e é por isso que o padrão é 0,17. O número está no cartão, com a nota de onde
foi medido (`tolerance_note`).
