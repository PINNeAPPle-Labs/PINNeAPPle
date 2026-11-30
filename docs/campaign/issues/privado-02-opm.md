## O que é

O quarto escopo do gêmeo é o único que não roda: falta o simulador de reservatório. O OPM Flow não tem imagem pronta
nem pacote para esta máquina, então o caminho é compilá-lo — 1 a 2 dias de máquina, medidos como estimativa e ainda
não como fato.

## Por que importa

Sem ele, o gêmeo cobre escoamento, estrutura e eletromagnetismo e não cobre reservatório; e a campanha pública tem uma
família (`pp_reservoir_opm`, SPE10) que não pode ser medida porque o solver não roda. É o item 9 da fila pública.

## Caminho

1. Compilar o OPM Flow em contêiner (receita ainda inexistente neste repositório; a campanha PINNeAPPle-SimR usou
   Docker com o deck SPE10 em `~/simr-data`).
2. Rodar o deck SPE10 e guardar o resultado com procedência.
3. Alimentar a família da campanha pública com o que o solver escreveu, e medir o erro do surrogate contra ele.

## Pronto quando

A imagem existe, o deck roda, e o número do reservatório aparece num cartão com a mesma estrutura dos outros — split,
referência fora da faixa e erro fora da amostra.

## O que ainda não sabemos

O custo real da compilação. As 36 h são estimativa; a primeira coisa a fazer é medir, e substituir o número por ele.
