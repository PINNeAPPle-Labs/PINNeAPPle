# A fila, em ordem

Este documento é gerado de `benchmarks/lpm_fila.py`: a lista é o dado, e o texto sai dela. Um item novo entra
na lista e aparece aqui — sem ninguém reescrever o documento à mão.

**Hoje:** 14 itens — 1 rodando, 12 na fila, 1 esperando decisão
de gente. A ordem não é a do desejo, é a do custo de esperar: primeiro o que custa minutos e muda a confiança
no que já foi medido, depois o que fecha o único caso tridimensional com dado real, depois o que faz os outros
escopos do gêmeo rodarem, depois a linha longa, e por último o que é decisão, não máquina.

## O que vai rodar

| pipeline | para que serve | roda hoje? | tempo por caso |
|---|---|---|---|
| Escoamento (OpenFOAM) | onde o fluido passa: velocidade, pressão, perda de carga e o desgaste que as partículas causam na parede | roda nesta máquina, e o resultado foi conferido contra uma fórmula fechada (erro de 19,7 % na perda de carga de um tubo reto) | 2 minutos por caso típico |
| Estrutura (CalculiX) | quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda restam antes da trinca | roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão (erro de 1,2 %) | 30 segundos por caso típico |
| Eletromagnetismo (Elmer) | campo magnético, corrente e a perda que aquece motores, bobinas e barramentos | roda dentro de um contentor (a imagem está instalada); falta o gerador de caso, que é o próximo item | 1 minuto por caso, estimado |
| Reservatório (OPM Flow) | quanto óleo e água saem de um campo ao longo dos anos, e com que pressão | NÃO roda: o programa não tem imagem pronta nem pacote para este sistema; o caminho é compilá-lo | 10 minutos por cenário, estimado |

## A fila

### 0. Terminar o treino da asa (Luminary) — **rodando agora**

**O que é.** o primeiro modelo da comparação externa, rodando 600 épocas sobre os 81 casos do acervo

**Por que aqui.** está em execução e é ele que produz o número da comparação; parar agora perderia 4 horas

**Quanto custa.** termina por volta das 21:20

**Sai da fila quando.** o cartão com o erro fora da amostra escrito nele

**Onde.** `python -m benchmarks.lpm_campaign --families pp_shift_wing --scale full`

### 1. Religar o alarme no modelo da asa — na fila

**O que é.** recalcular a referência do alarme de fora da faixa com o modelo que acabou de ser treinado — o alarme media só o formato da peça, e num caso em que o formato é sempre o mesmo (o carro) ele ficava sem referência e nunca tocava

**Por que aqui.** custa cinco minutos e é o que decide se o número da asa pode ser usado: um modelo que não avisa quando não sabe entrega o erro com cara de resultado

**Quanto custa.** 5 minutos de máquina

**Sai da fila quando.** as dez sondas de fora da faixa medidas, com o número de acusadas escrito no cartão

**Depende de.** item 0

**Onde.** `python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_shift_wing`

### 2. Religar o alarme nos outros modelos já treinados — na fila

**O que é.** o mesmo comando, um por modelo: asa, carro, aerofólio, bocal, cavidade

**Por que aqui.** mesma razão do item 1, e é barato enquanto o resto da fila espera

**Quanto custa.** 10 minutos de máquina

**Sai da fila quando.** todos os cartões com o número de sondas acusadas medido, nenhum com referência vazia

**Depende de.** item 1

**Onde.** `python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/*`

### 3. Fazer o carro caber no padrão — na fila

**O que é.** o único caso tridimensional com dado real de simulação está em 0,203 de erro contra 0,15 exigidos

**Por que aqui.** é o caso que prova que o método funciona em 3-D com dado de verdade; enquanto não fecha, o carro é vendido como caso de solver, não de modelo

**Quanto custa.** 1 hora de máquina

**Sai da fila quando.** erro fora da amostra ≤ 0,15, ou a decisão escrita de mudar o padrão (com o motivo)

**Depende de.** item 2

**Onde.** `python -m benchmarks.lpm_campaign --families pp_car --scale full`

### 4. Fazer o eletromagnetismo rodar de ponta a ponta — na fila

**O que é.** escrever o caso do Elmer (arquivo .sif) a partir das dimensões, como já é feito para o escoamento e a estrutura, e conferir contra um caso com fórmula fechada (indutância de um solenoide)

**Por que aqui.** o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o terceiro escopo do gêmeo sair do papel

**Quanto custa.** meio dia de trabalho

**Sai da fila quando.** um caso escrito, resolvido e comparado com a fórmula, com o erro ao lado

**Depende de.** item 2

**Onde.** `app/gemeo/artefatos.py (na API)`

### 5. Fazer o reservatório rodar — na fila

**O que é.** construir a imagem do OPM Flow e rodar o caso de referência SPE10

**Por que aqui.** é o quarto escopo do gêmeo e o único que não roda hoje; a compilação é longa mas não depende de mais nada

**Quanto custa.** 1 a 2 dias de máquina

**Sai da fila quando.** o SPE10 rodando e a curva de produção comparada com a da literatura

**Depende de.** item 2

**Onde.** `imagem a construir a partir do opm-simulators`

### 6. Converter a asa tridimensional (6 conversões, a 1ª) — na fila

**O que é.** geometria paramétrica, malha e campo para a asa 3-D — o modelo da Luminary que mais perto está do que já rodamos

**Por que aqui.** é a conversão que valida o caminho 3-D inteiro; as outras cinco repetem o que ela ensinar

**Quanto custa.** 3 a 5 horas de máquina

**Sai da fila quando.** caso resolvido, conferido contra a literatura, com o campo guardado

**Depende de.** item 5

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 7. Converter a bomba (2ª de 6) — na fila

**O que é.** o escoamento dentro de uma bomba, com o rotor girando

**Por que aqui.** tem uma conferência limpa (a curva de altura versus vazão), que é o que se cobra de uma máquina hidráulica

**Quanto custa.** 4 a 6 horas de máquina

**Sai da fila quando.** curva de altura comparada com a do catálogo do fabricante

**Depende de.** item 6

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 8. Converter a placa fria (3ª de 6) — na fila

**O que é.** o resfriamento de uma bateria: calor passando do sólido para o líquido

**Por que aqui.** é o caso de dois materiais ao mesmo tempo, e a bateria é um dos nove modelos deles

**Quanto custa.** 3 a 5 horas de máquina

**Sai da fila quando.** temperatura de parede comparada com a de um ensaio publicado

**Depende de.** item 7

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 9. Converter o casco (4ª de 6) — na fila

**O que é.** o escoamento em volta de um casco de submarino, com a esteira

**Por que aqui.** geometria mais difícil que as anteriores, e a verificação é a resistência medida em tanque

**Quanto custa.** 4 a 6 horas de máquina

**Sai da fila quando.** resistência comparada com a de um modelo de tanque publicado

**Depende de.** item 8

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 10. Converter a aeronave inteira (5ª de 6) — na fila

**O que é.** a aeronave completa, que cobre **dois** dos nove modelos deles: a asa-corporpo e o míssil

**Por que aqui.** entra aqui porque o míssil deles é o mesmo programa com outro corpo — converter esta família resolve dois nomes da comparação de uma vez

**Quanto custa.** 5 a 8 horas de máquina

**Sai da fila quando.** campo de pressão conferido contra dado publicado, corpo e asa

**Depende de.** item 9

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 11. Converter a colisão (6ª de 6) — na fila

**O que é.** o impacto de um veículo contra uma barreira, com deformação permanente

**Por que aqui.** é o mais caro e o menos parecido com os outros: dinâmica explícita, não escoamento nem estrutura estática

**Quanto custa.** 8 a 12 horas de máquina

**Sai da fila quando.** deformação e força de impacto comparadas com as de um ensaio publicado

**Depende de.** item 10

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 12. Criar a família do míssil — na fila

**O que é.** corpo esbelto com aletas, em ângulo de ataque alto — a nona família deles, que não temos

**Por que aqui.** depende da família da aeronave (item 10), que empresta a malha e o caso de verificação

**Quanto custa.** 1 dia de trabalho + 2 a 6 horas por caso

**Sai da fila quando.** família no catálogo com geometria, referência, tolerância e o campo verificado

**Depende de.** item 10

**Onde.** `pinneapple_neural/lpm_roadmap.py (EXTRAS) e lpm_families_3d.py`

### 13. Decidir o que se publica — decisão

**O que é.** o acervo de referência é de uso não comercial: serve para medir, não para virar produto

**Por que aqui.** a regra já está no código (um modelo tocado por ele só pode ser declarado `validation-only`); o que falta é uma decisão de gente, e ela não bloqueia nenhum item acima

**Quanto custa.** uma conversa

**Sai da fila quando.** a decisão escrita na página do relatório e no cartão do modelo

**Onde.** `docs/campaign/lpm-fila.md`

## O que não está nesta fila, e por quê

- **Ligar o Elmer e o OPM no gêmeo** já está no item 4 e no item 5: a detecção dos dois existe, o que falta é o
  gerador de caso do Elmer e a imagem do OPM.
- **Mais famílias de gêmeo** (novos sistemas com gabarito) não entram antes de os quatro escopos rodarem: um
  gabarito novo sobre um escopo que não roda multiplica promessa, não capacidade.
- **A tela do gêmeo** não tem pendência: ela desenha as quatro fases e escreve os casos do escoamento e da
  estrutura hoje.
