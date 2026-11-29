# Estado e fila — o resumo operacional

Gerado em 2026-11-29 20:29. A lista de itens vive em `benchmarks/lpm_fila.py`; este
documento e o PDF (`estado-e-fila.pdf`) são desenhados a partir dela.

## O que vai rodar

| pipeline | para que serve | roda hoje? | tempo por caso |
|---|---|---|---|
| Escoamento (OpenFOAM) | onde o fluido passa: velocidade, pressão, perda de carga e o desgaste que as partículas causam na parede | roda nesta máquina, e o resultado foi conferido contra uma fórmula fechada (erro de 19,7 % na perda de carga de um tubo reto) | 2 minutos por caso típico |
| Estrutura (CalculiX) | quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda restam antes da trinca | roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão (erro de 1,2 %) | 30 segundos por caso típico |
| Eletromagnetismo (Elmer) | campo magnético, corrente e a perda que aquece motores, bobinas e barramentos | roda dentro de um contentor (a imagem está instalada); falta o gerador de caso, que é o próximo item | 1 minuto por caso, estimado |
| Reservatório (OPM Flow) | quanto óleo e água saem de um campo ao longo dos anos, e com que pressão | NÃO roda: o programa não tem imagem pronta nem pacote para este sistema; o caminho é compilá-lo | 10 minutos por cenário, estimado |

## A fila (16 itens: 2 feitos, 13 na fila, 1 esperando decisão)

| # | o que é | por que está nesta posição | quanto custa | estado |
|---|---|---|---|---|
| 0 | Treino da asa (Luminary) — FEITO | produziu o número da comparação: erro de **0,368** fora da amostra contra 0,911 de quem só repete a média — aprendeu 60 % do que havia para aprender, e **não** chegou ao padrão de 0,15 | 3,4 h de máquina (concluído em 29/11, 20:23) | **feito** |
| 1 | Alarme da asa — FEITO | medido depois da correção, calibrando na validação e medindo no teste: acusa **5 dos 14** desenhos de teste, e os cinco têm, de fato, uma condição de operação fora da faixa treinada — nenhum falso alarme entre os nove que estão dentro, e nenhum dos que estão fora passou sem alarme. No carro, o mesmo comando acusa **os 4 de 10** que estão fora (a 60 m/s, acima do máximo treinado de 59,75) | 5 min de máquina (feito) | **feito** |
| 2 | Religar o alarme nos outros modelos já treinados | mesma razão do item 1, e é barato enquanto o resto da fila espera: sem isso, cada número já publicado vale menos do que aparenta | 10 minutos de máquina | na fila |
| 3 | Fazer o carro caber no padrão | é o caso que prova que o método funciona em 3-D com dado de verdade; enquanto não fecha, o carro é vendido como caso de solver, não de modelo | 1 hora de máquina | na fila |
| 4 | Entender por que a asa decora o treino | é o número da comparação externa, e mais épocas não resolvem — a perda de treino já está no chão. O caminho é regularização e representação do campo, não tempo de máquina | 1 dia de investigação + 3 a 4 h de máquina por tentativa | na fila |
| 5 | Definir as sondas de fora da faixa da asa | as outras famílias declaram entre 8 e 12 sondas; sem elas o alarme da asa não tem como ser auditado, e é justamente a asa que vai à comparação externa | meio dia de trabalho | na fila |
| 6 | Fazer o eletromagnetismo rodar de ponta a ponta | o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o terceiro escopo do gêmeo sair do papel | meio dia de trabalho | na fila |
| 7 | Fazer o reservatório rodar | é o quarto escopo do gêmeo e o único que não roda hoje; a compilação é longa mas não depende de mais nada | 1 a 2 dias de máquina | na fila |
| 8 | Converter a asa tridimensional (1ª de 6 conversões) | é a conversão que valida o caminho 3-D inteiro; as outras cinco repetem o que ela ensinar | 3 a 5 horas de máquina | na fila |
| 9 | Converter a bomba (2ª de 6) | tem uma conferência limpa (a curva de altura versus vazão), que é o que se cobra de uma máquina hidráulica | 4 a 6 horas de máquina | na fila |
| 10 | Converter a placa fria (3ª de 6) | é o caso de dois materiais ao mesmo tempo, e a bateria é um dos nove modelos deles | 3 a 5 horas de máquina | na fila |
| 11 | Converter o casco (4ª de 6) | geometria mais difícil que as anteriores, e a verificação é a resistência medida em tanque | 4 a 6 horas de máquina | na fila |
| 12 | Converter a aeronave inteira (5ª de 6) | entra aqui porque o míssil deles é o mesmo programa com outro corpo — converter esta família resolve dois nomes da comparação de uma vez | 5 a 8 horas de máquina | na fila |
| 13 | Converter a colisão (6ª de 6) | é o mais caro e o menos parecido com os outros: dinâmica explícita, não escoamento nem estrutura estática | 8 a 12 horas de máquina | na fila |
| 14 | Criar a família do míssil | depende da família da aeronave (item 12), que empresta a malha e o caso de verificação | 1 dia de trabalho + 2 a 6 horas por caso | na fila |
| 15 | Decidir o que se publica | a regra já está no código (um modelo tocado por ele só pode ser declarado `validation-only`); o que falta é uma decisão de gente, e ela não bloqueia nenhum item acima | uma conversa | decisão |

São cerca de 48 horas de simulação somando as conversões que já têm tamanho conhecido.

## O que ainda não temos

- **O carro ainda não cabe no padrão** (0,20 de erro contra 0,15 exigido). Item 3.
- **A asa também não** (0,368 contra 0,15): o modelo decorou os 53 desenhos de treino, e isso é problema de método, não de tempo de máquina. Item 4.
- **Seis dos oito casos precisam da simulação tridimensional montada.** Itens 8 a 13.
- **O OPM Flow não roda** (sem imagem pronta nem pacote; o caminho é compilar). Item 7.
- **O Elmer roda, mas ainda não escreve o caso sozinho.** Item 6.
- **A licença do acervo impede tratá-lo como produto**: a regra já está no código, a decisão de publicação não. Item 15.
- **O míssil ainda não é família nossa** (entrou no mapa; depende da aeronave). Item 14.
