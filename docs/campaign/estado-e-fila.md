# Estado e fila — o resumo operacional

Gerado em 2026-11-29 23:00. A lista de itens vive em `benchmarks/lpm_fila.py`; este
documento e o PDF (`estado-e-fila.pdf`) são desenhados a partir dela.

## O que vai rodar

| pipeline | para que serve | roda hoje? | tempo por caso |
|---|---|---|---|
| Escoamento (OpenFOAM) | onde o fluido passa: velocidade, pressão, perda de carga e o desgaste que as partículas causam na parede | roda nesta máquina, e o resultado foi conferido contra uma fórmula fechada (erro de 19,7 % na perda de carga de um tubo reto) | 2 minutos por caso típico |
| Estrutura (CalculiX) | quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda restam antes da trinca | roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão (erro de 1,2 %) | 30 segundos por caso típico |
| Eletromagnetismo (Elmer) | campo magnético, corrente e a perda que aquece motores, bobinas e barramentos | roda dentro de um contentor (a imagem está instalada); falta a peça que escreve o caso a partir das dimensões | 1 minuto por caso, estimado |
| Reservatório (OPM Flow) | quanto óleo e água saem de um campo ao longo dos anos, e com que pressão | NÃO roda: o programa não tem imagem pronta nem pacote para este sistema; o caminho é compilá-lo | 10 minutos por cenário, estimado |

## A fila (18 itens: 4 feitos, 13 na fila, 1 esperando decisão)

| # | o que é | por que está nesta posição | quanto custa | estado |
|---|---|---|---|---|
| 0 | Treino da asa (Luminary) — FEITO | produziu o número da comparação: erro de **0,368** fora da amostra contra 0,911 de quem só repete a média — aprendeu 60 % do que havia para aprender, e **não** chegou ao padrão de 0,15 | 3,4 h de máquina (concluído em 29/11, 20:23) | **feito** |
| 1 | Alarme da asa — FEITO | medido calibrando na validação e medindo no teste: acusa **5 dos 14** desenhos, e são exatamente os cinco que têm uma condição de operação fora da faixa treinada — nenhum falso alarme e nenhum caso de fora passando | 5 min de máquina (feito) | **feito** |
| 2 | Alarme religado no carro e no reservatório — FEITO | no carro, acusa **os 4 de 10** que estão fora (60 m/s contra o máximo treinado de 59,75) e nenhum dos que estão dentro; no reservatório, acusa **os 98 de 98**, e a razão é medida: o conjunto de teste inteiro está fora da caixa treinada, então o número publicado dele é erro de extrapolação, não de interpolação | 15 min de máquina (feito) | **feito** |
| 3 | Divisão reconstruída nos quatro manifestos — FEITO | `benchmarks/lpm_split_backfill.py` recalcula a divisão pela mesma regra do treino (geometria, fração, semente) e **prova** que é ela antes de gravar: as contagens batem com o cartão e o erro fora da amostra sai idêntico ao publicado — diferenças de 1,9e-7, 2,2e-7, 3,3e-8 e 1,1e-7 nos quatro. Os sete modelos têm alarme reconstruído | meio dia de trabalho (feito) | **feito** |
| 4 | O código de geometria do alarme é cego a parte das mudanças de forma — EM ANDAMENTO | é o alarme que decide se um caso pode ser respondido; ele funciona na condição de operação e falha em parte da forma, e o `geo()` é uma DeepSets de média e máximo sobre uma MLP — média sobre pontos não vê arranjo. As duas réguas separadas (forma e condição) já estão no lugar; o que falta é o descritor enxergar. Feito até aqui: um descritor de forma determinístico (`shape_profile`, D2 + eixos + normais) entrou na assinatura como terceiro bloco. Numa chapa com 40 aletas contra 2 a 7 de treino ele acusa, e a espessura 4× do aerofólio passou a acusar em 9,8 (antes, com uma régua só, ficava em 0,02). **Não mudou ainda** o veredicto das três sondas reais: curvatura 1,22, aletas 0,90, razão de área 0,11 — todas abaixo do limiar de 1,5, e no fin e no bocal os corpos de fato caem dentro do espalhamento de treino. O resto do item é decidir se o caminho é descritor melhor ou sonda mais dura | 1 dia de trabalho + 1 a 2 h de máquina por modelo (meio dia feito) | na fila |
| 5 | Fazer o carro caber no padrão | é o caso que prova que o método funciona em 3-D com dado de verdade; enquanto não fecha, o carro é vendido como caso de solver, não de modelo | 1 hora de máquina | na fila |
| 6 | Entender por que a asa decora o treino | é o número da comparação externa, e mais épocas não resolvem — a perda de treino já está no chão. O caminho é regularização e representação do campo, não tempo de máquina | 1 dia de investigação + 3 a 4 h de máquina por tentativa | na fila |
| 7 | Definir as sondas de fora da faixa da asa | as outras famílias declaram entre 8 e 12 sondas; sem elas o alarme da asa não tem como ser auditado, e é justamente a asa que vai à comparação externa | meio dia de trabalho | na fila |
| 8 | Fazer o eletromagnetismo rodar de ponta a ponta | o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o terceiro escopo do gêmeo sair do papel | meio dia de trabalho | na fila |
| 9 | Fazer o reservatório rodar | é o quarto escopo do gêmeo e o único que não roda hoje; a compilação é longa mas não depende de mais nada | 1 a 2 dias de máquina | na fila |
| 10 | Converter a asa tridimensional (1ª de 6 conversões) | é a conversão que valida o caminho 3-D inteiro; as outras cinco repetem o que ela ensinar | 3 a 5 horas de máquina | na fila |
| 11 | Converter a bomba (2ª de 6) | tem uma conferência limpa (a curva de altura versus vazão), que é o que se cobra de uma máquina hidráulica | 4 a 6 horas de máquina | na fila |
| 12 | Converter a placa fria (3ª de 6) | é o caso de dois materiais ao mesmo tempo, e a bateria é um dos nove modelos deles | 3 a 5 horas de máquina | na fila |
| 13 | Converter o casco (4ª de 6) | geometria mais difícil que as anteriores, e a verificação é a resistência medida em tanque | 4 a 6 horas de máquina | na fila |
| 14 | Converter a aeronave inteira (5ª de 6) | entra aqui porque o míssil deles é o mesmo programa com outro corpo — converter esta família resolve dois nomes da comparação de uma vez | 5 a 8 horas de máquina | na fila |
| 15 | Converter a colisão (6ª de 6) | é o mais caro e o menos parecido com os outros: dinâmica explícita, não escoamento nem estrutura estática | 8 a 12 horas de máquina | na fila |
| 16 | Criar a família do míssil | depende da família da aeronave, que empresta a malha e o caso de verificação | 1 dia de trabalho + 2 a 6 horas por caso | na fila |
| 17 | Decidir o que se publica | a regra já está no código (um modelo tocado por ele só pode ser declarado `validation-only`); o que falta é uma decisão de gente, e ela não bloqueia nenhum item acima | uma conversa | decisão |

São cerca de 48 horas de simulação somando as conversões que já têm tamanho conhecido.

## O que ainda não temos

- **O carro ainda não cabe no padrão** (0,20 de erro contra 0,15 exigido). Item 5.
- **A asa também não** (0,368 contra 0,15): o modelo decorou os 53 desenhos de treino, e isso é problema de método, não de tempo de máquina. Item 6.
- **Seis dos oito casos precisam da simulação tridimensional montada.** Itens 10 a 15.
- **O OPM Flow não roda** (sem imagem pronta nem pacote; o caminho é compilar). Item 9.
- **O Elmer roda, mas ainda não escreve o caso sozinho.** Item 8.
- **O alarme quase não distingue forma**: só a condição de operação o move. Item 4.
- **A licença do acervo impede tratá-lo como produto**: a regra já está no código, a decisão de publicação não. Item 17.
- **O míssil ainda não é família nossa** (entrou no mapa; depende da aeronave). Item 16.
