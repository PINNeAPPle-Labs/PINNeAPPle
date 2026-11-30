# Estado e fila — o resumo operacional

Gerado em 2026-11-30 04:21. A lista de itens vive em `benchmarks/lpm_fila.py`; este
documento e o PDF (`estado-e-fila.pdf`) são desenhados a partir dela.

## O que vai rodar

| pipeline | para que serve | roda hoje? | tempo por caso |
|---|---|---|---|
| Escoamento (OpenFOAM) | onde o fluido passa: velocidade, pressão, perda de carga e o desgaste que as partículas causam na parede | roda nesta máquina, e o resultado foi conferido contra uma fórmula fechada (erro de 19,7 % na perda de carga de um tubo reto) | 2 minutos por caso típico |
| Estrutura (CalculiX) | quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda restam antes da trinca | roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão (erro de 1,2 %) | 30 segundos por caso típico |
| Eletromagnetismo (Elmer) | campo magnético, corrente e a perda que aquece motores, bobinas e barramentos | roda dentro de um contentor (a imagem está instalada); falta a peça que escreve o caso a partir das dimensões | 1 minuto por caso, estimado |
| Reservatório (OPM Flow) | quanto óleo e água saem de um campo ao longo dos anos, e com que pressão | NÃO roda: o programa não tem imagem pronta nem pacote para este sistema; o caminho é compilá-lo | 10 minutos por cenário, estimado |

## A fila (18 itens: 6 feitos, 9 na fila, 2 esperando decisão)

| # | o que é | por que está nesta posição | quanto custa | estado |
|---|---|---|---|---|
| 0 | Treino da asa (Luminary) — FEITO | produziu o número da comparação: erro de **0,368** fora da amostra contra 0,911 de quem só repete a média — aprendeu 60 % do que havia para aprender, e **não** chegou ao padrão de 0,15 | 3,4 h de máquina (concluído em 29/11, 20:23) | **feito** |
| 1 | Alarme da asa — FEITO | medido calibrando na validação e medindo no teste: acusa **5 dos 14** desenhos, e são exatamente os cinco que têm uma condição de operação fora da faixa treinada — nenhum falso alarme e nenhum caso de fora passando | 5 min de máquina (feito) | **feito** |
| 2 | Alarme religado no carro e no reservatório — FEITO | no carro, acusa **os 4 de 10** que estão fora (60 m/s contra o máximo treinado de 59,75) e nenhum dos que estão dentro; no reservatório, acusa **os 98 de 98**, e a razão é medida: o conjunto de teste inteiro está fora da caixa treinada, então o número publicado dele é erro de extrapolação, não de interpolação | 15 min de máquina (feito) | **feito** |
| 3 | Divisão reconstruída nos quatro manifestos — FEITO | `benchmarks/lpm_split_backfill.py` recalcula a divisão pela mesma regra do treino (geometria, fração, semente) e **prova** que é ela antes de gravar: as contagens batem com o cartão e o erro fora da amostra sai idêntico ao publicado — diferenças de 1,9e-7, 2,2e-7, 3,3e-8 e 1,1e-7 nos quatro. Os sete modelos têm alarme reconstruído | meio dia de trabalho (feito) | **feito** |
| 4 | O alarme passou a ver forma — FEITO | decidido por medição, não por opinião: `lpm_probe_error.py` mede o erro do modelo **na própria sonda** e compara com o held-out. No aerofólio a curvatura 3× erra **5,8×** o held-out e a espessura 4× erra 22,6× — eram casos em que o modelo degrada e o alarme não acusava. No dissipador (1,4×) e no bocal (1,9×) o modelo se comporta como num corpo comum, e ali a sonda é que promete mais novidade do que o corpo entrega | meio dia de máquina (feito) | **feito** |
| 5 | O carro não cabe no padrão nem dentro da faixa — e a semente não explica a diferença | é o caso que prova o método em 3-D com dado real, e a medição muda o que fazer: nem época, nem largura, nem semente movem o número, então o que falta não é máquina, é **corpo simulado**. O padrão de 0,15 não é alcançável com 34 desenhos de treino, e o número honesto desta família hoje é **0,16 dentro da faixa** e 0,20 no agregado. Enquanto não houver mais desenhos, o carro é vendido como caso de solver, não de modelo | novo: mais geometrias de CFD (cada uma custa uma rodada de solver) ou a decisão escrita de mudar o padrão | decisão |
| 6 | A asa decora depois das 1.200 épocas — a curva tem mínimo, não piso | três leituras na mesma noite, cada uma derrubada pela medição seguinte: 'decorou em 600' (falso), 'é só treinar mais' (falso), 'converge para um piso' (falso). O que sobrou de pé é o mecanismo: com 67 desenhos de treino o modelo acaba memorizando, então o caminho não é orçamento de época e sim **parada no ponto certo ou regularização** — e a divisão já declara o held-out como conjunto de validação, lido pelo refinamento | três sementes nas 1.200 épocas (rodando, ~2,5 h) + 1 h de análise | **rodando agora** |
| 7 | A asa não pode ter sondas — e isso está agora escrito no código | o número que mostra que o papel das sondas está cumprido é outro: os **14** corpos de teste são geometrias que o modelo nunca viu, e o cartão mede quantas o alarme acusa — **5 de 14** tanto na rodada de 600 quanto na de 1.200 épocas, todas com condição de operação fora da faixa. E evita que alguém 'conserte' a pendência com uma sonda de condição: o alvo devolvido para ela seria o Cp da condição original, e a medição de erro compararia com a referência errada | feito (meia hora de leitura de código e documentação) | **feito** |
| 8 | Fazer o eletromagnetismo rodar de ponta a ponta | o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o terceiro escopo do gêmeo sair do papel. **Verificado em 30/11**: a imagem `openeuler/elmer` tem `ElmerSolver` e `ElmerGrid` em `/opt/elmer/bin` e **nenhum `.sif` de exemplo** — a sintaxe do solver de magnetostática tem de ser escrita e depurada no contêiner, não copiada; por isso não foi começada na madrugada, quando uma tentativa pela metade deixaria o gerador pior do que não ter | meio dia de trabalho (com o contêiner à mão para depurar a sintaxe) | na fila |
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

- **O carro ainda não cabe no padrão** (0,20 de erro contra 0,15 exigido), e três vezes mais treino não mudou o número: o que falta é corpo simulado. Item 5.
- **A asa também não** (0,32 contra 0,15), e mais treino piora: o erro fora da amostra é mínimo em 1.200 épocas (0,30) e sobe depois. O caminho é parar no ponto certo. Item 6.
- **A licença do acervo impede tratá-lo como produto**: a regra já está no código, a decisão de publicação não. Item 17.
- **O míssil ainda não é família nossa** (entrou no mapa; depende da aeronave). Item 16.
- **Seis dos oito casos precisam da simulação tridimensional montada.** Itens 10 a 15.
- **O OPM Flow não roda** (sem imagem pronta nem pacote; o caminho é compilar). Item 9.
- **O Elmer roda, mas ainda não escreve o caso sozinho.** Item 8.
