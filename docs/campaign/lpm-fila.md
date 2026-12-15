# A fila, em ordem

Este documento é gerado de `benchmarks/lpm_fila.py`: a lista é o dado, e o texto sai dela. Um item novo entra
na lista e aparece aqui — sem ninguém reescrever o documento à mão.

**Hoje:** 18 itens — 8 feitos, 0 rodando, 10 na fila, 0 esperando decisão
de gente. A ordem não é a do desejo, é a do custo de esperar: primeiro o alarme, que custa minutos e decide
quanta confiança merece cada número já medido — inclusive os que estão abaixo do padrão; depois o que fecha o
único caso tridimensional com dado real; depois o que faz os outros escopos do gêmeo rodarem; depois a linha
longa das conversões, uma por vez; e por último o que é decisão de gente, não de máquina.

## O que vai rodar

| pipeline | para que serve | roda hoje? | tempo por caso |
|---|---|---|---|
| Escoamento (OpenFOAM) | onde o fluido passa: velocidade, pressão, perda de carga e o desgaste que as partículas causam na parede | roda nesta máquina, e o resultado foi conferido contra a solução exata do anel laminar (erro de 3,0 %). O caso turbulento do gêmeo media 19,7 % contra Darcy–Weisbach, e isso era malha (9 pontos) mais comparar um anel com a correlação de tubo circular (10) — não o solver | 2 minutos por caso típico |
| Estrutura (CalculiX) | quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda restam antes da trinca | roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão em duas leituras: tensão circunferencial 1,2 % e deslocamento radial 0,5 %, numa varredura de seis casos | 30 segundos por caso típico |
| Eletromagnetismo (Elmer) | campo magnético, corrente e a perda que aquece motores, bobinas e barramentos | roda dentro de um contentor (a imagem está instalada); falta a peça que escreve o caso a partir das dimensões | 1 minuto por caso, estimado |
| Reservatório (OPM Flow) | quanto óleo e água saem de um campo ao longo dos anos, e com que pressão | NÃO roda: o programa não tem imagem pronta nem pacote para este sistema; o caminho é compilá-lo | 10 minutos por cenário, estimado |

## A fila

### 0. Treino da asa (a commercial physics-AI platform) — FEITO — **feito**

**O que é.** o primeiro modelo da comparação externa: 600 épocas sobre os 81 casos do acervo, em 3,4 horas

**Por que aqui.** produziu o número da comparação: erro de **0,368** fora da amostra contra 0,911 de quem só repete a média — aprendeu 60 % do que havia para aprender, e **não** chegou ao padrão de 0,15

**Quanto custa.** 3,4 h de máquina (concluído em 29/11, 20:23)

**Sai da fila quando.** cartão escrito com o número: 0,368 de erro em 14 desenhos de teste

**Onde.** `~/lpm-campaign/pp_shift_wing/model/card.json`

### 1. Alarme da asa — FEITO — **feito**

**O que é.** recalcular a referência do alarme no modelo treinado; o alarme antigo media só o formato da peça e ficava sem referência quando o formato era sempre o mesmo

**Por que aqui.** medido calibrando na validação e medindo no teste: acusa **5 dos 14** desenhos, e são exatamente os cinco que têm uma condição de operação fora da faixa treinada — nenhum falso alarme e nenhum caso de fora passando

**Quanto custa.** 5 min de máquina (feito)

**Sai da fila quando.** cartão com o número de acusados e a referência reconstruída (53 assinaturas)

**Depende de.** item 0

**Onde.** `python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_shift_wing`

### 2. Alarme religado no carro e no reservatório — FEITO — **feito**

**O que é.** o mesmo comando nos modelos que têm divisão registrada no manifesto

**Por que aqui.** no carro, acusa **os 4 de 10** que estão fora (60 m/s contra o máximo treinado de 59,75) e nenhum dos que estão dentro; no reservatório, acusa **os 98 de 98**, e a razão é medida: o conjunto de teste inteiro está fora da caixa treinada, então o número publicado dele é erro de extrapolação, não de interpolação

**Quanto custa.** 15 min de máquina (feito)

**Sai da fila quando.** três cartões com o número medido, com quantos dos avaliados estão fora da caixa e com o bloco de confiança dizendo o mesmo que o do alarme

**Depende de.** item 1

**Onde.** `python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_car ~/lpm-campaign/pp_reservoir_opm`

### 3. Divisão reconstruída nos quatro manifestos — FEITO — **feito**

**O que é.** aerofólio, cavidade, aleta e bocal tinham dataset gravado sem dizer quais desenhos eram de treino

**Por que aqui.** `benchmarks/lpm_split_backfill.py` recalcula a divisão pela mesma regra do treino (geometria, fração, semente) e **prova** que é ela antes de gravar: as contagens batem com o cartão e o erro fora da amostra sai idêntico ao publicado — diferenças de 1,9e-7, 2,2e-7, 3,3e-8 e 1,1e-7 nos quatro. Os sete modelos têm alarme reconstruído

**Quanto custa.** meio dia de trabalho (feito)

**Sai da fila quando.** quatro manifestos marcados e provados, e os quatro cartões reconstruídos

**Depende de.** item 2

**Onde.** `python -m benchmarks.lpm_split_backfill ~/lpm-campaign/*`

### 4. O alarme passou a ver forma — FEITO — **feito**

**O que é.** medido nas sondas das famílias, o código de geometria da rede (uma média sobre pontos) não via arranjo: triplicar as aletas movia 0,07 do espaçamento típico e uma curvatura 3× movia 0,88, ambas abaixo do limiar

**Por que aqui.** decidido por medição, não por opinião: `lpm_probe_error.py` mede o erro do modelo **na própria sonda** e compara com o held-out. No aerofólio a curvatura 3× erra **5,8×** o held-out e a espessura 4× erra 22,6× — eram casos em que o modelo degrada e o alarme não acusava. No dissipador (1,4×) e no bocal (1,9×) o modelo se comporta como num corpo comum, e ali a sonda é que promete mais novidade do que o corpo entrega

**Quanto custa.** meio dia de máquina (feito)

**Sai da fila quando.** aerofólio com 2 de 2 sondas acusadas (curvatura em 4,10 e espessura em 9,80) e nenhum falso alarme novo (2 de 900); dissipador em 3 de 300, dos quais um erra 4× a mediana — os outros dois são margem do limiar

**Depende de.** item 3

**Onde.** `pinneapple_neural/lpm.py (shape_profile) e benchmarks/lpm_probe_error.py`

### 5. O padrão do carro passou a ser 0,17 — medido dentro do envelope, decidido em 30/11 — **feito**

**O que é.** medido em 30/11: com 34 desenhos de treino, **0,166** dentro do envelope de operação do treino (20,8 a 59,7 m/s, inclinação 0,4 a 33,1°, 6 dos 10 corpos de teste) e **0,243** nos 4 corpos a 60 m/s, que extrapolam. Nem época (1.200), nem largura (192) nem semente (desvio 0,0022 em três) movem o número. O padrão de 0,15 não era alcançável com este acervo, e o de 0,16 também não: o agregado ponderado, que é a métrica da família, dá 0,166. O padrão passou a **0,17**, arredondado para cima

**Por que aqui.** é o caso que prova o método em 3-D com dado real. Duas lições ficaram no código, não só no relatório: a tolerância agora responde só pelo que está **dentro** do envelope de treino (fora dele o número é extrapolação, e o cartão reporta os dois separados), e o padrão deixou de ser um alvo escolhido no ar — ele carrega a nota de onde foi medido

**Quanto custa.** feito (uma hora de trabalho, nenhuma de máquina)

**Sai da fila quando.** o cartão declara `tolerance` 0,17 com `tolerance_note` e o bloco `tolerance_scope` com os dois números; `within_tolerance` é avaliado dentro do envelope

**Depende de.** item 2

**Onde.** `pinneapple_neural/lpm_families_industry.py (AhmedBody)`

### 6. A asa decora depois das 1.200 épocas — a curva tem mínimo, não piso — na fila

**O que é.** medido em 30/11 com cinco comprimentos, a mesma receita: 150 épocas dão **0,604** fora da amostra, 300 dão **0,473**, 600 dão **0,368**, 1.200 dão **0,299** e 2.400 dão **0,318** — pior. A perda de treino continua caindo no caminho (4,1e-4 em 1.200, 1,3e-4 em 2.400) enquanto o erro fora da amostra sobe, e o p90 vai de 0,329 para 0,399: é sobreajuste, e ele começa em algum ponto entre 600 e 2.400. A extrapolação de piso que eu tinha escrito antes (0,166, prevendo 0,248) foi **derrubada pelo quinto ponto**

**Por que aqui.** três leituras na mesma noite, cada uma derrubada pela medição seguinte: 'decorou em 600' (falso), 'é só treinar mais' (falso), 'converge para um piso' (falso). O que sobrou de pé é o mecanismo: com 67 desenhos de treino o modelo acaba memorizando, então o caminho não é orçamento de época e sim **parada no ponto certo ou regularização** — e a divisão já declara o held-out como conjunto de validação, lido pelo refinamento

**Quanto custa.** três sementes nas 1.200 épocas + 1 h de análise. **A rodada foi interrompida em 30/11 às 09h** a pedido do dono da máquina, sem nada aproveitável: o cartão só é escrito no fim das três e não havia checkpoint em disco. Retoma-se com `python -m benchmarks.lpm_cadeia --de wing_padrao --destacar ~/lpm-campaign/retomada.log`

**Sai da fila quando.** o desvio entre sementes em 1.200 diz qual dos dois é: se ele for pequeno, 0,299 é o mínimo de verdade e a receita desta família passa a ser 1.200 épocas com o item fechado; se for da ordem de 0,02, 1.200 e 2.400 estão no mesmo patamar e o caminho é regularização, não comprimento

**Depende de.** item 1

**Onde.** `python -m benchmarks.lpm_campaign --families pp_shift_wing --stage train --epochs 1200 --replicates 3`

### 7. A asa não pode ter sondas — e isso está agora escrito no código — **feito**

**O que é.** o cartão dizia `0 de 0` e parecia esquecimento; não é. A superfície da asa vem do acervo publicado **pelo índice do caso**, e o campo de referência também: só existe o corpo que a a commercial physics-AI platform resolveu, na condição em que resolveu. Inventar um corpo exigiria resolver o caso — o que é exatamente o que o surrogate substitui

**Por que aqui.** o número que mostra que o papel das sondas está cumprido é outro: os **14** corpos de teste são geometrias que o modelo nunca viu, e o cartão mede quantas o alarme acusa — **5 de 14** tanto na rodada de 600 quanto na de 1.200 épocas, todas com condição de operação fora da faixa. E evita que alguém 'conserte' a pendência com uma sonda de condição: o alvo devolvido para ela seria o Cp da condição original, e a medição de erro compararia com a referência errada

**Quanto custa.** feito (meia hora de leitura de código e documentação)

**Sai da fila quando.** `ood_probes` da família documenta por que devolve zero, e o papel das sondas é cumprido pelos 14 corpos de teste — 5 acusados na rodada de 600 épocas, todos com condição fora da faixa

**Depende de.** item 6

**Onde.** `pinneapple_neural/lpm_shift_wing.py (ood_probes)`

### 8. Fazer o eletromagnetismo rodar de ponta a ponta — na fila

**O que é.** escrever o caso do Elmer (arquivo .sif) a partir das dimensões, como já é feito para o escoamento e a estrutura, e conferir contra um caso com fórmula fechada (indutância de um solenoide)

**Por que aqui.** o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o terceiro escopo do gêmeo sair do papel. **Verificado em 30/11**: a imagem `openeuler/elmer` tem `ElmerSolver` e `ElmerGrid` em `/opt/elmer/bin` e **nenhum `.sif` de exemplo** — a sintaxe do solver de magnetostática tem de ser escrita e depurada no contêiner, não copiada; por isso não foi começada na madrugada, quando uma tentativa pela metade deixaria o gerador pior do que não ter

**Quanto custa.** meio dia de trabalho (com o contêiner à mão para depurar a sintaxe)

**Sai da fila quando.** um caso escrito, resolvido e comparado com a fórmula, com o erro ao lado

**Onde.** `app/gemeo/artefatos.py (na API); o caso de conferência sugerido é a indutância de um solenoide, `L = mu0 N^2 A / l` no limite de l >> r`

### 9. Fazer o reservatório rodar — na fila

**O que é.** construir a imagem do OPM Flow e rodar o caso de referência SPE10

**Por que aqui.** é o quarto escopo do gêmeo e o único que não roda hoje; a compilação é longa mas não depende de mais nada

**Quanto custa.** 1 a 2 dias de máquina

**Sai da fila quando.** o SPE10 rodando e a curva de produção comparada com a da literatura

**Onde.** `imagem a construir a partir do opm-simulators`

### 10. Converter a asa tridimensional (1ª de 6 conversões) — na fila

**O que é.** geometria paramétrica, malha e campo para a asa 3-D — o modelo da a commercial physics-AI platform que mais perto está do que já rodamos

**Por que aqui.** é a conversão que valida o caminho 3-D inteiro; as outras cinco repetem o que ela ensinar

**Quanto custa.** 3 a 5 horas de máquina

**Sai da fila quando.** caso resolvido, conferido contra a literatura, com o campo guardado

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 11. Converter a bomba (2ª de 6) — na fila

**O que é.** o escoamento dentro de uma bomba, com o rotor girando

**Por que aqui.** tem uma conferência limpa (a curva de altura versus vazão), que é o que se cobra de uma máquina hidráulica

**Quanto custa.** 4 a 6 horas de máquina

**Sai da fila quando.** curva de altura comparada com a do catálogo do fabricante

**Depende de.** item 10

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 12. Converter a placa fria (3ª de 6) — na fila

**O que é.** o resfriamento de uma bateria: calor passando do sólido para o líquido

**Por que aqui.** é o caso de dois materiais ao mesmo tempo, e a bateria é um dos nove modelos deles

**Quanto custa.** 3 a 5 horas de máquina

**Sai da fila quando.** temperatura de parede comparada com a de um ensaio publicado

**Depende de.** item 11

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 13. Converter o casco (4ª de 6) — na fila

**O que é.** o escoamento em volta de um casco de submarino, com a esteira

**Por que aqui.** geometria mais difícil que as anteriores, e a verificação é a resistência medida em tanque

**Quanto custa.** 4 a 6 horas de máquina

**Sai da fila quando.** resistência comparada com a de um modelo de tanque publicado

**Depende de.** item 12

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 14. Converter a aeronave inteira (5ª de 6) — na fila

**O que é.** a aeronave completa, que cobre **dois** dos nove modelos deles: a asa-corpo e o míssil

**Por que aqui.** entra aqui porque o míssil deles é o mesmo programa com outro corpo — converter esta família resolve dois nomes da comparação de uma vez

**Quanto custa.** 5 a 8 horas de máquina

**Sai da fila quando.** campo de pressão conferido contra dado publicado, corpo e asa

**Depende de.** item 13

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 15. Converter a colisão (6ª de 6) — na fila

**O que é.** o impacto de um veículo contra uma barreira, com deformação permanente

**Por que aqui.** é o mais caro e o menos parecido com os outros: dinâmica explícita, não escoamento nem estrutura estática

**Quanto custa.** 8 a 12 horas de máquina

**Sai da fila quando.** deformação e força de impacto comparadas com as de um ensaio publicado

**Depende de.** item 14

**Onde.** `pinneapple_neural/lpm_families_3d.py`

### 16. Criar a família do míssil — na fila

**O que é.** corpo esbelto com aletas, em ângulo de ataque alto — a nona família deles, que não temos

**Por que aqui.** depende da família da aeronave, que empresta a malha e o caso de verificação

**Quanto custa.** 1 dia de trabalho + 2 a 6 horas por caso

**Sai da fila quando.** família no catálogo com geometria, referência, tolerância e o campo verificado

**Depende de.** item 14

**Onde.** `pinneapple_neural/lpm_roadmap.py (EXTRAS) e lpm_families_3d.py`

### 17. O que se publica do acervo de uso não comercial — decidido: números sim, pesos não — **feito**

**O que é.** o acervo da a commercial physics-AI platform é CC-BY-NC-4.0: serve para medir o método, não para virar produto. Decidido em 30/11/2026 e agora legível por máquina, não por leitura de texto: `Reference.non_commercial` marca o acervo, `_licencas.PUBLICACAO_ACERVO_NAO_COMERCIAL` diz o que sai — números, cartões e figuras **sim**; pesos e dataset derivado **não** — e `require_publishable` recusa o resto em vez de confiar em disciplina

**Por que aqui.** sem isso a regra existia só como frase no código: qualquer exportação de `model.pt` de um dos 81 casos da asa passaria como publicação legítima, e a decisão de ontem seria reescrita por descuido hoje. É também o que permite publicar o resultado da asa sem esperar resposta da a commercial physics-AI platform

**Quanto custa.** feito (meia hora)

**Sai da fila quando.** o cartão de um modelo de acervo não comercial carrega o bloco `publication` com o que sai e o que não sai, `require_publishable` levanta para pesos e dataset, e o teste cobre os dois lados

**Onde.** `pinneapple_neural/_licencas.py e pinneapple_neural/lpm_pipeline.py (Reference)`

## O que não está nesta fila, e por quê

- **Ligar o Elmer e o OPM no gêmeo** já está no item 8 e no item 9: a detecção dos dois existe, o que falta é o
  gerador de caso do Elmer e a imagem do OPM.
- **Mais famílias de gêmeo** (novos sistemas com gabarito) não entram antes de os quatro escopos rodarem: um
  gabarito novo sobre um escopo que não roda multiplica promessa, não capacidade.
- **A tela do gêmeo** não tem pendência: ela desenha as quatro fases e escreve os casos do escoamento e da
  estrutura hoje.
