Cada análise que a biblioteca declara é agora um nó do Flow Studio, gerado a partir do próprio cartão dela
(`pinneapple_flow/nodes/analysis_cards.py`, `analysis.<id>`): o formulário é o que a análise declara — entradas com
unidade e faixa de validade, pré-preenchidas pelo exemplo do cartão — e as portas de saída são as saídas declaradas,
com o nome que a análise lhes dá. Por isso um número viaja **pelo nome** de uma análise para outra: `f` de
`pipe.friction_factor` entra em `f` de `pipe.darcy_pressure_drop` por uma aresta, e uma porta ligada ganha do valor do
formulário. O desfecho do passo é o status que a análise devolve: `insufficient_data` e `not_applicable` viram um nó
que não rodou, com a razão da própria análise, em vez de um erro com traceback; `warning` e `bad` são levados com a
severidade, e o parâmetro `stop_on` deixa o flow parar num julgamento em vez de carregá-lo adiante.

O exemplo `analyses/analysis_chain` roda as duas análises de ponta a ponta e está registrado em
`flows/examples/measured.json` (`done`). O `python -m pinneapple_flow coverage` lista os nós novos e o gate volta a
passar — junto com as razões que faltavam para 33 módulos públicos, entre eles a fachada `pinneapple/*.py` do #3280.
De quebra, dois defeitos que o `main` carregava: o nó `lpm.design_space` chamava uma regra de decisão inexistente
(`KeyError: unknown rule`) e só não quebrava porque o teste usava um contexto falso, e o inventário de exemplos
marcava `lpm_design_space` com um status que não existe.
