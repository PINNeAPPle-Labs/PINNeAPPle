O Large Physics Model é agora um nó de flow (`lpm.design_space`, em `pinneapple_flow/nodes/lpm.py`), que era a
capability medida da biblioteca que um usuário não conseguia abrir no Studio e obter os mesmos números. O nó constrói a
família de elipses e chama `fit` com `batch_designs` — a opção que torna mil designs treináveis — e reporta o erro
relativo L2 em designs que o ajuste nunca viu, o pior deles, a dispersão do ensemble e o custo, ao lado do número que
`examples/lpm_design_space/experiment.json` carrega, para que o resultado seja comparável ao manifesto em vez de
acreditado. A entrada `not_convertible` do inventário virou o flow.
