### As três rotas e o caminho direto: o catálogo responde pela fórmula, pelo solver ou pelo modelo

`pinneapple_neural/lpm_routes.py` declara, para cada uma das 69 famílias, as três formas de responder a um caso —
`calculator` (a referência avaliada agora), `solver` (OpenFOAM/CalculiX/OPM rodando um caso) e `surrogate` (o modelo
treinado no espaço). Uma rota `planned` carrega o backend que a tornaria real e o motivo de não estar pronta.

`pinneapple_neural/lpm_direct.py` é o outro pipeline: um projeto entra, o campo da referência sai — fórmula ou solver,
a mesma interface, sem modelo no meio. O resultado diz a rota, o backend, o custo medido e o que a referência declara
não modelar.

`pinneapple_neural/lpm_fidelity.py` mudou de `benchmarks/` para a biblioteca: é dela que as rotas decidem.
