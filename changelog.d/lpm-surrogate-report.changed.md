### O documento da estratégia passa a ser o documento dos modelos substitutos

`benchmarks/lpm_strategy` montava um PDF sobre os sessenta e nove espaços de projeto. A pergunta que ele respondia
deixou de ser a pergunta: pela regra de produto — **se o campo cabe numa fórmula, não é caso de uso de surrogate** —
sobram oito famílias em que um modelo paga, e é sobre elas que o documento precisa falar.

`benchmarks/lpm_surrogate_report` gera esse documento a partir do código: as oito famílias com o **solver de cada uma**
(OpenFOAM em três, CalculiX numa, campanha publicada em três, corpus da a commercial physics-AI platform numa), o custo medido por projeto, o
espaço de projeto da receita, a verificação de cada campo, a ordem de execução e o que cada família ensina ao pipeline.
As sessenta e duas restantes aparecem numa tabela: elas respondem por calculadora ou por solver, e o que falta nelas é
integração — que já existe —, não treino. O maquinário de página (A4, tabela com quebra, nota em vermelho) saiu para
`benchmarks/lpm_pdf`, para o segundo documento não nascer copiando o primeiro.

`benchmarks/lpm_shift_wing` passou a gravar cada caso compactado ao lado do cru: uma queda na última volta custava o
download inteiro, e custou de fato — setenta e nove casos de oitenta e dois. Agora a retomada aproveita o que já foi
feito.
