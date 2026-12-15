### O corpus da a commercial physics-AI platform entra como validação externa, e a fila passa a ser um comando

`pp_shift_wing` lê o `SHIFT-Wing` da a commercial physics-AI platform — oito variantes do CRM da NASA, M = 0,5, pressão de parede na
malha adaptada — e mede o modelo contra um solver que não é nosso. O corpus é `cc-by-nc-4.0`: o cartão diz
`validation-only`, e `require_validation_usage` recusa outra declaração.

`benchmarks/lpm_shift_wing` baixa, compacta (231 MB por caso viram 50 kB, o cru é apagado) e divide por geometria;
`benchmarks/lpm_queue --plan` escreve a fila a partir das receitas, validação primeiro, sem resetar o que já rodou.
`benchmarks/lpm_strategy` gera o PDF da estratégia direto do código e dos cartões (substituído depois por `benchmarks/lpm_surrogate_report`).
