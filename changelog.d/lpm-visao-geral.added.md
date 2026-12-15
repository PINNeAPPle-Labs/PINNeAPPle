### Uma visão geral em linguagem comum, para quem decide e não é da área

`benchmarks/lpm_relatorio_simples` gera um PDF de onze páginas sem jargão: o problema (simular leva horas), a ideia (um
modelo treinado sobre simulações responde em segundos) e o limite dela (só paga quando a simulação é caríssima). Os oito
casos aparecem pelo nome que se diz numa reunião, os cinco passos de todo pipeline são explicados sem equação, e os
números medidos vão com o que ainda não está bom — o erro do modelo do carro em 0,20 contra o padrão de 0,15, e o alarme
de "fora do que eu conheço" que não disparou em nenhum dos dez testes.

A constante de estimativa de treino do `lpm_recipes.json` subiu de 0,018 para 0,4402 s por corpo-época: a antiga vinha
de um treino pequeno e errava por vinte e quatro vezes — o benchmarking da a commercial physics-AI platform estava estimado em quinze minutos e
leva quatro horas e meia.
