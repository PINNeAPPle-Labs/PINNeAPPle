### O roadmap de 68 famílias vira dado: solver, cinco estágios e uma fila depois da atual

`pinneapple_neural/lpm_roadmap` transcreve o roadmap para o repositório: as 68 famílias (as oito originais e as
sessenta propostas), cada uma com o **simulador principal**, o alternativo (a conferência independente), as entradas, as
saídas, o custo por caso, a complexidade, a fase e a prioridade — e o nome da família do nosso catálogo quando ela já
existe (são 44; as outras 24 pedem família nova).

`stages(nome)` devolve os cinco estágios que **todo pipeline tem de ter** — geração e validação de geometria e malha,
simulação, geração de dados, treino e validação — com o que cada um faz naquela família, e o teste do módulo confere os
cinco em todas as 68.

A fila ganha o roadmap como bloco anexado (`queue.json["roadmap"]`), **depois** dos trabalhos de hoje e na ordem
(fase, prioridade): três famílias já têm o campo de um solver, quarenta e uma têm família nossa com campo reduzido e
precisam da conversão, e vinte e quatro ainda não existem. Eles não são `jobs`: o que falta neles não é rodar o que
existe, e um comando que treinasse a receita atual aprenderia a fórmula.
