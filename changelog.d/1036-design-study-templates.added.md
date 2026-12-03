- Estudos de projeto como documento: os modelos que faltavam do #1036, sobre o `pinneapple_analysis.design_study`
  que já está no `main` (passos 1 e 3 — esquema e morfismo FFD/RBF — já existiam, e o caso 5 aqui é o que restava).
  `pinneapple_analysis.design_study.templates`: sete documentos `pinneapple-design-study/v1` versionados dentro do
  pacote (asa VLM, dissipador, polar, viga por diferenças finitas, placa PINN, carro de Fórmula com OpenFOAM e a malha
  STL própria com morfismo FFD), com `load_template`, `template_evaluator` (liga o `metadata.evaluator_ref` ao
  chamável do repositório), `run_template`, `catalogue` e `names`; os cinco que rodam aqui são os mesmos estudos de
  `examples` e um teste mantém documento e construtor iguais, e os dois que exigem solver dizem o que exigem em vez de
  falharem em silêncio. `pinneapple_analysis.design_study.text.study_from_text`: frase → documento, lendo os números
  com o mesmo `find_quantities` do `pinneapple_intent`, com proveniência por campo (declarado ou do modelo), a
  porcentagem presa à saída que ela segue ("10 % menos massa" é 0,9 da linha de base; "dentro de 5 %" é 1,05), unidade
  ambígua não liga nada e número sem destino fica registrado como não usado, com a citação; frase sem modelo ou que
  cabe em dois é recusada. `design.study` (Flow) recebe documento, modelo ou frase e reporta veredito, frente de
  Pareto com medido/previsto, rejeitados com o motivo e cada número lido. Guia em `docs/guides/design_study.md`.
