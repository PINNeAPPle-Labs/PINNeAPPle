- **O problema de engenharia como documento** (#1842): `pinneapple_intent.engineering` com
  `EngineeringProblem`, o esquema `pinneapple.engineering` / `schema_version: 1` que fica em volta do estudo — os
  requisitos com a página de onde cada um saiu (`Citation`: documento, local, citação, data e hash do texto), a
  unidade em que foram escritos (`Bound`, convertida por `pinneapple_data.physical_units`), o estado explícito
  `unresolved` para o que ninguém limitou ainda, componentes, equações, condições de contorno e iniciais, a escada de
  fidelidade (`Rung` do contrato, não uma cópia), decisões de projeto e a simulação que roda cada degrau.
  Detecção de conflito com as duas partes e os dois números na mensagem: limites incompatíveis sobre uma grandeza
  (`<= 90 degC` contra `>= 120 degC`, 30 degC de distância), a mesma grandeza em dimensões diferentes (`12 mm` contra
  `3 kg/s`) e uma métrica oferecida como evidência na dimensão errada. Rastreabilidade nos dois sentidos —
  `evidence_for(requirement)` devolve simulação, métrica e artefato com o veredito (`572.953 K` contra o limite de
  `90 degC`, 209.803 K acima), e `requirements_for_artifact("report")` volta do arquivo para os requisitos — com
  validação que recusa traço para métrica que ninguém calculou, artefato que ninguém escreveu e id repetido.
  Adaptadores: YAML/JSON, texto extraído de PDF (uma linha por requisito; o que não vira limite vira requisito
  `unresolved` com o motivo em `notes`, nunca um palpite), `from_study_contract` (equações, hipóteses, limitações e
  escada saem do contrato), `Simulation.from_run` (métricas e unidades dos `Measurement` da família) e
  `Simulation.from_case` (veredictos do VeriPhysics por `check_id`). Migração só para frente: `schema_version: 0` é a
  forma em texto livre que o `ProblemSpec` já produz, `from_problem_spec` passa pelo mesmo `migrate` e cada linha
  entra como `unresolved`, registrado em `migrations`. Guia em `docs/guides/engineering_problem.md`.
