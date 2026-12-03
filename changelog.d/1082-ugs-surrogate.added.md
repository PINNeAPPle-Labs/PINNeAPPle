- Surrogate de operador neural para o armazenamento subterrâneo de gás (`pinneapple_simulation.ugs.surrogate`,
  #1082/#1084 caminho denso): `train_surrogate` treina o `FNO3d` da biblioteca sobre a divisão `train` do dataset
  de cenários — quatro parâmetros de safra (BHP de retirada, BHP de injeção, gradiente espacial, poços fechados)
  recuperados da própria programação de períodos, campo de pressão `(n_t, n_y, n_x)` como alvo — e devolve o
  operador com as escalas de normalização e o tempo de treino medido. `predict_surrogate` reescreve a saída no
  formato que `metrics` lê: o campo vem do operador, a BHP de cada poço é esse campo na célula do poço e a vazão
  segue o mesmo influxo de Peaceman da linha de base, com a pressão de reservatório tomada no poço. O erro de
  balanço de massa é `NaN`, não um número inventado: o operador prevê o campo e não impõe conservação.
  `run_benchmark` ganha `surrogate_epochs`/`surrogate` e passa a reportar os dois lados — linha de base tanque e
  surrogate, por divisão, com `speedup_inference_only`, `speedup_counting_training` (que cobra o treino) e o
  número de avaliações de equilíbrio. Sem surrogate treinado o relatório diz `present: False` e o motivo, em vez
  de citar um número que não tem.
