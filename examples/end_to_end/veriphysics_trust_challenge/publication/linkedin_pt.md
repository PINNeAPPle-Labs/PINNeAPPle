# Post (LinkedIn, português)

Duas simulações do mesmo carro. As duas parecem certas. Uma delas está errada.

Modelo A e modelo B são o mesmo tipo de surrogate, treinados com fatias diferentes da mesma campanha do solver (OpenFOAM, RANS k-omega SST, corpo de Ahmed). No mesmo projeto, o A erra o CD em 2.5% e o B em 22.0% — e o B passa por todos os testes que não precisam de uma referência: conservação de massa, continuidade, balanço de momento, limites físicos.

É por isso que 'parece certo' não é um critério. O VeriPhysics roda a bateria de verificação, compara com a referência independente e decide:
- A: APPROVED
- B: REJECTED — required check(s) failed: field_scalar_consistency, reference_drag
- C: UNVERIFIED — fora do domínio validado, e isso não é o mesmo que estar errado.

Base: 25 runs de CFD feitos para este estudo, 24 projetos no dataset, e uma campanha de falhas controladas para medir o que cada verificação consegue ver. Detecção, por perturbação: noise 100%, speed_scale 40%, blur 0%, pressure_offset 0%, wake_fill 0%.
Custo medido: uma inferência leva 11 ms; um solve de referência, 1104 s. A velocidade não é o argumento — as duas decisões chegam no mesmo tempo, e uma delas está errada.
A referência também tem incerteza: o próprio CFD está 10.9% distante do túnel de vento de Ahmed et al. (1984), em mediana.
O controle limpo não dispara nenhum alarme falso.

Não basta acelerar a física. É preciso torná-la confiável.

CHORDIQ | PINNeAPPle | VeriPhysics
