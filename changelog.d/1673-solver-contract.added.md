O contrato de execução de solver agora é um contrato de verdade (#1673). O `SimulationSpec` declara o que o caso é —
geometria, malha e as suas regiões, materiais com a unidade de cada propriedade, condições iniciais e de contorno por
região, interfaces, regime (permanente ou transitório, com janela de média), os campos pedidos com a **localização** em
que devem ser amostrados, a moldura de referência, os recursos e a proveniência — e o mesmo `SimulationResult` volta,
venha ele do OpenFOAM, do CalculiX ou do FEniCSx. O formulário de fio é versionado (`pinneapple.simulation/1`) e
`digest()` é o que dois lados comparam para provar que pediram a mesma coisa.

Cada backend declara o que **realmente** segura numa `Capabilities` e a recusa vem antes de qualquer execução: um caso
com mais de um processo no adaptador serial do OpenFOAM, uma física que o adaptador teria de traduzir, uma lei
constitutiva fora do conjunto, multiphase onde o backend não tem. A mensagem nomeia a recusa de cada candidato em vez
de dizer "nenhum solver". O ciclo é o mesmo nos três — `validate → prepare → execute → collect → normalize → cleanup`,
com `cleanup` num `finally` mesmo quando o pedido foi recusado. Um `completed` sempre carrega alguma coisa: um run que
não produziu nada é erro com a razão, nunca um mapa de artefatos vazio; um run que produziu os artefatos mas não os
campos pedidos é `partial`, e `provenance["claims"]` diz qual campo faltou. Binário ausente é `SolverUnavailable`, não
uma solução vazia.

O `OpenFOAMBridge.forward()`, que devolvia um tensor vazio com um aviso, passa a marcar o `extras` com
`status: "not_run"` e a razão, para que `numel() == 0` não seja lido como convergência. Guia em
`docs/guides/solver_contract.md`, com a matriz de suporte gerada pelos próprios adaptadores (`support_matrix()`).
