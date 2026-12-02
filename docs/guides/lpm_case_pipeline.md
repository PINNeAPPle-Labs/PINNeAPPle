# A camada de caso do LPM: geometria, malha, amostragem e execução

As famílias de `pinneapple_neural/lpm_families.py` nascem de uma forma fechada — é isso que torna o campo delas exato
e é isso que as limita o cliente não manda uma fórmula, manda um STL. Esta camada é o que falta entre o arquivo e a
linha do dataset: um **caso** com superfícies nomeadas, materiais e condições de contorno; a malha que o solver aceita;
o desenho de experimentos com restrições físicas; e a execução da cadeia inteira com cache, timeout e retomada.

```
CAD / paramétrico → caso → malha → configuração → solver → extração → armazenamento
      cad.py       case.py  meshing.py            runner.py + demo.py (referência)
```

O que ela **não** faz: não inventa física. Um caso sem referência continua sem referência. O que ela garante é que a
geometria é um corpo, que a malha serve ao solver que vai resolvê-la, que o número de um estudo de malha diz se o campo
convergiu, e que um caso que morreu não leva a campanha junto.

## O caso

```python
from pinneapple_neural.lpm_case import cad
from pinneapple_neural.lpm_case.case import MeshSpec, BoundaryCondition, Surface

geometria = cad.box_surface((0, 0, 0), (1.0, 0.6, 0.4))      # seis faces chamadas x_min, x_max, ...
caso = cad.auto_case(geometria, name="caixa", material="air", flow_axis=(1, 0, 0))
caso.surfaces["inlet"] = Surface("inlet", "inlet", BoundaryCondition("velocity_inlet", {"speed_m_s": 12.0}))
caso.mesh = MeshSpec(kind="structured", h_m=0.05, solver="openfoam")
print(caso.validate())        # [] — e cada razão, quando há uma, diz a superfície, o material e o número
print(caso.case_id())         # identificador de conteúdo: é a chave de cache e a defesa contra duplicata
```

Regras que o `validate` aplica, e por quê:

| regra | o erro que ela evita |
|---|---|
| a condição de contorno tem de ser aceita pelo tipo da superfície (`BC_KINDS`) | vazão prescrita numa parede: roda e devolve campo plausível |
| os valores obrigatórios da condição existem (`speed_m_s`, `pressure_pa`, `temperature_k`…) | o solver aplica zero e ninguém vê |
| a propriedade do material está na faixa física (`MATERIAL_PROPERTIES`) | módulo de elasticidade em MPa, viscosidade em cP |
| a geometria está numa faixa de escala e, se declarado, perto do `characteristic_length_m` | STL em milímetros lido como metros |
| a superfície fechada tem volume positivo | faces viradas para dentro: o domínio vira o complemento |
| não há triângulo de área zero nem aresta não-manifold | a solda que colapsou um vértice |
| o `h` da malha é menor que o corpo, o `growth` está em (1, 3], a camada-limite tem os três campos | malha com uma célula |

As superfícies são **identificadas** quando ninguém as nomeou (`identify`): blocos de faces que compartilham aresta e
não fazem quina, classificados pela normal e pela posição no eixo do escoamento — entrada, saída, parede, simetria. O
veredito vem com a razão de cada classificação, para ser corrigido, não adivinhado.

## Importação de CAD

```python
from pinneapple_neural.lpm_case import cad

corpo = cad.import_cad("peca.step")                 # STEP/IGES pelo kernel OCC do gmsh
corpo = cad.import_cad("peca.stl", scale=1e-3)      # STL/OBJ/PLY/MSH por meshio, milímetros → metros
caso = cad.auto_case(corpo, name="peca", material="steel", flow_axis=(1, 0, 0))
```

Um STEP traz as faces do CAD, que viram os nomes das superfícies; um STL não traz nada, e os nomes saem da
identificação. Em ambos os casos, a malha gerada depois herda os nomes — é o que o `blockMeshDict`/`*NSET` do solver vai
receber.

### Montagens: um componente e um material por sólido

Um STEP de montagem não é uma superfície: é um conjunto de sólidos, e o sólido é a unidade de material. `import_solids`
devolve a geometria **com as peças**, e `case_from_solids` monta o caso com um `Component` (e um material) por peça:

```python
montagem = cad.import_solids("trocador.step")
print(montagem.parts)            # {'solid_1': {surfaces, volume_m3, faces}, 'solid_2': {...}}
print(montagem.shared())         # ['surface_6', 'surface_11'] — a interface entre as duas peças
print(montagem.volume_error())   # o volume do CAD ao lado do volume da superfície fechada

caso = cad.case_from_solids(montagem, name="trocador",
                            materials={"solid_1": "steel", "solid_2": "copper"},
                            mesh=MeshSpec(kind="unstructured", h_m=0.01))
```

Duas peças podem dividir a **mesma** face (o kernel devolve o mesmo `tag` para as duas) ou carregar **duas faces
sobrepostas**, quando a exportação duplicou a superfície. As duas formas são a mesma coisa na peça, e o caso as marca
como `interface` — não como duas paredes viradas uma para a outra. O `volume_error` é a tesselação medida contra o
kernel: a mesma peça contada duas vezes, e a diferença é o erro da malha de superfície, não da peça.

## Malha

```python
from pinneapple_neural.lpm_case import meshing, quality

malha = meshing.build(caso)                                   # o tipo vem do caso.mesh
relatorio = meshing.check_for_solver(malha, "openfoam")       # exige o que o solver exige, com razões
partes = meshing.partition(malha, 8)                          # balanceamento e nós de interface medidos
texto = meshing.decompose_par_dict(8)                         # o decomposeParDict do OpenFOAM
malha_fina, spec = meshing.refine(caso, factor=2.0, level=1)  # o nível seguinte do estudo de malha
```

Os três tipos: `structured` (grade tensorial; só caixa/retângulo, recusa o resto com o motivo), `unstructured`
(tetraedros em 3-D, triângulos em 2-D, pelo gmsh) e `hybrid` (tetraedros no interior e prismas nas paredes, pelo
`pinneapple_design.geometry.mesh.generate` que já existe). Toda malha sai com as fronteiras nomeadas
(`mesh.boundary_blocks`), com a contagem por tipo e com o identificador de conteúdo em `mesh.source`.

### Partição para o solver paralelo

`meshing.partition` devolve as partes **e o que elas custam**: o balanço (a maior parte sobre a menor) e a interface
(as faces cortadas, que são a comunicação de cada iteração). Três métodos, em ordem crescente de informação usada:

| método | olha | dependência | na chapa 20 × 8 em 4 partes |
|---|---|---|---|
| `rcb` | as coordenadas dos centróides | nenhuma | 45 faces cortadas |
| `spectral` | o vetor de Fiedler do grafo de células | scipy | 36 |
| `metis` | o grafo de células completo | `pymetis` | **26** |

Os três fecham o balanço em 1,0 nessa malha; o que muda é o corte. `auto` usa o METIS quando ele está instalado e cai
para o espectral com o motivo escrito no relatório — a queda não é silenciosa. O grafo de uma malha 2-D é montado
pelas **arestas** (a vizinhança de um triângulo é a aresta, não a face). A partição calculada aqui é entregue ao
`decomposePar` pronta, no método `manual`, com `constant/cellDecomposition`: o que o relatório mede é a partição que
o solver usa. A lista vai **sem a contagem na frente** — com ela o `decomposePar` recusa o arquivo com "expected
label, found {".

### Camada-limite 2-D anisotrópica

```python
spec = MeshSpec(kind="unstructured", h_m=0.02,
                boundary_layer={"first_layer_m": 0.002, "growth": 1.2, "n_layers": 5})
malha = meshing.build(caso, spec)      # 386 triângulos, 22 células na parede, altura mediana 0,00200 m
```

O caminho é o campo `BoundaryLayer` do gmsh sobre as **curvas** da geometria (`CurvesList` + `setAsBoundaryLayer`), com
o tamanho de ponto da geometria como fundo. O que se mede: a altura da primeira célula é a pedida (0,002000 m contra
0,002 pedidos) e ela é **dez vezes mais longa do que alta** — uma malha isotrópica com a mesma altura gastaria o
mesmo refinamento no sentido do escoamento. A espessura total é a soma geométrica
`first·(growth^n − 1)/(growth − 1)`, que o relatório escreve.

## Qualidade e independência de malha

```python
metricas = quality.assess(malha)
# negative_volumes, degenerate, aspect_ratio_max, min_angle_deg, skewness_max,
# boundary_faces, internal_faces, nonmanifold_faces, components, patches...

veredito = quality.check(malha)                # ok + razões, contra os pisos de quality.THRESHOLDS
estudo = quality.mesh_independence([(h1, q1), (h2, q2), (h3, q3)], tolerance=0.02)
print(estudo["p"], estudo["extrapolated"], estudo["gci_fine"], estudo["independent"])
```

O GCI é o de Roache: a ordem observada vem das **próprias soluções**, o valor extrapolado é o de `h → 0`, e a faixa da
malha fina é `Fs·|(f2−f1)/f1|/(r^p − 1)` com `Fs = 1.25`. Se a sequência não é monótona, `p` é `None` e a razão está
em `note` — publicar uma ordem inventada seria pior que não publicar nenhuma.

## Desenho de experimentos

```python
from pinneapple_neural.lpm_case import doe

espaco = doe.Space({"chord": (0.2, 1.5), "span": (0.5, 6.0), "alpha": (-4.0, 12.0)})
alongamento = doe.LinearConstraint({"chord": 3.0, "span": -1.0}, 0.0, note="span >= 3·chord")

desenho = doe.design(espaco, 64, method="lhs", seed=0, constraints=[alongamento])
print(desenho.acceptance, desenho.spacing(), desenho.as_dict()["constraints"])

fracao = doe.feasible_fraction(espaco, [alongamento])        # quanto do espaço é fisicamente possível
```

Métodos: `lhs`, `sobol`, `random` (o controle), `grid` e `full_factorial` (exaustivos por construção; devolvem o
produto dos níveis, não "uma amostra"). Restrições: linear, razão entre parâmetros, combinação proibida e função do
usuário. O laço adaptativo (`doe.adaptive_design`) recebe qualquer objeto com `propose(n, state)` — a confiança do LPM,
a variância de um GP, o resíduo de uma PINN — e registra cada rodada, inclusive a queda para sorteio quando a aquisição
empaca.

### A aquisição que usa a confiança do LPM

O `UncertaintyProposer` perturba os pontos perto de um limiar escolhido a dedo: serve para provar o laço, não para
decidir a próxima simulação. O `TrustProposer` usa o que a campanha já tem — `lpm_stages.trust`, que transforma a
distância ao treino em confiança calibrada:

```python
from pinneapple_neural.lpm_case import doe
from pinneapple_neural.lpm_stages import trust

calibracao = trust.calibrate(model, designs_do_treino)          # ou calibrate_from_scores(escores)
propositor = doe.TrustProposer(score=lambda ponto: model.ood(ponto)["ood_score"], calibration=calibracao)

resultado = doe.adaptive_design(avalia, espaco, budget=48, proposer=propositor, batch=4)
for rodada in resultado["trace"][1:]:
    print(rodada["round"], rodada["acquisition"])                # a confiança de cada proposta
```

O atalho `TrustProposer.from_model(model, build_design, designs=...)` monta o escore e calibra na mesma passada pelos
desenhos de treino. A confiança de cada proposta fica no registro da rodada: sem ela, uma rodada adaptativa não se
distingue de um sorteio. Um ponto que o modelo não consegue avaliar é **recusado e contado**
(`acquisition_refused`), e se a aquisição não propõe nada o laço cai para o LHS — e registra a queda.

## O caso do OpenFOAM

```python
from pinneapple_neural.lpm_case import openfoam

relatorio = openfoam.write_case(caso, malha, "casos/barra")       # polyMesh + system/ + 0/
execucao = openfoam.run("casos/barra", solver="laplacianFoam")    # checkMesh + solver, de verdade
campo = openfoam.read_result("casos/barra", conductivity_w_mk=45.0)
print(campo["patches"]["x_max"]["flux_in_w"], campo["imbalance_w"])
```

O que ele escreve, e a tradução que faz:

| no caso | no OpenFOAM |
|---|---|
| malha da camada de caso | `points`/`faces`/`owner`/`neighbour`/`boundary`, com as faces internas na ordem triangular superior |
| superfície 2-D | extrusão em `thickness_m` e as patches `front`/`back` do tipo `empty` |
| `wall_no_slip`, `slip`, `moving_wall` | `noSlip`, `slip`, `fixedValue` na direção do escoamento projetada **no plano da face** |
| `velocity_inlet`, `mass_flow_inlet` | `fixedValue` contra a normal da face (a direção é o verso do eixo do escoamento) |
| `pressure_outlet`, `outflow` | `fixedValue` em `p`, cinemático (`p/ρ`) |
| `symmetry` | patch e campo `symmetry` |
| `fixed_temperature`, `heat_flux`, `adiabatic` | `fixedValue`, `fixedGradient` (`−q/k`), `zeroGradient` |
| domínio fechado (nenhuma face prescreve `p`) | `pRefCell`/`pRefValue` dentro do `SIMPLE` |
| `turbulence="kEpsilon"` / `"kOmegaSST"` | `turbulenceProperties` RAS, `0/k`, `0/epsilon`/`0/omega`, `0/nut` com função de parede, e `yPlus`/`wallShearStress` no `controlDict` |
| partição pedida em `mesh.partitions` | `decomposeParDict` em `manual` + `constant/cellDecomposition` com a partição já calculada |

O que **não** tem tradução — `periodic`, `convection`, `traction` — é recusado com o motivo, e não escrito como
`zeroGradient`: um campo que roda com a condição errada devolve um número plausível e ninguém vê.

O `run` roda `checkMesh` antes do solver e **levanta quando ele reprova**: o `checkMesh` devolve código 0 mesmo
reprovando a malha, e confiar no código de saída é o que deixa uma malha com faces invertidas chegar ao solver. A
extração (`read_result`) mede cada fronteira: área, valor médio e o fluxo que entra no domínio —
`k·(T_face − T_cell)/d·A` para escalar, `U·n·A` para velocidade. A soma sobre todas as fronteiras é a conservação do
campo discretizado, e é o número que separa "o solver rodou" de "o solver resolveu".

### Turbulência: o caso sai laminar, ou sai com o modelo que foi pedido

```python
relatorio = openfoam.write_case(caso, malha, "casos/canal",
                                turbulence="kEpsilon",          # ou "kOmegaSST"; sem isso, laminar
                                turbulence_intensity=0.05,      # a intensidade na entrada (5 % é o padrão)
                                turbulence_length_m=None)       # o padrão é 7 % da menor dimensão da entrada
```

Com um modelo RAS o caso sai com `0/k`, `0/epsilon` (ou `0/omega`) e `0/nut`, as funções de parede
(`kqRWallFunction`, `epsilonWallFunction`/`omegaWallFunction`, `nutkWallFunction`), os termos `div(phi,k)` e
`div(phi,epsilon)` no `fvSchemes`, a relaxação das duas equações no `fvSolution`, e a tensão de parede e o `y+` como
função-objeto no `controlDict`. Um caso de alto Reynolds resolvido como laminar devolve um campo suave, simétrico e
errado — e é isso que sai quando o `turbulenceProperties` diz `laminar` sem ninguém notar.

Os valores da entrada são os da definição: `k = 1,5 (U·I)²` e `epsilon = Cmu^(3/4)·k^(3/2)/l` (ou
`omega = sqrt(k)/(Cmu^(1/4)·l)`), com a escala de comprimento `l` sendo a **menor dimensão do patch de entrada** — num
canal é a altura, num tubo é o diâmetro, e não o comprimento. As duas fórmulas ficam escritas no arquivo, com os
números que o caso declarou. A recusa é explícita: pedir turbulência num caso de condução, num modelo que o escritor
não conhece, ou num caso sem entrada de velocidade levanta com o motivo.

As funções de parede impõem a lei logarítmica em vez de resolver a subcamada, e por isso exigem a primeira célula em
`30 < y+ < 100`. O relatório não promete o `y+`: ele é medido no `0/yPlus` que o solver escreve, e é o primeiro
número a olhar quando um caso turbulento não fecha.

### O canal turbulento, medido

Canal 2-D de 10 m × 0,1 m (200 × 16 células), U = 5 m/s, ν = 1e−5 m/s² → Re = 1e5 pela altura hidráulica,
`kEpsilon` com `simpleFoam` em 3.000 iterações:

| o que se mede | medido | referência |
|---|---|---|
| vazão na entrada / na saída | −0,499960 / +0,500000 m³/s | `U·A = 5 · 0,1 = 0,5 m³/s`; desbalanço 8e−5 relativo |
| `τ_w` na parede (x = 10 m) | 0,056268 Pa | `(Δp/L)·H/2 = 0,056306 Pa` (balanço de momento) — **0,07 %** |
| `u_τ = sqrt(τ_w/ρ)` | 0,23721 m/s | Dean, `Cf = 0,073·Re^(−1/4)` → 0,22653 m/s (**+4,7 %**) |
| `y+` da primeira célula | 53,5 a 77,2 | faixa da função de parede: 30 a 100 |
| desenvolvimento | `τ_w` constante de 2,5 m a 10 m (0,1 %) | comprimento de entrada do canal |
| perfil `u+` contra a lei log | dentro de 0,9 de `2,44·ln y+ + 5,2` | região logarítmica |

A correlação de Dean não é uma verificação: é uma comparação com um ajuste experimental, e o desvio de 4,7 % é a
ordem do que um `kEpsilon` com funções de parede entrega numa malha desta resolução. O que **é** verificação é a
coluna do meio: a massa que entra é a que sai, e a tensão de parede que a função devolve é a que o gradiente de
pressão impõe.

### Acoplamento conjugado entre sólidos

```python
regioes = meshing.build_regions(caso)                       # uma malha por componente
relatorio = openfoam.write_conjugate_case(caso, regioes, "casos/serie",
                                          solver="chtMultiRegionSimpleFoam")
execucao = openfoam.run(relatorio["directory"], solver="chtMultiRegionSimpleFoam",
                        regions=sorted(regioes))
campo = openfoam.read_conjugate_result(relatorio["directory"],
                                       conductivity={"solid_1": 45.0, "solid_2": 400.0})
```

Duas peças que se tocam não são duas paredes adiabáticas: são uma interface. O escritor monta o caso multirregião —
`constant/regionProperties`, o `constant/g` que o solver lê mesmo em condução, uma malha e um termofísico por região,
os `system/{fvSchemes,fvSolution}` de cada região e os do nível superior — e a interface vira `mappedWall` com
`sampleRegion`/`samplePatch` apontando para o **outro** lado, com o campo acoplado
`compressible::turbulentTemperatureRadCoupledMixed` e `kappaMethod solidThermo`. O par vem da procedência do
`import_solids`; um par que não diga de que peça é cada lado é recusado, e as duas áreas têm de casar a 1e-6.

Dois sólidos em série, aço (k = 45) e cobre (k = 400) de 0,5 m cada, 400 K numa ponta e 300 K na outra:

| o que se mede | medido | exato |
|---|---|---|
| temperatura da interface, lado do aço | 310,08969 K | |
| temperatura da interface, lado do cobre | 310,08969 K | **idênticas a 8 dígitos** |
| contra a resistência em série | 310,08969 K | `400 − q·L/k₁ = 310,1124 K` (−0,007 %) |
| fluxo medido dos dois lados | 8.091,9 e 8.071,7 W/m² | 8.089,9 W/m² |

O perfil de células de cada região é exatamente linear (resíduo máximo 4,5e−6 K) e o solver converge a 8,8e−11. A
diferença de 0,007 % na temperatura da interface é da formulação do acoplamento, não da malha: refinando de h = 0,05
para 0,025 m o valor não muda. O fluxo medido pelos dois lados fecha a 0,25 %, e é essa a precisão prática que o
acoplamento segregado entrega — o número que se publica é a temperatura.

Do executor, a tarefa pronta é `openfoam:solve` (ou `solve_conduction`/`solve_flow`):

```python
resumo = runner.run_case(caso, "pinneapple_neural.lpm_case.openfoam:solve_conduction",
                         root="~/lpm-campaign", workers=4, timeout_s=3600)
```


## O caso do CalculiX

```python
from pinneapple_neural.lpm_case import calculix

relatorio = calculix.write_deck(caso, malha, "casos/barra")   # job.inp + job_report.json
execucao = calculix.run("casos/barra")                        # o ccx roda aqui
resultado = calculix.read_result("casos/barra")               # deslocamento por conjunto, e a tensão do .frd
```

O deck leva `*NODE`, `*ELEMENT` (C3D8/C3D4/C3D6/C3D5), `*NSET` por superfície, `*MATERIAL`/`*ELASTIC`,
`*SOLID SECTION`, e o passo estático com `*BOUNDARY`, `*CLOAD` e as saídas `*NODE PRINT`/`*NODE FILE`/`*EL FILE`. A
condição de contorno estrutural traduz assim: `fixed_support` prende os três graus de liberdade, `fixed_displacement`
prende o do eixo da normal com o valor prescrito, `symmetry` prende o normal a zero, `traction` vira carga nodal
consistente — **cada face leva a sua parcela de área, e cada nó a soma das faces a que pertence** — e `interface` não
gera nada no deck (é contato, e o contato `*TIE` não é inventado aqui).

A carga consistente é o detalhe que decide o resultado: dividir a carga igualmente por nó dá um deslocamento 13 %
maior que não converge com o refinamento, porque um canto pertence a uma face e um nó de aresta a duas. Com a
distribuição por área, o quarto de barra de 1 m × 0,2 m × 0,2 m com 1 MPa na ponta devolve `u_x = 4,7619e−6 m`
(`P·L/E = 1e6 · 1 / 210e9`) e `σ_xx = 999.960 Pa` contra 1 MPa — 0,004 %. A reação do apoio é lida no `*NODE PRINT`
do conjunto apoiado e fecha `−4,000e4 N` contra `+4,000e4 N` aplicados (o total sobre `NALL` é zero por construção e
não mede nada).

Um caso com duas peças é recusado sem `component=`: um deck resolve um corpo com um material, e duas peças soltas
devolvem um deslocamento plausível. Um corpo sem nenhum apoio prescrito também é recusado antes do solver — ele gira
livre e o `ccx` não converge.

## Execução da cadeia

```bash
python -m pinneapple_neural.lpm_case.runner --selftest ~/lpm-selftest    # prova o ambiente em 8 segundos
python -m pinneapple_neural.lpm_case.runner --status ~/lpm-campaign      # o estado de cada caso
python -m pinneapple_neural.lpm_case.runner --cancel ~/lpm-campaign      # pede para parar entre casos
```

```python
from pinneapple_neural.lpm_case import runner

resumo = runner.run_case(caso, "pinneapple_neural.lpm_case.demo:conduction",
                         root="~/lpm-campaign", workers=4, timeout_s=3600, retries=1)
```

O que fica em disco: `state.json` (estado atômico por caso), `results/<id>/result.json` (o que foi produzido),
`logs/<id>.log` (o que o filho imprimiu, com traceback quando levantou) e `meshes/<mesh_id>.npz` (a malha, por
conteúdo — dois casos com a mesma geometria e o mesmo `h` compartilham a malha).

O `--selftest` roda quatro casos que provam o que uma campanha longa precisa: um que funciona, um que estoura o prazo,
um que falha e um que **mata o próprio processo**. Se algum veredito for falso, o ambiente não sustenta uma campanha de
trinta horas, e é melhor descobrir em oito segundos.

## Gates

```bash
python -m pytest tests/test_lpm_case_schema.py tests/test_lpm_case_mesh_quality.py \
                 tests/test_lpm_case_regression.py tests/test_lpm_case_doe.py \
                 tests/test_lpm_case_runner.py tests/test_lpm_case_openfoam.py \
                 tests/test_lpm_case_solids.py tests/test_lpm_case_trust.py \
                 tests/test_lpm_case_calculix.py tests/test_lpm_case_conjugate.py
python -m pinneapple_neural.lpm_case.regression          # a tabela do conjunto, com o veredito esperado
python -m pinneapple_neural.lpm_case.runner --selftest /tmp/lpm-selftest
python -m pinneapple_flow coverage                       # a razão do pacote está declarada
```

Os testes do OpenFOAM que rodam o solver de verdade são pulados quando não há instalação (`openfoam_available()`), e os
do STEP quando não há gmsh: o portão não depende do que a máquina tem, mas mede o que ela tem.

O conjunto de regressão (`regression.py`) é a peça que impede o portão de regredir em silêncio: dezesseis corpos — sete
válidos, nove inválidos — com o veredito esperado escrito ao lado, do aberto ao não-manifold, do invertido ao que está
em milímetros, mais os dois limites paramétricos que o construtor tem de levantar.

## Referências

- Roache, P. J. *Verification and Validation in Computational Science and Engineering*. Hermosa, 1998 — o GCI.
- Ericson, C. *Real-Time Collision Detection*, §5.1.5 — a distância ponto-triângulo da atribuição de *patches*.
- gmsh 4.x, kernel OpenCASCADE — importação de STEP/IGES e as malhas não estruturadas e híbridas.
- OpenFOAM v2606 (OpenCFD) — o formato do `polyMesh`, o `checkMesh` e o `laplacianFoam`/`simpleFoam`; o
  `tutorials/incompressible/simpleFoam/pitzDaily` foi a referência dos dicionários desta versão.
- `pinneapple_design.geometry.mesh.generate` — a malha de volume com camada-limite que este pacote reusa.
- `pinneapple_data.cae.model` / `quality` — o contêiner de malha e as métricas por elemento do repositório.
- `pinneapple_data.cae.foam` — o leitor de `polyMesh` e de campos que a extração reusa em vez de reimplementar.
- White, F. M. *Viscous Fluid Flow*, 2nd ed., §3.3 — o Poiseuille plano (`Δp = 12 μ L U / H²`) usado na verificação.
