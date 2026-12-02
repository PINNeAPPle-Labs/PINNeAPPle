# A camada de caso: as sete tarefas de geometria, malha, DOE e execução (2026-12-02)

Registro do lote de 02/12 da *Production Readiness Campaign*. As sete tarefas pedidas eram, em ordem: padronizar a
geração paramétrica 2-D e 3-D com importação de CAD e identificação de superfícies/componentes/materiais/contorno;
testar geometrias inválidas com um conjunto de regressão; automatizar geração, conversão, refinamento e particionamento
de malha; métricas de qualidade, elementos degenerados, volumes negativos, conectividade e GCI; padronizar o DOE com
restrições físicas e interface de aprendizado ativo; automatizar a cadeia geometria→malha→solver→extração→armazenamento
com paralelismo local, cache e duplicata; e implementar timeout, retry, cancelamento, checkpoint, retomada, logs e
isolamento de falhas, testando interrupções deliberadas.

Tudo vive em `pinneapple_neural/lpm_case/`, oito módulos, e em cinco arquivos de teste. O que já existia no repositório
foi **reusado**, não reescrito: `pinneapple_design.geometry.mesh.generate` (malha de volume com camada-limite pelo gmsh),
`pinneapple_data.cae.model` e `.quality` (o contêiner de malha e as métricas por elemento), `pinneapple_design.
geometry.morph.validity` (a interseção de faces) e o kernel OpenCASCADE que vem com o gmsh.

## O que cada tarefa virou

| tarefa | módulo | o que é medido |
|---|---|---|
| 1. geração 2-D/3-D, CAD, superfícies, componentes, materiais, contorno | `case.py`, `cad.py` | 16 corpos do conjunto; `validate` com sete regras; STEP/STL lidos com face nomeada |
| 2. geometrias inválidas e conjunto de regressão | `regression.py` | 16 corpos — 7 válidos e 9 inválidos — com o veredito esperado ao lado |
| 3. geração, conversão, refino e particionamento de malha | `meshing.py` | três tipos; conversão vtu/stl; refino ×8 células; RCB com balanço 1,008 |
| 4. qualidade, degenerados, volumes negativos, conectividade, GCI | `quality.py` | ordem observada exata num caso de `h²`; volume total da malha = volume do corpo |
| 5. DOE, restrições físicas, aprendizado ativo | `doe.py` | cinco métodos; quatro tipos de restrição; taxa de aceitação medida |
| 6. cadeia completa, paralelo, cache, identificação, duplicata | `runner.py` | o fluxo de condução fecha em `k·A·ΔT/L` |
| 7. timeout, retry, cancelamento, checkpoint, retomada, logs, isolamento | `runner.py` | quatro casos de autoteste, inclusive um que mata o próprio processo |

## As provas medidas nesta máquina

**A cadeia inteira, com número exato.** Uma barra de aço de 1 × 0,6 × 0,4 m com 300 K numa ponta e 400 K na outra, malha
estruturada de `h = 0,05 m` (1.920 células, 992 faces de fronteira nomeadas 96/96/160/160/240/240), condução resolvida
por elementos finitos na malha, extração do fluxo pela face de saída:

| grandeza | medido | exato |
|---|---|---|
| fluxo de calor na saída | **1080,0 W** | `k·A·ΔT/L = 45 · 0,24 · 100 / 1 = 1080,0 W` |
| temperatura média na entrada | 300,0 K | 300 K (Dirichlet) |
| temperatura média na saída | 400,0 K | 400 K (Dirichlet) |
| temperatura média no campo | 350,06 K | 350 K (perfil linear) |

A segunda chamada do mesmo caso **não** refaz nada: `skipped_done = 1` e a malha volta do cache por conteúdo.

**O GCI contra a resposta exata.** Para `f(h) = 1 + h²` com `h = 0,4 / 0,2 / 0,1`: ordem observada **2,000000**,
extrapolado **1,000000**, GCI da malha fina **1,24 %**, razão assintótica **1,03**. Uma sequência não monótona devolve
`p = None` com a razão escrita, em vez de um número inventado.

**O conjunto de regressão.** 16 corpos, **0 divergências** entre o veredito esperado e o medido:

| corpo | veredito | por quê |
|---|---|---|
| caixa, cilindro, esfera, retângulo, placa com furo, aerofólio, extrusão | ok | fechados, volume positivo, sem degenerado |
| aberta | recusado | 8 arestas de borda |
| não-manifold | recusado | 3 arestas com três faces |
| degenerada | recusado | 1 triângulo de área zero |
| invertida | recusado | volume −0,24 m³ (o mesmo corpo com as faces ao contrário) |
| escala | recusado | 1e−3 do comprimento declarado |
| interseção | recusado | 12 pares de faces que se atravessam |
| duas cascas | **nota** | 2 componentes — montagem é legítima, e o caso conta em vez de recusar |
| raio negativo, furo maior que a placa | levantam | limite paramétrico do construtor |

**A malha.** Estruturada com 20×12×8 células e as seis fronteiras nomeadas exatamente 96/96/160/160/240/240; não
estruturada em tetraedros com `wall/inlet/outlet`; híbrida com cunhas e tetraedros e a camada de 2 prismas declarada no
`source`; particionamento em 4 partes com balanço **1,008** (8 partes: 1,017) e a interface de nós contada; a caixa
recusa malha estruturada? não — o cilindro é que recusa, com o motivo escrito.

**O executor.** O autoteste (`--selftest`) devolve os seis vereditos verdadeiros: caso bom `done`, caso lento
`timeout`, caso que falha `failed`, caso que mata o processo `failed` **com a campanha viva**, e a segunda rodada pulando
o que já estava feito. O retry leva uma tarefa que falha duas vezes a `done` na terceira tentativa; o cancelamento para
os quatro casos em andamento e a rodada seguinte os completa.

## Números do lote

| | |
|---|---|
| módulos novos | 10 (`case`, `cad`, `meshing`, `quality`, `doe`, `runner`, `demo`, `regression`, `openfoam`, `calculix`) |
| testes | **148** em 10 arquivos (28 + 27 + 13 + 17 + 16 + 22 + 8 + 7 + 6 + 4), todos verdes |
| testes existentes de malha/geometria do LPM | 27 verdes, sem alteração |
| `python -m pinneapple_flow coverage` | exit 0 (a razão do pacote está declarada) |
| `ruff check` | limpo |
| corpos do conjunto de regressão | 16 |
| passo de autoteste do executor | 8 s |
| solvers exercitados de verdade | `laplacianFoam`, `simpleFoam` (laminar e com `kEpsilon`), `chtMultiRegionSimpleFoam` e o `ccx` |

O que ficou aberto desta campanha foi resolvido no mesmo dia, no mesmo PR — e o que segue abaixo é o registro de
cada um, com o número medido.

## Os quatro itens que estavam em aberto (2026-12-02)

### 1. O escritor de caso do OpenFOAM (`pinneapple_neural/lpm_case/openfoam.py`)

A ponte entre `CaseDefinition` e o solver que estava faltando: `polyMesh` (points, faces, owner, neighbour, boundary),
os dicionários em `system/` e os campos em `0/`, por `laplacianFoam` (condução) e `simpleFoam` (incompressível). O
escritor **não confia na malha**: a orientação de cada face é refeita por geometria (a normal aponta do dono para o
vizinho, e para fora nas de fronteira), as faces internas vão na ordem triangular superior que o `checkMesh` exige, e
`owner`/`neighbour` são montados na mesma passagem das faces — duas listas com ordens diferentes davam um polyMesh que
roda e resolve a malha errada (foi o primeiro erro que o `checkMesh` pegou: 39 faces mal orientadas e 30 células
côncavas).

O que não tem tradução é recusado com o motivo: `periodic` (falta o par casado), `convection` (Robin não existe no
`laplacianFoam`) e `traction` (não é caso de escoamento). O `run` roda `checkMesh` antes do solver e **levanta quando
ele reprova** — o `checkMesh` devolve código 0 mesmo reprovando, e ler só o código de saída deixa a malha errada chegar
ao solver.

### 2. As peças por sólido do STEP (`cad.import_solids` / `cad.case_from_solids`)

Um STEP de montagem agora volta com as peças: cada sólido é um `Component` com as suas superfícies e o seu material, e
o volume do CAD (kernel OCC) vem ao lado do volume da superfície fechada — a mesma peça medida duas vezes, com a
diferença sendo o erro da tesselação. Duas peças que dividem a mesma face, ou que carregam faces **sobrepostas**
(exportação que duplicou a superfície), são reconhecidas como **interface** e não como duas paredes.

### 3. A aquisição ligada a `lpm_stages.trust` (`doe.TrustProposer`)

O `Proposer` que usa a confiança calibrada do modelo: sorteia candidatos, mede o escore cru, aplica a calibração de
`trust.calibrate_from_scores` e devolve os `n` menos confiáveis. Cada rodada do laço registra a confiança de cada
proposta (`trace[round]["acquisition"]`), um ponto que o modelo não consegue avaliar é recusado e **contado**
(`acquisition_refused`), e a aquisição que não propõe nada deixa o laço cair para o LHS — registrando a queda.

### 4. O OpenFOAM real de ponta a ponta (escrito → rodado → extraído → guardado)

| caso | o que foi medido | o exato |
|---|---|---|
| barra de aço 3-D, 10×6×4 células, 300/400 K | fluxo **+1080,0 W** na face quente, **−1080,0 W** na fria, desbalanço **0,0 W** | `k·A·ΔT/L = 45·0,24·100/1 = 1080,0 W` |
| placa 2-D 17×10, espessura 1,0 m | fluxo **2700,003 W** (erro relativo 1,2e-6), patches `front`/`back` `empty` | `45·0,6·1,0·100/1 = 2700,0 W` |
| canal 2-D 80×8, U = 1 mm/s | entrada **−2,0000e-4 m³/s**, saída **+2,0000e-4 m³/s**, desbalanço **1,1e-9 m³/s** | `U·A = 1e-3 · 0,2 = 2e-4 m³/s` |
| Poiseuille plano, L/H = 100, 8 células na altura | `Δp = 0,058839 Pa` (**−1,94 %**), `Umax/Umed = 1,4545`, continuidade 1e-12 | `Δp = 12μLU/H² = 0,06 Pa`, `Umax/Umed = 1,5` |

O `checkMesh` dá `Mesh OK` nos quatro, e o `laplacianFoam` resolve a condução em uma iteração com `ddtSchemes
steadyState`. A malha de 4 células na altura do Poiseuille fica em −10,4 % e 1,333 — a ordem da convergência é a que se
espera de um perfil parabólico mal resolvido, e é o motivo de o número publicado ser o de 8 células.

Um caso que **não** serve de verificação, e vale registrar por quê: o Couette num domínio fechado (parede móvel no
topo, paredes sem escorregamento dos lados) não tem a solução linear do Couette infinito — as paredes laterais freiam o
escoamento e o resultado é uma cavidade com recirculação. Foi medido e descartado como verificação.

## Os cinco itens que estavam em aberto (2026-12-02, segunda rodada)

### 1. O escritor de deck do CalculiX (`pinneapple_neural/lpm_case/calculix.py`)

Um módulo novo: `write_deck` monta `*NODE`/`*ELEMENT`/`*NSET`/`*MATERIAL`/`*SOLID SECTION`/`*STEP`, `run` chama o
`ccx` e `read_result` lê o deslocamento por conjunto (`.dat`) e a tensão nodal (`.frd`).

O erro que este escritor cometeu primeiro foi o que produz um número plausível: **carga dividida igualmente por nó**.
Um canto pertence a uma face e um nó de aresta a duas, então a divisão igual sobrecarrega os cantos: o deslocamento
saía 12,6 % maior e **não** convergia com o refinamento. A carga consistente — a parcela de área de cada face
dividida entre os nós daquela face — resolveu o problema.

A verificação é contra a solução fechada, num quarto de barra (apoio em `x_min`, tração em `x_max`, simetria em
`y_min`/`z_min`, faces livres), com `E = 210 GPa`, `P = 1 MPa`, `L = 1 m`:

| o que se mede | medido | exato |
|---|---|---|
| deslocamento axial `u_x` | 4,7619e−6 m | `P·L/E = 4,7619e−6 m` |
| tensão `SXX` | 999.960 Pa | `P = 1e6 Pa` (−0,004 %) |
| tensão `SYY` | 0 | 0 (estado uniaxial) |
| reação do apoio | −4,000e4 N | `−P·A = −4,000e4 N` |
| tempo do `ccx` | 0,12 s (320 elementos) / 0,86 s (2.560) | |

A barra inteira presa numa ponta **não** serve de verificação de `P·L/E`: o engaste impede a contração lateral e o
`SYY` deixa de ser zero (dava +3 % em `SXX`). Foi medido, entendido e trocado pelo quarto de barra — não é bug do
escritor, é física. A magnitude do deslocamento (`max_displacement_m`) inclui a contração de Poisson e por isso é
0,36 % maior que `u_x`; os dois números são reportados porque são respostas a perguntas diferentes.

### 2. Particionamento METIS, espectral e RCB

Os três métodos entram em `meshing.partition`, com o mesmo relatório: partes, contagem por parte, balanço e **faces
cortadas** (a comunicação de cada iteração). Na chapa 2-D de 20 × 8 células dividida em 4 partes:

| método | faces cortadas | balanço |
|---|---|---|
| `rcb` (coordenadas) | 45 | 1,0 |
| `spectral` (Fiedler) | 36 | 1,0 |
| `metis` (`pymetis`) | **26** | 1,0 |

E o registro honesto do que a expectativa errava: numa **caixa 3-D regular** de 30 mil células o RCB corta *menos*
que o METIS (1.600 contra 1.920 faces) — numa grade periódica as coordenadas já são o grafo. A vantagem do METIS
aparece onde a malha é irregular (no cilindro não estruturado, ~26 % menos faces cortadas).

O grafo de uma malha 2-D é montado pelas **arestas** — sem isso o particionamento de uma chapa estourava com
`KeyError: 'quad'`, e é o tipo de erro que só aparece no primeiro caso planar. A partição calculada aqui é entregue ao
`decomposePar` pronta: ele aceita, devolve 480 células por processador, e a lista vai sem contagem na frente (com ela
o `decomposePar` recusa o arquivo com "expected label, found (").

### 3. A camada-limite 2-D anisotrópica

Três tentativas erradas antes da certa. O campo `BoundaryLayer` do gmsh funciona em 2-D com **`CurvesList`** (as
curvas, não as *loops*) e **`setAsBoundaryLayer`** — não `EdgesList` com `setAsBackgroundMesh`, que era o que a
primeira versão usava e que não fazia efeito nenhum. O tamanho de ponto da geometria fica como fundo.

O resultado, numa chapa de 0,2 m × 0,1 m com `first_layer_m = 0,002`, `growth = 1,2` e 5 camadas: 386 triângulos,
22 células encostadas na parede, altura mediana da primeira célula **0,002000 m** (contra 0,002 pedidos) e razão de
aspecto **10** — anisotrópica, que é o ponto. A espessura total é a soma geométrica, 0,0148832 m.

### 4. O acoplamento conjugado entre sólidos (`mappedWall`)

O escritor novo é `write_conjugate_case`, com `meshing.build_regions` fazendo uma malha por componente. O caso
multirregião exige cinco coisas que um caso de uma região só não tem, e cada uma delas foi uma parada do solver até
estar certa: `constant/regionProperties` (com `fluid ()` e `solid (...)`, **sem** ponto e vírgula dentro), o
`constant/g` (que o solver lê mesmo em condução pura), um `polyMesh` + `thermophysicalProperties` por região, os
`system/{fvSchemes,fvSolution}` por região **e** os do nível superior, e a interface como `mappedWall` com
`sampleRegion`/`samplePatch`.

O último erro foi o mais instrutivo: o solver reclamou de "Cannot find patch solid_2_to_solid_1 in region solid_1" e
a resposta está no `boundary` que o tutorial *gera* — o `sampleRegion` é obrigatório. Do outro lado, o `checkMesh` não
consegue rodar multi-região com patches mapeadas; o `run` o pula com a explicação escrita em vez de reprovar o caso
por um erro do verificador.

A verificação, com dois sólidos em série (aço k = 45 e cobre k = 400, 0,5 m cada, 400 K / 300 K):

| o que se mede | medido | exato |
|---|---|---|
| T da interface, lado do aço | 310,08969 K | |
| T da interface, lado do cobre | 310,08969 K | **iguais a 8 dígitos** |
| contra a resistência em série | 310,08969 K | 310,1124 K (**−0,007 %**) |
| fluxo medido nos dois lados | 8.091,9 / 8.071,7 W/m² | 8.089,9 W/m² (0,25 % entre os lados) |

O perfil de células de cada região é exatamente linear (resíduo 4,5e−6 K) e o solver converge a 8,8e−11. Refinando de
h = 0,05 para 0,025 m a temperatura da interface **não muda**: o desvio de 0,023 K é da formulação do acoplamento
segregado, não da malha — e o fluxo medido pelos dois lados é a quantidade que mostra a precisão real (0,25 %). Trocar
o `...RadCoupledMixed` pelo `...CoupledBaffleMixed` do tutorial dá exatamente o mesmo número, o que confirma que a
diferença não é do nome da condição de contorno.

### 5. A turbulência (`turbulenceProperties` deixa de sair laminar)

`write_case` ganhou `turbulence="kEpsilon"` (ou `"kOmegaSST"`): com um modelo RAS o caso sai com `0/k`,
`0/epsilon`/`0/omega` e `0/nut`, as funções de parede (`kqRWallFunction`, `epsilonWallFunction`/
`omegaWallFunction`, `nutkWallFunction`), `div(phi,k)`/`div(phi,epsilon)` no `fvSchemes`, a relaxação de cada equação
e a tensão de parede e o `y+` como funções-objeto. A entrada vem de `k = 1,5 (U·I)²` e
`epsilon = Cmu^(3/4)·k^(3/2)/l`, com `l` = 7 % da **menor** dimensão da entrada. Pedir turbulência num caso de
condução, num modelo desconhecido ou sem entrada de velocidade levanta com o motivo.

O canal turbulento — 10 m × 0,1 m (200 × 16 células), U = 5 m/s, ν = 1e−5 m²/s, Re = 1e5, 3.000 iterações do
`simpleFoam`:

| o que se mede | medido | referência |
|---|---|---|
| vazão na entrada / saída | −0,499960 / +0,500000 m³/s | 0,5 m³/s (desbalanço 8e−5) |
| `τ_w` na parede em x = 10 m | 0,056268 Pa | `(Δp/L)·H/2 = 0,056306 Pa` (**0,07 %**) |
| `u_τ` | 0,23721 m/s | Dean `Cf = 0,073 Re^(−1/4)` → 0,22653 m/s (**+4,7 %**) |
| `y+` da primeira célula | 53,5 a 77,2 | faixa da função de parede: 30 a 100 |
| desenvolvimento | `τ_w` constante de 2,5 a 10 m (0,1 %) | — |
| perfil `u+` contra a lei log | dentro de 0,9 de `2,44 ln y+ + 5,2` | região logarítmica |

Não há solução exata para um caso turbulento, e o registro diz isso: o `u_τ` contra a correlação de Dean é uma
comprovação de plausibilidade (+4,7 %, a ordem esperada de um `kEpsilon` com funções de parede nesta malha), e o que
**é** verificação são o balanço de massa e o balanço de momento — a tensão de parede que a função devolve é a que o
gradiente de pressão impõe, a 0,07 %.

## O que continua aberto

- **Contato estrutural no CalculiX**: o `*TIE` entre duas peças não é escrito. Um caso de duas peças exige um deck por
  componente, e a recusa diz isso.
- **CHT sólido-fluido**: o acoplamento escrito é sólido-sólido e sólido-fluido com o mesmo tipo de patch mapeado, mas
  só o sólido-sólido foi verificado (o fluido exige `thermophysicalProperties` de fluido e o `p`/`U` resolvidos na
  região fluida, que o escritor ainda não monta).
- **Turbulência além do RAS**: sem LES, sem `realizableKE`/`kOmega`; os dois modelos escritos são `kEpsilon` e
  `kOmegaSST`, e só o `kEpsilon` foi medido no canal.

## Como retomar

```bash
python -m pytest tests/test_lpm_case_*.py          # 10 arquivos; os do solver são pulados sem OpenFOAM/ccx
python -m pinneapple_neural.lpm_case.regression    # a tabela do conjunto
python -m pinneapple_neural.lpm_case.runner --selftest /tmp/lpm-selftest
```

O `ccx` é encontrado por `calculix.ccx_binary()` (`~/ccx-env/bin/ccx` ou o PATH); os seis testes do deck são pulados
quando ele não está instalado.

O guia de uso está em `docs/guides/lpm_case_pipeline.md`.
