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
| módulos novos | 9 (`case`, `cad`, `meshing`, `quality`, `doe`, `runner`, `demo`, `regression`, `openfoam`) |
| testes novos | **128** (28 + 23 + 13 + 17 + 16 + 16 + 9 + 6), todos verdes |
| testes existentes de malha/geometria do LPM | 27 verdes, sem alteração |
| `python -m pinneapple_flow coverage` | exit 0 (a razão do pacote está declarada) |
| `ruff check` | limpo |
| corpos do conjunto de regressão | 16 |
| passo de autoteste do executor | 8 s |
| casos resolvidos pelo OpenFOAM de verdade | 3 (`laplacianFoam` 3-D e 2-D, `simpleFoam` 2-D) |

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

## O que continua aberto

- **Particionamento só RCB.** O METIS não está instalado; o RCB dá balanço em O(n log n) e é determinístico, mas não
  olha o grafo de vizinhança — a interface fica maior que a do METIS.
- **Camada-limite em 2-D** não é gerada: o gmsh faz camada prismática em 3-D, e a anisotrópica em 2-D exigiria uma
  malha em quadriláteros que o caminho atual não monta.
- **Interface acoplada entre sólidos** é identificada e escrita como patch `interface` (gradiente nulo dos dois lados);
  o acoplamento conjugado de verdade (`mappedWall`/`compressible::turbulentTemperatureCoupledBaffleMixed`) exige um
  solver com transferência de calor acoplada, que este escritor não configura.
- **Turbulência** não é escrita: o `turbulenceProperties` sai `laminar`, e é o que o escritor promete. Um caso com
  `k`/`ε` precisa dos campos e das condições de parede, que não estão nesta camada.

## Como retomar

```bash
python -m pytest tests/test_lpm_case_*.py          # 97 testes, ~2 min
python -m pinneapple_neural.lpm_case.regression    # a tabela do conjunto
python -m pinneapple_neural.lpm_case.runner --selftest /tmp/lpm-selftest
```

O guia de uso está em `docs/guides/lpm_case_pipeline.md`.
