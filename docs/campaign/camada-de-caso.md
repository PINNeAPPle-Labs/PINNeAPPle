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
| módulos novos | 8 (`case`, `cad`, `meshing`, `quality`, `doe`, `runner`, `demo`, `regression`) |
| testes novos | **97** (28 + 23 + 13 + 17 + 16), todos verdes |
| testes existentes de malha/geometria do LPM | 27 verdes, sem alteração |
| `python -m pinneapple_flow coverage` | exit 0 (a razão do pacote está declarada) |
| `ruff check` | limpo |
| corpos do conjunto de regressão | 16 |
| passo de autoteste do executor | 8 s |

## O que ficou aberto, e por quê

- **Escritores de caso por solver.** A camada entrega o caso e a malha; o `blockMeshDict`/`polyMesh` do OpenFOAM e o
  `*INP` do CalculiX continuam sendo escritos pelo caminho antigo (`pinneapple_data.cae.foam`/`ccx`). O que falta é a
  ponte `CaseDefinition → esses escritores`, que é curta mas não é a mesma coisa que a camada de caso.
- **Particionamento só RCB.** O METIS não está instalado; o RCB dá balanço em O(n log n) e é determinístico, mas não
  olha o grafo de vizinhança — a interface fica maior que a do METIS.
- **Camada-limite em 2-D** não é gerada: o gmsh faz camada prismática em 3-D, e a anisotrópica em 2-D exigiria uma
  malha em quadriláteros que o caminho atual não monta.
- **STEP com várias peças** vira uma superfície com nomes por entidade do CAD; a atribuição de **componentes** por
  sólido do STEP (e portanto de material por peça) ainda é manual.
- **O laço adaptativo não está ligado ao modelo do LPM.** A interface (`Proposer`) e o laço estão prontos e testados com
  um propositor sintético; ligar a confiança de `lpm_stages.trust` é uma linha no `propose`, e não foi feita aqui
  porque a campanha já tem `--refine` medido e o número precisa ser comparável com ele.
- **Um caso de solver real de ponta a ponta** (OpenFOAM) não foi rodado neste lote: o `demo.conduction` fecha a cadeia
  com um sistema linear de verdade em 8 s, e o caminho OpenFOAM exige o escritor de caso do item 1.

## Como retomar

```bash
python -m pytest tests/test_lpm_case_*.py          # 97 testes, ~2 min
python -m pinneapple_neural.lpm_case.regression    # a tabela do conjunto
python -m pinneapple_neural.lpm_case.runner --selftest /tmp/lpm-selftest
```

O guia de uso está em `docs/guides/lpm_case_pipeline.md`.
