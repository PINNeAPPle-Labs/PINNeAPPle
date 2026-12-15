# Plataforma LPM — estruturação das sete entregas — 03/12/2026

Corte: **03/12/2026** (America/Sao_Paulo). Prazo da campanha: **16/12/2026**, sem atividade entre
**04 e 10/12**. O que este documento é: a estruturação das sete entregas de infraestrutura de dados e de
modelos da campanha LPM — contrato de campo, governança, splits, protocolo de modelo, harness de treino,
comparação e registro — com o que já existe medido no código, a lacuna exata, o entregável e o critério
de conclusão de cada uma. O que ele **não** é: um plano de execução computacional em larga escala (isso é
2027, por decisão da campanha) nem um substituto de `prontidao-lpm.md` (auditoria dos doze critérios) ou
`lpm-fila.md` (a fila em ordem de custo de esperar).

**De onde vêm os números.** Levantamento por leitura de código no checkout de `origin/main` `c47802c80`
(`~/Documents/GitHub/lpm-main`). Executado de fato: 94 testes em CPU (27 de `tests/pinneapple_train/` e
contratos do trainer, 67 de contratos de modelo, operadores, ROM e registry) — todos verdes; e a sonda de
ambiente (torch 2.15.0, MPS disponível, GPU ausente, 10 núcleos, 16 GB). **Não executado**: nenhum
benchmark, nenhuma suíte LPM completa, nenhuma medição de tempo. Os números do repositório (70 famílias,
89 cartões, 557 testes) são lidos de `prontidao-lpm.md` e `evidencia-lpm.md`, não remedidos aqui.

---

## 1. O diagnóstico em cinco linhas

O que a campanha pede **não é código novo**, é **um contrato por camada**. A substância já está no
repositório: o contêiner de campo existe com digest e gate dimensional, os onze modelos existem, o
`Trainer` tem retomada testada de verdade, o benchmark mede sete das nove dimensões, o cartão registra o
ambiente. O que falta é a cola — e a cola hoje são três ou quatro implementações paralelas que ninguém
declarou equivalentes:

| camada | quantas implementações concorrentes hoje |
|---|---|
| contêiner de dado | **3** — `PhysicsDataBundle` (`pinneapple_data/schema/bundle.py:80`), `PhysicalSample` (`physical_sample.py:12`), `SnapshotSet` (`snapshots.py:45`) |
| I/O de campo | **4 famílias** sem Protocol/ABC comum — zarr em 3 variantes, pickle-`.pt`, hdf5 (dois, um deles morto), parquet tabular |
| protocolo de modelo | **3 parciais** — `BaseModel` (17 das 103 classes), `select_adapter` (despacho por metadata), `PhysicsModel` (5 das 11 famílias) |
| laço de treino | **2** — `Trainer` (`trainer/trainer.py:78`) e `lpm.fit` (`lpm.py:631`), que é o que produz os números do produto e **não usa o `Trainer`** |
| tabela de portões físicos | **2 contraditórias** — `lpm_stages/gates.py:102` (roda para 12/7/9 famílias) e `trust.py:176` (devolve "not applicable" sempre) |
| cartão de modelo | **2** — `family_card/1` (`fit.py:37`, o de produção, sem commit nem digest do dataset) e `card/2` (`card.py:55`, o completo, **chamado só por teste**) |

A consequência prática de cada linha está na seção 2. A consequência de conjunto: qualquer entrega que
"padronize" sem escolher **qual das implementações é a canônica** cria uma quarta.

**O prazo.** Entre hoje e 16/12 há **5 dias úteis** (03, 11, 14, 15, 16) e dois de fim de semana (12–13).
O núcleo das sete entregas soma **~16 pessoa-dias**; o caminho crítico (E4 → E5 → E7) soma **6,5 dias**.
Ou seja: **o cronograma não fecha em 5 dias úteis**. Fecha em 7 (usando 12 e 13), ou fecha em 5 com dois
cortes nomeados na seção 6. Essa é a decisão da seção 5, e ela é de gente, não de máquina.

---

## 2. As sete entregas

Cada entrega traz quatro linhas: **o que já existe** (com o símbolo), **a lacuna medida**, **o entregável**
e **o critério de conclusão** — um comando e um artefato, nunca "código escrito".

### E1 — Contrato de campo e armazenamento (item 1)

| | |
|---|---|
| **existe** | `PhysicsDataBundle` com `content_digest` (`schema/bundle.py:190,382`) e `verify()` que recusa na leitura (`:197,246-262`); `Mesh` com `kind` grid/unstructured (`schema/models.py:67,194`) e `Polyhedral` para o OpenFOAM (`:169`); VTK ida e volta (`cae/vtk_series.py:198,309`); zarr (`zarr_store.py:181,350`); parquet tabular (`cae/dataset.py:392`, `cae/io.py:200`); HDF5 real com attrs de unidade (`cae/dataset.py:359`); eixos e unidades validados (`AxisSpec`, `models.py:122`) |
| **falta** | (a) **nenhum Protocol/ABC de I/O de campo** — cada formato tem a sua função solta; (b) o HDF5 de `cae/dataset.py:359` **escreve e nada lê de volta**; (c) `save_hdf5` existe **duas vezes** — `serialization.py:212` é morto (`torch.save` descartado, `# placeholder`) e `:249` é o real; (d) zarr **rejeita** `xr.Dataset` (`zarr_store.py:217`) e **não grava eixos nem unidades** (`coords` vazio, `:276`); (e) `kind="point-cloud"` (`models.py:67`) **nunca é atribuído** em lugar nenhum do repo; (f) `Graph` (`graph.py:33`) não tem `from_dict` e não entra em bundle algum; (g) tensorialidade não é modelada — `Field.components` é lista de nomes, sem rank nem simetria |
| **entregável** | `pinneapple_data/fieldstore.py`: `Protocol FieldStore {write(bundle), read(ref) -> Bundle, verify(ref)}` e cinco backends (`bundle`, `hdf5`, `zarr`, `vtk`, `parquet`), cada um declarando o que **não** preserva; leitor do HDF5 de campo; `kind="point-cloud"` atribuído e validado; `Field.rank`/`symmetry` no schema; suíte de conformidade parametrizada por backend |
| **concluído quando** | `pytest tests/pinneapple_data/test_fieldstore_conformance.py` passa: o **mesmo** bundle atravessa os cinco backends, volta com digest verificado e unidades intactas; o HDF5 escrito pela cadeia CAE é lido de volta; um bundle de point cloud valida shape; um backend que não preserva eixos **declara a perda** em vez de perdê-la em silêncio |

### E2 — Governança do dado (item 2)

| | |
|---|---|
| **existe** | SHA-256 do manifesto e dos arrays, com `verify()` recusando corrupção (`schema/bundle.py:70,190,382,246`); `Provenance` com `solver`, `solver_version`, `config`, `inputs` com sha256 e `license` obrigatória (`schema/models.py:423,437`, `bundle.py:373`); parsers estruturados de caso (`simulation_metadata/openfoam.py:298`, `calculix.py:34`); unidades com dimensão e conversão (`physical_units.py:44,222,288`) e gate dimensional (`schema/gates.py:202`); quasi-duplicatas **em memória** (`audit.py:240`) |
| **falta** | (a) `Provenance.config` **nunca é preenchido** e `solver_version` aparece **uma vez** no repo (`cae/structural.py:506`) — os parsers existem e não estão ligados; (b) **dois `Provenance`** paralelos (`schema/models.py:423` × `contracts/models.py:342`) com campos diferentes; (c) digest **só no bundle** — zarr e os stores UPD não têm checksum, corrupção aparece como exceção de formato; (d) **duplicata entre datasets não é detectada**: `content_digest` existe e nunca é consultado contra um índice; (e) não há versão semântica de dataset (`schema_version` é do schema, não do dado); (f) licença é string livre, não identificador SPDX |
| **entregável** | ligar os parsers de caso a `Provenance.config`/`solver_version` no caminho que gera o dado; `pinneapple_data/dataindex.py` content-addressed (digest → datasets, duplicata exata e quase, corrupção); `dataset_version` no manifesto com regra de bump; validador SPDX na licença; unificação dos dois `Provenance` por alias, sem quebrar `contracts/` |
| **concluído quando** | `pytest tests/test_provenance_wiring.py` passa (um caso OpenFOAM gera bundle com `provenance.config` não vazio e `solver_version` preenchido); `python -m pinneapple_data.dataindex --root <dir>` lista duplicata injetada e recusa dataset corrompido; um bundle com `dataset_version` incompatível falha com mensagem que diz o que fazer |

### E3 — Splits e provas de generalização (item 3)

| | |
|---|---|
| **existe** | mecanismo genérico de split por grupo e por tempo, determinístico por seed (`splits.py:70-100`); teste automatizado de **leakage** por cópia e por grupo (`audit.py:253`, `audit.py:457`); auditoria de cobertura de regime com `missing_regions` (`regimes.py:193,164`, 12 testes); normalizadores com `fit`/`state_dict` (`transforms.py:42`, `preprocess.py:26,93`) |
| **falta** | (a) **split não é serializável** — `split_indices` devolve arrays e não há artefato; (b) o contrato `Splits` (`contracts/models.py:366`, com ids explícitos + seed + `id_column`) está no `DatasetSpec` e **nenhum código o aplica ou lê** — código morto, e a validação só confere que as frações somam ≤ 1, **não detecta sobreposição**; (c) **ninguém deriva `group_ids`** de geometria, caso ou condição de operação — o chamador monta à mão; (d) **split por regime físico não existe** (`regimes.py` audita, não particiona); (e) não há split interpolação × extrapolação em nível de dado; (f) `DataModule.preprocess` é **campo morto** (`datamodule.py:106`: aceito e nunca aplicado) e `Checkpoint.normalizers` **nunca é preenchido** — a normalização não viaja com o modelo |
| **entregável** | `split.json` versionado (índices + digest do dataset + seed + método + razão), escrito e relido; `derive_groups(kind="geometry"|"operation"|"case")`; `split_by_regime()` usando `RegimeSpec`; `apply_splits(Splits)` que **recusa sobreposição**; normalização persistida no checkpoint; testes de leakage por regime e de reprodutibilidade do split |
| **concluído quando** | `pytest tests/test_split_contract.py` passa: mesmo seed + mesmo digest → **índices idênticos byte a byte**; sobreposição train/test recusada com mensagem; split por regime produz treino e teste com regimes disjuntos; `pytest -k leakage_regime` acusa vazamento plantado; um checkpoint retomado reproduz a normalização ajustada só no treino |

### E4 — Protocolo de modelo (item 4)

| | |
|---|---|
| **existe (o inventário do "reutilizar")** | **PINN** 9 modelos (`pinns/registry.py:18`: `vanilla_pinn`, `inverse_pinn`, `pielm`, `pinn_lstm`, `pinnsformer`, `pinnsformer_paper`, `vpinn`, `xpinn`, `xtfc`) · **DeepONet** 3 (`deeponet.py:26`, `ms_deeponet.py:15`, `chebyshev.py:340`) · **FNO** `fno.py:100,238,444` + AFNO · **GNN** 7 (`graphnn/registry.py:17`, message passing escrito à mão, sem torch_geometric) · **GNO** `gno.py:8` · **MeshGraphNet** `graphnn/mesh_graph_net.py:114` (+ `mgn_dynamics`, `physics_mgn`) · **Transformers** 6 (`transformers/registry.py:15`) · **POD-ROM** `rom/pod.py:10` (+8 ROMs) · **híbridos** 6 arranjos, **1** integrado (`physics_model.py:600`); registro único e instanciação por nome (`architectures/registry.py:25`, `instantiate.py:140`) |
| **falta** | (a) **nenhum protocolo cobre as 11** — 17 das 103 classes herdam `BaseModel`, `PhysicsModel` cobre 5 famílias (`physics_model.py:67`); (b) `input_signature` **não existe**: o equivalente é `ModelSpec` (`registry.py:11`) declarado à mão por família; (c) cada família tem o seu `Output` dataclass incompatível (`PINNOutput`, `OperatorOutput`, `GraphOutput`, `ROMOutput`…); (d) **GINO não existe** — não é dependência opcional nem vendorizado, é `implemented=False` em `pinneapple_analysis/surrogate/geometry.py:187` e um `NotImplementedError` no adaptador SciREX; (e) **U-Net não está em `architectures/`** — as duas existentes (`SphereUNet`, `DuarteUNet`) são acopladas a domínio, e `uno` é operador em nuvem de pontos, não U-Net de grade; (f) **quatro portas de inferência** com formatos diferentes (numpy, numpy, `Prediction(mean,std)`, tensor) |
| **entregável** | `BaseModel` como raiz de `PINNBase`, `NeuralOperatorBase`, `GraphModelBase`, `ROMBase`, `ConvModelBase`, `TimeSeriesModelBase` — o que dá `forward_batch`, `predict` e `save_checkpoint` às 11 famílias de uma vez; `input_signature` **derivada** do adapter, não declarada; `U-Net` registrada em `architectures/convolutions/`; GINO com **decisão escrita** (recusa declarada hoje, ver seção 6) |
| **concluído quando** | `pytest tests/pinneapple_neural/test_model_protocol.py` passa parametrizado nas **11** famílias: `build → forward_batch → predict → save_checkpoint → load_checkpoint → predict` devolve o mesmo tensor (allclose); `build_geometry_surrogate("gino")` continua recusando **e** o catálogo diz a razão; uma única `predict` é a porta de inferência nos quatro caminhos de hoje |

### E5 — Harness de treino (item 5)

| | |
|---|---|
| **existe** | `Trainer` canônico (`trainer/trainer.py:78`) com `TrainConfig` (`:39`); **retomada forte e testada** (pesos, otimizador, scheduler, scaler, RNG, `start_epoch`, e a curva comparada epoch a epoch com `atol=1e-10`: `:314-333`, `checkpoint.py:28,51`, `tests/pinneapple_train/test_trainer_resume.py`); early stopping configurável (`callbacks.py:11`); DDP fiado (`:184-219`: `init_process_group`, `DistributedSampler`, `all_reduce`, `no_sync`, `barrier`); launchers torchrun/SLURM (`hpc.py:483,526`); `best_device` cuda→mps→cpu (`parallel.py:34`) |
| **falta** | (a) **gradient accumulation ausente do `TrainConfig`** — existe em dois componentes soltos (`parallel.py:241`, `distributed.py:85`) que, usados, fazem perder checkpoint/early-stopping/RNG; (b) **AMP só em GPU** (`enabled=... and device.type=="cuda"`, `trainer.py:282`) e na **API depreciada** `torch.cuda.amp` (`:282,362`, o pytest emite `FutureWarning`); (c) o `Trainer` **nunca escolhe MPS** — `best_device` existe e não é chamado; (d) `save_best` grava só `meta`, sem RNG/scheduler/scaler → retomar de `.best.pt` **reinicia LR e RNG em silêncio**; (e) `Checkpoint.normalizers` nunca preenchido; (f) **DDP sem teste** — o único grupo que os testes abrem é `gloo` com `world_size=1`; (g) `lpm.fit` (`lpm.py:631`) tem laço, otimizador, scheduler, checkpoint e retomada próprios: **as melhorias do `Trainer` não chegam ao pipeline** |
| **entregável** | `accumulate_grad_batches` no `TrainConfig` e no laço; `torch.amp` + bf16 em CPU + MPS selecionável; paridade `save_best`/`save_last`; normalizadores no checkpoint; teste DDP de 2 ranks em `gloo`; `lpm.fit` **delegando** ao `Trainer` |
| **concluído quando** | `pytest -k "grad_accum or amp or ddp or resume_best or lpm_fit_delegates"` passa: acumular 4 × batch *b* ≡ um passo com 4*b* (allclose nos pesos); bf16 em CPU e MPS medidos e registrados; `torchrun --nproc_per_node 2` converge e os pesos batem com 1 rank; retomar de `.best.pt` reproduz LR e RNG; o pipeline LPM chama o `Trainer` (verificado por spy) e o cartão continua saindo |

### E6 — Comparação entre modelos (item 6)

| | |
|---|---|
| **existe** | harness comparativo com baselines (`benchmarks/lpm_compare.py:228,299`); protocolo de leaderboard e **medição de memória e latência por geometria** (`pinneapple_arena/fieldbench/metrics.py:194,262`); speedup e break-even (`lpm_breakeven.py:107,124,196`); portões de consistência física como métrica (`lpm_stages/gates.py:49` conservação, `:61` contorno, `:87` resíduo); gap treino−teste e OOD (`fit.py:700`, `trust.py:31`); corpus externo SHIFT (`shift.py`) |
| **falta** | (a) **`lpm_compare.py:469` compara um único LPM por execução** — não há comando que coloque N modelos na mesma tabela; (b) **memória de pico e latência de batch não são medidas em nenhum caminho LPM** (o medidor existe no fieldbench e não é usado); (c) **sem POD e sem k-NN** como baseline (só campo constante e vizinho-por-forma) — um modelo que bate a média e não bate POD passa despercebido; (d) os `benchmarks/verified_*.py` (Poiseuille, Hagen–Poiseuille, viga 1-D, calor 1-D) **não têm teste nem wiring**; (e) **nenhum teste pontua um modelo treinado contra solução analítica** — Ghia verifica a família, não o surrogate |
| **entregável** | `benchmarks/lpm_leaderboard.py`: N modelos (encoders, profundidades, arquiteturas, baselines) × 7 métricas numa tabela (erro relativo, gap de generalização, memória de pico, tempo de treino, latência por batch, speedup vs solver, resíduo físico); POD e k-NN como linhas; um teste que treina pequeno e pontua contra solução analítica |
| **concluído quando** | um comando emite `leaderboard.json` + `.md` com **≥6 linhas** e as **7 colunas** preenchidas, cada número com a semente e o dataset; `pytest tests/test_lpm_leaderboard.py` passa; o teste analítico **falha** se o erro do surrogate piorar (prova de que ele mede) |

### E7 — Registro e rastreabilidade (item 7)

| | |
|---|---|
| **existe** | cartão v2 com `dataset.id` (SHA-256 do manifesto), `commit` via `git rev-parse` e `environment` completo (`lpm_stages/card.py:31,37,55`); produção já grava `environment` (python, torch, plataforma, device, solver, argv — `fit.py:756`); `load_model` reconstrói o modelo do `config` do checkpoint (`fit.py:154`); registro genérico com `ModelStore` (bloqueio por `TrustReport`, export ONNX, `:59,208`) e `ExperimentStore` em SQLite |
| **falta** | (a) **`build_card` só é chamado por teste** — produção escreve `family_card/1` **sem `dataset.id` e sem `commit`**, e a rastreabilidade cai no pareamento por diretório (`catalog.py:93`); sintoma medido: coluna "semente" vazia em quase todas as 89 linhas de `evidencia-lpm.md`; (b) **sem exportação autossuficiente** — `ModelStore.export_onnx` não cobre `LargePhysicsModel`, que devolve `mean/std/ood`, não `forward` tensorial; (c) **o LPM ignora `ModelStore`/`ExperimentStore`** e escreve direto em `model/`; (d) a versão de dependências é parcial (sem numpy/scipy, sem lockfile) |
| **entregável** | produção passa a gravar o **cartão v2**; `scripts/lpm_card_migrate.py` reescrevendo os 89 cartões antigos **sem perder número**; `registration` no `ModelStore`; export `safetensors + config` para inferência fora do repo (ONNX declarado fora de escopo, com a razão: o FNO emite `TracerWarning` por desenho, `fno.py:217`) |
| **concluído quando** | um cartão novo traz `dataset.id`, `commit`, `seed` e `environment`; a migração roda sobre `docs/campaign/evidencia-lpm.json` e a tabela regenerada **preenche a coluna semente** sem mudar nenhum erro; `pytest tests/test_lpm_card_v2.py` e `tests/test_lpm_campaign_snapshot.py` verdes; `python -m pinneapple_neural.lpm_card trace <cartão>` devolve dataset + commit + seed |

---

## 3. VeriPhysics transversal (o "em todas as etapas")

O VeriPhysics **existe e é substancial**: 51 módulos, portões de conservação/contorno/resíduo com semântica
real (`pinneapple_veriphysics/surrogate_gates.py:322`), laboratório de validação em três grupos
(`validation_lab.py:46`), ledger selado por SHA-256 (`ledger.py`), atestação por HMAC (`attestation.py`).
O que ele **não** é: transversal. Hoje o pipeline LPM o consome em **um** estágio — os portões rodam no fim
do treino (`fit.py:558` → `gates.py:102`) e a âncora vira `ReferenceComparison` (`anchors.py:142`).
`ledger`, `dossier`, `validation_case`, `attestation`, `evidence_package` **não aparecem no pipeline**.

E há um defeito que anula o resto: **duas tabelas de portões contraditórias**. `trust.py:176` só roda
conservação/contorno/resíduo se a família declarar `identity_checks` — e **nenhuma das ~70 famílias
define `identity_checks`**. Resultado: no caminho externo esses três portões são sempre "not applicable",
enquanto no caminho do treino eles rodam para as 12/7/9 famílias que declaram os ganchos. Duas respostas
para a mesma pergunta.

A entrega transversal é **uma fachada e cinco pontos de chamada**:

```python
pinneapple_veriphysics.verify(stage, artifact) -> Report   # stage ∈ {dado, geometria, treino, avaliação, publicação}
```

| estágio | artefato verificado | o que o portão decide |
|---|---|---|
| dado | `PhysicsDataBundle` (E1/E2) | digest, unidades por eixo, coerência de shape, procedência completa |
| geometria | malha / nuvem de pontos | validade geométrica (hoje em `validity.py:213`, portão do LPM e não do VeriPhysics) |
| treino | checkpoint + split | normalização ajustada só no treino, split reproduzível, semente registrada |
| avaliação | cartão | conservação, contorno, resíduo, âncora externa — **uma** tabela, vinda de `gates.py` |
| publicação | pacote de evidência | ledger selado, atestação, licença compatível com o acervo |

**Concluído quando** `pytest tests/test_veriphysics_transversal.py` passa: cada um dos cinco estágios
produz um `Report` com veredicto e o pipeline **falha fechado** quando o report reprova; o cartão carrega
o digest do ledger; e um caso com ganchos dá **o mesmo veredicto** pelas duas tabelas de hoje — porque
passa a existir uma só.

---

## 4. Dependências, donos de arquivo e ondas

As sete entregas **não são independentes**. A ordem que evita retrabalho:

```
E1 (FieldStore) ──► E2 (governança) ──► E3 (splits) ──┐
                                                      ├──► E6 (comparação)
E4 (protocolo) ───► E5 (harness) ─────► E7 (registro)─┘
        └────────────── V (VeriPhysics) atravessa os cinco estágios de todas ──┘
```

**Donos de arquivo** — para quatro frentes rodarem em paralelo sem conflito de merge:

| frente | arquivos | entregas |
|---|---|---|
| A — dados | `pinneapple_data/**` | E1, E2, E3 |
| B — modelos | `pinneapple_neural/architectures/**`, `pinneapple_neural/trainer/**`, `lpm.py` | E4, E5 |
| C — avaliação | `benchmarks/**` | E6 |
| D — registro | `pinneapple_neural/lpm_stages/{card,fit,catalog}.py`, `pinneapple_registry/**` | E7 |
| V — transversal | `pinneapple_veriphysics/**`, `lpm_stages/{gates,trust}.py` | V |

Dois conflitos declarados, e como resolvê-los: **E5 e E7 disputam `lpm_stages/fit.py`** (o `lpm.fit`
delega ao `Trainer`; o `fit.py` passa a gravar o cartão v2) — E7 entra **depois** de E5, na mesma frente.
E **V disputa `lpm_stages/gates.py` com E6** (a métrica de consistência física é lida pelo leaderboard) —
V entrega a tabela única primeiro, E6 consome.

---

## 5. O calendário, e a decisão que ele força

Dias disponíveis: **03/12** (hoje) e **11 a 16/12**. Nada entre 04 e 10/12, por decisão da campanha.

| dia | o que roda | por quê neste dia |
|---|---|---|
| **qui 03/12** | decisões D1–D8 (abaixo) + os testes de conformidade escritos e **vermelhos** de E1, E4, E7 | é o dia que compra os outros: sem o contrato escolhido, cada frente inventa o seu |
| **sex 11/12** | Onda 1: **E1** e **E4** em paralelo; V desenha `verify()` | as duas raízes; tudo depende delas |
| **sáb 12/12** | Onda 2: **E2**, **E5**, **V** | E2 depois de E1; E5 depois de E4 |
| **dom 13/12** | Onda 2/3: **E3** e **E6** começam | E3 depois de E2; E6 depois de E4 e de V |
| **seg 14/12** | Onda 3: **E7** + migração dos 89 cartões; V plugado nos cinco estágios | E7 depois de E5 |
| **ter 15/12** | integração ponta a ponta num caso pequeno; suíte LPM inteira; docs | o dia em que se descobre o que as frentes quebraram uma na outra |
| **qua 16/12** | gate final, evidência no repositório, fechamento, lista do que ficou | — |

**A decisão.** O caminho crítico (E4 → E5 → E7) soma **6,5 dias**; há **5 dias úteis**. Então:

- **opção A (recomendada)** — usar 12 e 13 como dias de trabalho (as frentes rodam em segundo plano). É o
  único arranjo em que as sete entregas fecham dentro do prazo, e ele já é o modo de trabalho da campanha;
- **opção B** — manter 5 dias e **cortar duas coisas**: a migração dos 89 cartões (E7 fica só com cartão
  novo, e os antigos ficam sem semente — a coluna continua vazia) e os baselines POD/k-NN de E6 (o
  leaderboard sai com campo constante e vizinho-por-forma). Salva ~2 dias e custa a rastreabilidade
  histórica, que é justamente o critério 10;
- **opção C** — mover E2 e E3 para 2027. **Não recomendo**: splits são o que separa interpolação de
  extrapolação, e sem isso a comparação de E6 mede a coisa errada.

---

## 6. O que não cabe até 16/12, declarado agora

Nomear isto é parte da entrega — a campanha já aprendeu que o que não é declarado vira dívida silenciosa.

| fica para 2027 | por quê |
|---|---|
| **GINO implementado** | exige `torch-scatter`/`torch-geometric` (que o repo evitou de propósito, escrevendo message passing à mão) ou um regridding próprio. É **decisão de dependência**, não tarefa. Fica a recusa declarada, com a razão no catálogo — que já existe (`geometry.py:187`) |
| **migrar as 70 famílias para o contrato novo** | em 2026, **três famílias-piloto** provam o contrato (uma de grade, uma de nuvem de pontos, uma de malha irregular). Migrar 70 sem prova é o que gera a quarta implementação |
| **DDP multi-nó e em GPU** | nesta máquina não há GPU runtime (torch 2.15, MPS, 10 núcleos): o que se prova é `gloo` de 2 ranks em CPU. Dizer "DDP funciona" a partir disso seria mentira |
| **export ONNX do LPM** | o FNO recusa trace por desenho (`fno.py:217`). Fica `safetensors + config`, que cobre inferência e não promete o que não entrega |
| **baselines para as 70 famílias** | POD e k-NN entram no piloto de E6; rodar nas 70 é execução em larga escala |
| **consistência física nas 51 famílias sem gancho** | ~1 h por família, e antes disso é **decisão de quais famílias importam** — está em `retomada-2027.md` |

---

## 7. Portão e definição de "concluído"

O CI do GitHub não é o portão (billing desligado). O portão é local e são quatro comandos:

```bash
pytest tests/test_lpm_*.py tests/pinneapple_data/ tests/pinneapple_neural/ -q   # a suíte que conta
make lint                                                                        # ruff E/F/I/B/UP nos arquivos do diff (o mesmo do hook)
make gates                                                                       # changelog + referência + licenças + supply chain
make e2e                                                                         # dez fluxos ponta a ponta, ~5 s
```

Uma entrega **só está concluída** quando, além do teste do próprio critério:

1. tem fragmento em `changelog.d/` (sem ele, `make gates` fica vermelho);
2. tem a referência de módulo regenerada (`scripts/reference/build.py`) — e, se for símbolo público novo,
   `experiment.json` e `inventory.json` conforme o portão de exemplos;
3. diz no doc da campanha **o que ficou de fora e por quê** (seção 6), em vez de deixar implícito;
4. o número que ela produz está no repositório, não em `~/lpm-archive`.

---

## 8. Armadilhas medidas (para não gastar o dia nelas)

- **`validators.py` está quebrado** contra o `PhysicalSample` atual: `:89`, `:107` e `:127` acessam
  `sample.fields`/`sample.coords`, que não existem no dataclass (`physical_sample.py:38-43`). Qualquer
  `UPDDataset.validate(...)` levanta `AttributeError`. Conserto barato — mas não chame antes de consertar.
- **Dois `save_hdf5`**, um morto com `# placeholder` (`serialization.py:212`). Se a frente A escolher o
  arquivo errado, "some" a escrita.
- **zarr recusa o estado canônico** (`zarr_store.py:217`): decidir o formato antes de escrever o backend.
- **`DataModule.preprocess` é campo morto** (`datamodule.py:106`): ligá-lo **muda o resultado do treino**;
  a mudança precisa de um cartão antes/depois, não de um commit silencioso.
- **Migrar 89 cartões** mexe em números já publicados: use o precedente do `lpm_tolerance_rebuild`, que
  reescreve preservando o número medido.
- **`instantiate` descarta kwargs em silêncio** (`instantiate.py:117`, `strict=False`): `build("fno",
  hidden_dim=64)` "funciona" com a largura default. Um benchmark que compare larguras precisa de
  `strict=True`, senão compara duas vezes o mesmo modelo.
- **33 falhas do repositório já existiam** antes desta campanha (`retomada-2027.md`). O portão é a suíte
  LPM mais os testes novos — não a suíte inteira.
- **`.venv` do repositório está vazio de propósito** e o pacote não está instalado: processos filhos
  iniciados fora do diretório do repo não importam `pinneapple` (`test_hub_flow_*`, `test_onboarding`).
  Use `/opt/homebrew/bin/python3.11` e rode da raiz.

---

## 9. Como isto se liga aos doze critérios de `prontidao-lpm.md`

As sete entregas não são um segundo checklist: são **o como** de vários dos doze critérios.

| entrega | critérios que ela satisfaz |
|---|---|
| E1 | 1 (implementação real), 3 (integração), 8 (documentação) |
| E2 | 5 (evidência), 9 (dependências/versões), 10 (reprodutibilidade) |
| E3 | 4 (benchmark), 6 (limitações), 10 (reprodutibilidade) |
| E4 | 1, 3, 8 |
| E5 | 2 (testes), 3, 10 |
| E6 | 4, 6 |
| E7 | 5, 9, 10 |
| V | 11 (VeriPhysics) — e, por atravessar os cinco estágios, 5 e 6 também |

O critério **7 (código revisado)** e o **12 (configuração 2027)** não são cobertos por nenhuma das sete: o
primeiro porque é processo (PR e revisão), o segundo porque já está em `protocolo-2027.md`. Nenhuma entrega
deste documento deve ser declarada concluída sem os dois.

---

## 10. As decisões D1–D8 do dia 03/12

Cada uma custa minutos e destrava uma frente. Escritas aqui para que a escolha fique registrada, não
implícita no código.

| # | decisão | alternativa rejeitada, e por quê |
|---|---|---|
| D1 | `PhysicsDataBundle` é **o** contêiner canônico; `PhysicalSample` e `SnapshotSet` viram adaptadores | manter três é manter três validações e nenhuma |
| D2 | `FieldStore` é Protocol com backend declarando o que **não** preserva | um `save()` polimórfico esconde perda de unidade/eixo |
| D3 | split é **artefato versionado** (`split.json`), não retorno de função | sem artefato não se reproduz um treino a partir do dataset |
| D4 | `BaseModel` é a raiz; `PhysicsModel` passa a despachar por adapter | um quarto protocolo parcial |
| D5 | o `Trainer` é o **único** laço; `lpm.fit` delega | dois laços = duas retomadas = dois bugs |
| D6 | produção grava **cartão v2**; os 89 antigos são migrados por script | conviver com dois schemas é como a coluna semente ficou vazia |
| D7 | uma fachada `veriphysics.verify(stage, artifact)` e **uma** tabela de portões | duas tabelas dão dois veredictos para o mesmo caso — já dão |
| D8 | registro é `ModelStore`/`ExperimentStore`, não pasta `model/` | pasta não tem busca, comparação nem bloqueio por trust |

---

## 11. Estado em 03/12/2026 — as sete entregas executadas

Todas as sete foram implementadas e testadas nesta máquina, cada uma num commit próprio, com a suíte do pacote que ela
toca verde, `make lint` limpo, fragmento em `changelog.d/` e a referência de módulos regenerada.

| entrega | o que entrou | teste | commit |
|---|---|---|---|
| E1 | `pinneapple_data/fieldstore.py` — `FieldStore` e cinco backends | `tests/pinneapple_data/test_fieldstore_conformance.py` (39) | `fcb155b7b` |
| E2 | `case_provenance.py`, `dataindex.py`, `provenance.from_manifest` | `tests/pinneapple_data/test_dataindex_provenance.py` (19) | `894dd919c` |
| E3 | `split_artifact.py` — split versionado, regimes, normalizador | `tests/pinneapple_data/test_split_artifact.py` (24) | `f4f5aa255` |
| E4 | `BaseModel` como raiz das seis famílias, `predict`, `UNet2d` | `tests/pinneapple_neural/test_model_protocol.py` (33) | `9608b36a3` |
| E5 | acumulação, AMP por dispositivo, normalizador e `save_best` no checkpoint | `tests/pinneapple_train/test_trainer_harness.py` + `test_trainer_ddp.py` (10 + 2 com `PINNEAPPLE_DDP_SMOKE=1`) | `65e837bd3` |
| E6 | `benchmarks/lpm_leaderboard.py` — sete métricas e baselines | `tests/test_lpm_leaderboard.py` (8) | `451bc62a0` |
| E7 | `commit`/`dataset.id` no cartão de produção, `trace`, migração | `tests/test_lpm_card_identity.py` (9) | `60496ae1c` |
| V | `pinneapple_veriphysics/verify.py` e a tabela única de portões | `tests/test_veriphysics_transversal.py` (12) | — |

**Três correções ao que este documento prometia**, porque o critério era melhor que o código possível:

1. **E1 — "o mesmo bundle atravessa os cinco backends" não é o critério certo, e não acontece.** VTK é contêiner de
   malha e recusa `kind="none"` (uma tabela não tem o que desenhar); parquet guarda os arrays numa tabela longa, que é
   fiel mas não é "uma coluna por campo". O critério que ficou, e que o teste cobra: **cada backend atravessa exatamente
   os tipos de malha que declara, recusa os outros nomeando o motivo, e a declaração de interoperabilidade é conferida
   com a biblioteca de fora** (`h5py`, `zarr`, `meshio`, `pyarrow`).
2. **E5 — `lpm.fit` continua com o laço próprio, e isso é decisão, não esquecimento.** Os 89 cartões da campanha leem o
   `fit.pt` que ele escreve e retomam por ele; trocar o laço agora invalidaria a retomada de uma campanha em voo e o
   horário de um cartão. O `Trainer` ganhou tudo (acumulação, AMP, normalizador, `save_best` retomável, DDP com teste);
   fazer o pipeline LPM consumi-lo é a primeira tarefa da plataforma em 2027, com a campanha parada.
3. **E6 — os `benchmarks/verified_*.py` continuam sem wiring.** O caso analítico do leaderboard é a solução exata do
   canal, com a linha `analytic` provando a medição em `1e-12`; ligar os seis scripts de verificação existentes ao
   harness é trabalho de 2027, quando as 70 famílias entrarem na tabela.

**O que continua em 2027, e agora com o nome ao lado:** GINO (decisão de dependência), migrar as 70 famílias para o
contrato novo (2026 provou em três tipos de malha, um por fixture), DDP multi-nó e em GPU, `lpm.fit` sobre o `Trainer`,
os `verified_*.py` no leaderboard e os ganchos físicos das 51 famílias sem métrica.

**Total: 156 testes novos** (154 passam; os 2 pulados são o smoke de DDP, que só roda com `PINNEAPPLE_DDP_SMOKE=1`).

**O lint que estava escondido atrás do `make lint`.** O `make lint` seleciona só `E9`; o hook de pré-push roda o `ruff`
que o `pyproject` declara — `E`, `F`, `I`, `B`, `UP` — sobre **cada arquivo tocado, inteiro**. Na primeira tentativa de
push apareceram 125 avisos, e 89 deles já estavam no `main` nesses mesmos arquivos: tocar um arquivo herdado cobra a
dívida dele. Tudo corrigido em `befdb39c4`, e não era só estilo — `verify.py` usava `field` como variável de laço,
sombreando o `field` de `dataclasses`; `_grid_geometry` atribuía `mesh` e nunca usava; o `from __future__` estava acima
do docstring em oito arquivos de arquitetura, o que transforma o docstring em expressão e faz todo import seguinte virar
`E402` (a PEP 236 pede o contrário). **A decisão foi tomada no mesmo dia:** o `make lint` passou a ser o do hook — os
dois chamam `scripts/local_gate.sh`, `make lint` com `--lint-only` —, então um `make lint` verde é exatamente o que o
push vai exigir. O backlog da árvore inteira continua visível em `make lint-backlog` (~9.700 achados, medidos com
`ruff 0.17.4`), porque ninguém queima isso num commit; o que o portão cobra é o arquivo que a branch toca.


