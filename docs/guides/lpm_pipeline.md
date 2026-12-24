# Large Physics Model pipelines: one model per design space

An LPM is *one trained model for a whole design space*. `pinneapple_neural.lpm` holds the model; this pipeline turns a
parametric family of bodies into the dataset it is trained on, fits it, and reports what the fit measured.
`pinneapple_neural.lpm_pipeline` is the pipeline, `pinneapple_neural.lpm_families` the five families that ship with it.


## Train an LPM with the high-level API

The Python front door is now `pp.lpm` (from a development checkout, until this API is
included in a PyPI release). One model learns a **design space**, not just one simulation.

```python
import pinneapple as pp

print(pp.lpm.families().keys())
print(pp.lpm.family("pp_airfoil"))     # ranges, field units, reference and tolerance
print(pp.lpm.architectures())         # supported backbones and optional dependency availability

result = pp.lpm.fit(
    "pp_airfoil",
    architecture="smart",
    n_geometries=80,
    conditions_per_geometry=3,
    epochs=100,
    batch_designs=8,
    out_dir="runs/airfoil-smart",
)
print(result["held_out_relative_l2"], result["gates"], result["ood_probes_flagged"])
print(pp.lpm.card("runs/airfoil-smart")["trust"])
```

| `architecture=` | Model | Query contract |
|---|---|---|
| `mlp` | Native geometry-conditioned MLP | independent points |
| `attention` (default) | Native geometry-aware attention | independent points |
| `smart` / `geotokens` | Native GeometryTokenOperator inspired by SMART | independent points, separate surface cloud |
| `physicsnemo_domino` / `domino` | NVIDIA PhysicsNeMo DoMINO surface operator | same points/order as the surface |
| `physicsnemo_geotransolver` / `geotransolver` | NVIDIA PhysicsNeMo GeoTransolver surface operator | same points/order as the surface |

SMART is *not* an external proprietary model or weights. It uses the repository's
[geometry-token implementation](geotokens.md), surface normals, operating conditions and
the learned geometry code. It keeps the shared LPM ensemble heads and OOD signature.
Set `width`, `attn_heads`, `attn_layers`, `smart_latent_tokens` and
`smart_sample_points` to tune capacity. Resampling is seeded per training epoch;
inference uses a fixed seed, independent query points and the original geometry.

PhysicsNeMo backbones are optional; install a compatible version in the training
environment (the existing LPM adapters were written against 2.2.2, package
`nvidia-physicsnemo`). They reuse the repository's DoMINO and GeoTransolver input
adapters, with the actual external operator trained end to end through PINNeAPPle's
heads and OOD geometry encoder. This is a hybrid integration, not the upstream
training recipe: DoMINO approximates areas uniformly from point clouds and uses a
signed-distance grid. Both external options are currently **surface only**, not the
volume branch of DoMINO, and do not promise arbitrary independent query sets.
Missing dependencies cause an explicit error; no substitute is trained. Device
defaults to CUDA if available, otherwise CPU for operator backbones; choose
`device="cuda"` explicitly on a supported GPU. Confirm compatibility on your hardware.

### Generate once, train and compare

```python
pp.lpm.generate_dataset("pp_airfoil", "runs/airfoil-data",
                        n_geometries=80, conditions_per_geometry=3)

result = pp.lpm.fit(dataset="runs/airfoil-data", architecture="physicsnemo_geotransolver",
                    epochs=100, out_dir="runs/airfoil-nemo")
reports = pp.lpm.benchmark(
    "runs/airfoil-data",
    architectures=["attention", "smart", "physicsnemo_geotransolver", "physicsnemo_domino"],
    out_dir="runs/airfoil-comparison",
    epochs=100, seed=42, batch_designs=8,
)
```

The comparison reuses the same geometry-disjoint split and seed, saves each candidate
separately, and returns its report; equal epochs do **not** mean equal compute.
For a family without a published split, set `locked_fraction` to reserve a portion
of the held-out bodies as a locked test; do not select models using those scores.
For published campaigns the publisher's split is honored. For those requiring
external data or solvers, install the appropriate prerequisites first.

`pp.lpm.fit` also accepts native training settings, including `lr`, `device`,
`loss`, `replicates`, `resume` and `init_from`. To resume an interrupted fit,
pass the existing dataset directory, the original training settings and
`resume=True` to the same output directory. Use a new output directory for an
independent experiment. An existing dataset manifest is never overwritten by this API.
The other design-space encoders (DeepSets, profile, spectral, graph) are still selectable
via `encoder=`.

### Load and inspect a result

```python
model = pp.lpm.load("runs/airfoil-smart", device="cpu")
description = pp.lpm.family("pp_airfoil")
parameters = {k: (lo + hi) / 2 for k, (lo, hi) in
              {**description["geometry_params"], **description["operating_params"]}.items()}
prediction = pp.lpm.predict("runs/airfoil-smart", device="cpu", **parameters)
print(prediction["fields"], prediction["units"], prediction["ood"], prediction["trust"])
```

The result includes the physical-unit field, ensemble spread (not a calibrated
prediction interval), OOD report and the training card's trust verdict. The model
checkpoint, geometry-separated evaluation, baseline, engineering evidence and
VeriPhysics-related gates remain the native pipeline's artifacts. A low reference
error does not certify physical accuracy or production readiness. Only load
checkpoints you trust. The separate original solver campaign system (cavity /
cantilever) keeps its existing interface via `pp.lpm.campaign(config, out_dir, stage=...)`.

### Existing lower-level API

```python
from pinneapple_neural.lpm_pipeline import run, families

summary = run(families()["pp_fin"], "out/pp_fin", n_geometries=80, conditions_per_geometry=3, epochs=400)
print(summary["held_out_relative_l2"], summary["ood_probes_flagged"])
```

or from the command line:

```bash
python -m pinneapple_neural.lpm_pipeline pp_nozzle --geometries 80 --conditions 3 --epochs 400
python -m pinneapple_neural.lpm_pipeline pp_nozzle --dataset-only --geometries 2000   # data, no fit
```

## The five stages

| Stage | What it does | Where it is written |
|---|---|---|
| draw | samples a geometry, then `conditions` operating points for that same body | in memory (`DesignSpec`) |
| build | surface point cloud + normals (the geometry the model sees), normalised conditioning vector, target field | in memory (`lpm.Design`) |
| write | one `.npz` per design, plus a manifest with the reference, the bounds and every SHA-256 | `dataset/` |
| fit | split **by geometry**, batched design-space training, held-out measurement | `model/model.pt` |
| card | what this run measured and what it did not | `model/card.json`, `summary.json` |

## The five families

| Name | Vertical | Field | Reference |
|---|---|---|---|
| `pp_fin` | electronics cooling: extruded-fin heat sink | fin and base temperature (°C) | 1-D fin theory on the `plate_fin_heatsink` resistance network (Incropera; Elenbaas; Teertstra) |
| `pp_airfoil` | UAV, wind and compressor sections | surface Cp | Joukowski conformal map with the Kutta condition — exact potential flow (Milne-Thomson; Anderson) |
| `pp_nozzle` | propulsion: converging-diverging nozzle | wall Mach and p/p_chamber | quasi-1-D isentropic flow (Sutton & Biblarz; NACA 1135) |
| `pp_exchanger` | process and HVAC: shell-and-tube exchanger | dimensionless shell and tube temperatures | Kern shell side, Gnielinski tube side, ε-NTU from the 1-2 energy equations |
| `pp_bracket` | structural: L-bracket under a tip load | displacement (m) and von Mises (Pa) | immersed finite-element elasticity (`pinneapple_simulation.immersed`), solver-backed |

Each family declares its `reference` — the model behind the target, its citation and the assumptions it does **not**
include — and every card repeats it. A held-out number from this pipeline is therefore a statement about the fit to
that reference. It is not a validation of the model for a real part, and the card says so in `trust.not_measured`.

Two of the five predict dimensional fields (the heat sink in °C, the bracket in m and Pa); the other three predict
dimensionless ones (Cp, Mach and p/p0, θ) because that is how their physics scales. `pp_exchanger` reconstructs the
physical temperatures as `T_cold_in + θ (T_hot_in − T_cold_in)`, and `pp_nozzle` as `(p/p0) × p_chamber`.

## Fitting data this repository did not produce

The five families above compute their own targets, so a good fit proves the *model* can learn a physics this
repository implements — not that it can learn physics as it is actually solved. `pinneapple_neural.lpm_real_data`
closes that gap with a **published campaign**: `pp_airfoil_rans` fits the `airfoil_rans_cst_re4e6_fields` dataset, 436
steady 2-D RANS runs (OpenFOAM `simpleFoam`, k-omega SST, y+ < 1) over 100 Latin-hypercube CST shapes at four
incidences plus four NACA sections at nine, on a shared 228 x 88 O-grid, cc-by-4.0.

Nothing is drawn here: `specs()` returns the campaign's runs exactly as recorded, and `published_split()` hands back
the 15 % of shapes its authors held out before publishing, so a held-out number means what it means in the campaign.
The geometry is the **wall ring** of the O-grid, the field is surface Cp from the solved kinematic pressure, and the
condition is the incidence.

```python
from pinneapple_neural.lpm_real_data import data_gates
print(data_gates())                              # what passed the gates and what was refused
python -m pinneapple_neural.lpm_pipeline pp_airfoil_rans --dataset-only --out out/rans
```

Three gates stand between the data and the fit, and a run that fails one is not written:

| Gate | What it catches |
|---|---|
| the run's own status | the campaign flags 32 runs unsteady; a final-iteration snapshot of an oscillation is not a steady answer |
| the wall pressure must integrate to the campaign's published Cl | the ring, the normals or the sign was read wrong — this is the only check of the extraction itself |
| surface Cp inside what a RANS section can produce | a mis-indexed grid, before it is trained on |

The campaign's own verification — grid study on NACA 2412 (Cl 0.6614/0.6625/0.6624 at 6840/20064/45144 cells, Cd GCI
1.9 %), XFOIL 6.99 (Cl −2.3 %, Cd +4.5 %), a 0.110/deg lift slope against thin-airfoil theory, and NASA TMR NACA 0012
SST (Cd 0.00812 vs 0.0081) — is quoted in the reference and repeated in every card. It is the campaign's, not this
pipeline's. What this family still does not do: it does not validate the RANS itself, and it does not turn a 2-D
section into a 3-D wing.

### What it measured

372 runs pass the gates (100 shapes, 314 train / 58 test by the campaign's own split, no refusal), and the wall
pressure integrates to the campaign's published Cl to a median of 0.0033 in coefficient, worst 0.0159 — the residual
is the viscous part of the reported coefficient, which a pressure integral does not contain.

| Run | Held-out relative L2 | p90 | Cl from the predicted Cp |
|---|---|---|---|
| 96 wide, 150 epochs, 32 designs/batch | 0.216 | 0.321 | 9.3 % median, r = 0.979 |
| 128 wide, 700 epochs, 48 designs/batch, 48-code, 8 frequencies, 3 attention layers | **0.057** | 0.125 | **2.8 % median, p90 6.8 %, r = 0.998** |

The constant-field baseline on the same 58 designs is 0.959, so the model explains what a mean field cannot. The
second row is `train(dataset, out, epochs=700, batch_designs=48, width=128, code=48, n_freq=8, n_heads=6,
attn_layers=3, lr=1.5e-3)`; it takes 19 minutes on one MPS device. The first row is the same data at the defaults,
and it is a useful comparison: on this space the limit was training budget, not the data — the error fell by 3.8x
without a single extra solver run. a commercial mesher Cp error is now flat along the chord (0.05 of the local rms from the
leading edge to 70 % chord); what remains sits near the trailing edge, where Cp is small and the relative error is
large while the absolute error is not.

## A corpus nobody here solved: predicting on SHIFT

The RANS campaign is published by an academic group and this pipeline reads it; a commercial physics-AI platform's **SHIFT** datasets are
published by a company that trains its own LPMs, and they are used here for the opposite purpose. Not one design read
from them may enter a fit: the moment a model has seen those bodies, what they say about them is not outside
anymore. `pinneapple_neural.lpm_stages.shift` reads them off disk for one job — asking a model fitted here what it
says about geometry it never saw, and scoring the answer against a solver that owed us nothing.

Fifteen repositories live under `luminary-shift`; thirteen are `cc-by-nc-4.0` and two (`Submarine`, `CCA`) are
`license:other`; every full repository is `gated: manual` and every `-sample` twin is `gated: auto`. Nothing is
downloaded here: the data is on disk after somebody accepted the terms, and the module's job starts there.

| Fact | Value |
|---|---|
| the case directory | the one holding `merged_surfaces.vtp` — seven datasets name it six ways (`sample_NNNNNN` at the root or under a version directory, `RUN_N`, a case hash, `yaris_xNNNNN`, `variant_NNNN`) |
| the surface file | `merged_surfaces.vtp`, 231 MB for one WING case, read with `read_surface` so only the requested arrays are decoded — and written with `compressor="vtkZLibDataCompressor"`, which that reader inflates block by block |
| the field | `CpMeanTrim`, else `Cp`, else a pressure in pascal (`Pressure (Pa)`), which is divided by the case's own `q∞` and referenced to its own `p∞` — half the surfaces carry one and half the other, and they are not the same number |
| the conditions | `params.json`, read whole and flattened (`velocity.u`), with a `condition_map` saying which key feeds which family parameter |
| the licence | travels with the number: `require_validation_usage` accepts `validation-only` and nothing else, and a card built on it carries the repository and the URL. A tree whose path does not name its repository is refused rather than scored: `cc-by-nc-4.0` and `other` are not interchangeable |

```python
from pinneapple_neural.lpm_stages import shift
shift.fetch("Wing-sample", "~/data/luminary-shift", n_cases=1)          # 240 MB, not 38 GB: one case and its JSONs
cases = shift.samples("~/data/luminary-shift/Wing-sample", limit=2)     # walks for merged_surfaces.vtp
out = shift.report(model, family, shift.designs("...", family, {"alpha_deg": "alpha_deg"}, limit=2),
                   train_designs=train, dataset_name="Wing-sample")
out["outside"]["licence"], out["held_out"]["relative_l2"]
```

`fetch` is the one place in the module that reaches the network, and it needs the caller's own credentials: every
repository is gated, so the download works after the terms are accepted in a browser and `hf auth login` is run — and
without them the error says exactly that instead of surfacing a 401. `fetch_plan` is the pure half: given the file list
the Hub reports, it names the files of `n_cases` cases and leaves the volume `.vtu` and the inter-mesh `.stl`, which
nothing here reads.

A case is subsampled to a deterministic, evenly spaced subset (2 048 points by default) because the model's
neighbourhood features are a distance matrix from the query to the body: a raw 200 000-node surface is a
200 000² matrix. The subset size goes into the design's label, so a report says which one produced the number.

`python -m benchmarks.lpm_compare` puts the answer beside the constant field, on the same gates, for a run of this
campaign or for a SHIFT tree:

```
corpus: pp_nozzle held-out split (400 designs, split by geometry)
model                   held-out     p90   worst  baseline  beaten  gates
lpm                        0.044   0.063   0.180     0.666       0  acc FAIL / base ok
tolerance: 0.02 (the family's own)
```

That is the whole reading of the campaign in one line: the model beats the mean field on all 400 held-out designs and
misses the tolerance its own family declared (0.02). The `held-out` column is the **global** relative L2 — the number
the cards report — while `p90` and `worst` are the per-design spread, and the two are not interchangeable: on the
airfoil family the mean of the per-design errors is 1.31 where the global number is 0.71, both measured on the same
400 designs. the reference operator framework's DoMINO, GeoTransolver and X-MeshGraphNet appear in the same run as **not compared**, with
the reason: their inputs are a signed-distance grid and a mesh bundle built from an Ashton case, not a point-cloud
design, and `pinneapple_data.ashton.physicsnemo_models` measures them there.

**Duas colunas de piso, não uma.** Bater o campo constante é barato: prever a média do treino é o que qualquer coisa
faz, inclusive um modelo que não aprendeu nada sobre a forma. A coluna `vizinho` mede o piso mais forte — o campo
emprestado dos `k=4` corpos do treino mais próximos no espaço de projeto normalizado, levado ponto a ponto pelo
vizinho mais próximo **na superfície** (dois corpos não compartilham a indexação dos pontos, então alinhar por
distância em três dimensões é o que evita somar o campo de um bordo de ataque com o de um bordo de fuga). No
`pp_wing3d`, no held-out de 300 corpos: campo constante 0,953, vizinho mais próximo 0,928, o modelo 0,345 — ele
aprende forma, e não só a média. A coluna só aparece quando há vetor de projeto para os corpos, o que vale num run
desta campanha e não num corpus de fora: lá o corpo deles não tem parâmetro nosso para medir distância.

### The first outside row, and what it says

One WING case on disk is enough to run the question the module exists for:

```
python -m benchmarks.lpm_compare --run ~/lpm-campaign/pp_wing3d \
    --shift ~/data/luminary-shift/OnShape_luminary_crm_version001 --dataset-name Wing-sample \
    --condition alpha_deg=alpha --condition mach=mach

corpus: Wing-sample at OnShape_luminary_crm_version001 — an outside corpus, 1 case(s), cc-by-nc-4.0, validation-only only
model                         held-out     p90   worst  baseline  beaten  gates
lpm                              5.631   5.631   5.631     0.952       1  acc FAIL / base FAIL
ood flag: 1/1 design(s) flagged outside the trained family (mean raw score 317.53)
```

The reading is not subtle and it is the right one: a model fitted on wings of a swept-wing family, asked about a whole
CRM aircraft at a free stream it was never shown, is **5.6 times off and worse than the constant field** — and its own
OOD flag fires at a raw score of 318, which is the model saying so before the error is computed. The same model on its
own 300 held-out designs is 0.361 against the 0.10 tolerance its family declared, and 0.953 for the constant field, so
the outside row is the home row made unmistakable rather than a surprise. Every number here is in the coefficient the
case itself implies: `q∞ = ½ρU∞²` and `p∞` come out of its `params.json`, and the geometry was checked against the
case's own `forces.json` — the pressure integral reproduces the provider's lift to 0.006 % (882 949 N against
882 899 N), and its drag once the 1.29° angle of attack is applied to the axis. A reader that got the triangle winding,
the areas or the units wrong would not reproduce that.

Which of our design spaces a SHIFT repository could validate at all is decided before any number is computed, and the
answer today is one: the model's input dimension has to match the corpus, and the corpus has to state the parameters
the model conditions on.

| our family | conditions on | SHIFT repository that could state it | state |
|---|---|---|---|
| `pp_wing3d` | `alpha_deg`, `mach` | `WING` — both are in every case's `params.json` (read here through its `Wing-sample` twin: the full repository is `manual` gated and this token sees the sample one, same layout and same licence) | measured, above |
| `pp_exchanger3d` | `t_hot_c`, `t_cold_c`, `h_tube_w_m2k`, `h_shell_w_m2k` | `Battery` is the closest (cold-plate CHT), and it publishes module temperature and pressure drop, not the exchanger's field | repository gated, terms not accepted here (403); the field does not match either |
| `pp_fin3d` | `power_w`, `h_w_m2k`, `t_inf_c` | none — no heat-sink corpus | not available |
| `pp_nozzle3d` | `gamma` | none — no nozzle corpus | not available |
| `pp_bracket3d` | `load_n` | none — `a commercial surrogate` is full-vehicle crash deformation, not a structural part | not available |
| the six 2-D families | varies | none — a SHIFT case is an entire 3-D surface, and a `dim=2` model cannot be driven by one | not available |

What the row does **not** say: that the family is wrong. The corpus is out of distribution by construction — a
different aircraft, a different solver, a different level of the model's own design space — and a wing-only
parametrisation cannot state the twelve shape parameters this aircraft has. Two honest ways forward, neither of them
open here: fit a family to the SHIFT bodies and validate it on held-out SHIFT cases (which this module's rule forbids —
the corpus is `validation-only`, and a body a model has seen is not outside anything), or make the comparison on a
corpus that states the same inputs, which is what the campaign's own split already is.

### The rest of the stages

`pinneapple_neural.lpm_pipeline` runs its own five stages — draw, build, write, fit, card — and the writing and the
fitting now live in `lpm_stages/dataset.py` and `lpm_stages/fit.py`, with the pipeline re-exporting them so every
existing import still works. That is a split by what the code does, not a second numbering: the two modules keep the
pipeline's own stage numbers in their docstrings, while the table below uses the `lpm_stages` numbering, where stage 3
is the catalogue and stage 4 the anchors.

The nine stages of `pinneapple_neural.lpm_stages` are not all extracted, and the ones that are each answer a question
the campaign could not:

| stage | module | what it decides |
|---|---|---|
| 0 | `intent` | a `StudyContract` supplies the point and its provenance; a parameter the contract marks missing is a question, not a default |
| 1 | `space` | Sobol/LHS over the family's declared ranges, and the active `refine` near the decision threshold — `--refine N` runs that second round: `N` bodies are simulated where the confidence is closest to the threshold, added to the same dataset as refined, and the model is refit warm from the round it refined (`space.as_specs`, `lpm_pipeline.extend_dataset`) |
| 2 | `geometry` | the body comes from a supplied mesh through `morph`, gated by `check_surface`; `validity_gate` measures how much of the box survives |
| 3 | `catalog` | every dataset on disk, joined to the model whose card names it (by hash on a v2 card, by run directory on a v1 one — and the row says which) |
| 4 | `anchors` | a **measurement** is evidence and never training data; the error becomes a VeriPhysics `ReferenceComparison` |
| 5 | `training` | DoMINO behind the same `fit`/`predict`, and `finetune` as a warm start between design spaces that agree on their point dimension, conditioning width and radii |
| 6 | `trust` | held-out error against the constant field, calibrated confidence, the gates |
| 7 | `card`, `registry` | the versioned record and the index over it |
| 8 | `shift`, `benchmarks/lpm_compare.py` | an outside corpus, validation only, and one table with the same gates |

### The second round, and why a refined body never scores

A fit that stops at the drawn space leaves the model uncertain wherever the sampler happened to leave a gap, and the
campaign has no way to spend ten more simulations where they would buy the most. `--refine N` is that round:

```
python -m benchmarks.lpm_campaign --families pp_fin --refine 8
```

The scores are the model's own **calibrated confidence** on the designs it trained on; `space.refine` clusters the
proposals at the decision threshold rather than at the worst-informed body, because a body already flagged as far
outside teaches a model less per simulation than one it almost understands. The proposals become specs
(`space.as_specs`, dropping anything the family's `validate` refuses), and `extend_dataset` writes them into the same
dataset — one manifest, one list of what the model could have seen — with `refined_geometries` recording which ids the
round introduced and `refinement` recording the round itself: the threshold, the scores it was chosen from, the
labels. The refit is warm from the run being refined (`train(..., init_from=...)`), so the second round spends its
epochs on the new bodies; the architecture comes off the parent's card, because a warm start across two architectures
is a shape mismatch, not a transfer.

What keeps the number honest: **a refined body is never held out**. It was simulated *because* the model was unsure
about it, so it is evidence about the sampler, not about the model — `_split_by_geometry` draws the held-out bodies
from the geometries the sampler drew and pins every refined one into training, and the card says so
(`split.among_refined`). A dataset that carries a published split is not refined at all: somebody else fixed what
"held out" means and a second round would stop being comparable with it.

### No Studio: `apps/lpm_campaign`

Os mesmos fluxos, no navegador, sem uma segunda implementação: a app serve a **página do painel**
(`benchmarks.lpm_monitor`), o `state.json` que ela consulta e as figuras de cada família — e acrescenta o único lado de
escrita que o fluxo pede, que é pôr o próximo trabalho na fila.

```
LPM_CAMPAIGN_DIR=~/lpm-campaign uvicorn apps.lpm_campaign.lpm_campaign.api:app --port 8137
GET  /state.json            o estado inteiro (as 11 famílias, a fila, o refinamento, os corpora externos)
POST /api/queue             {title, command[], cwd?, depends_on?, id?} entra na fila
GET  /api/family/{name}     o cartão, a rodada de refinamento e as figuras de uma família
```

Quem **roda** a fila continua sendo `python -m benchmarks.lpm_queue`: é ele que segura a trava e espera a campanha
terminar, e uma app que disparasse trabalhos a partir de uma requisição seria um segundo executor disputando o mesmo
diretório. A app só lê `LPM_CAMPAIGN_DIR` e o que está abaixo dele — um caminho de fora é recusado em vez de
renderizado — e fica atrás de `LPM_USER`/`LPM_PASSWORD`, porque quem alcança o `POST` pode enfileirar qualquer comando
para o usuário que roda a fila.

### A fila, e o relatório que ela reconstrói

Uma campanha que morre e retoma resolve resiliência, não **sequência**: o refinamento da asa precisa terminar antes de
a comparação com o corpus externo significar alguma coisa, o refit do aerofólio tem de esperar que nenhum outro fit
esteja usando a máquina, e o PDF precisa ser refeito depois de cada um. Isso é uma fila (`benchmarks/lpm_queue.py`) —
uma lista JSON de trabalhos, um executor que segura a trava enquanto um roda, e o próprio `queue.json` como registro:

```
python -m benchmarks.lpm_queue --out ~/lpm-campaign --status     # o que está na fila e o que já rodou
python -m benchmarks.lpm_queue --out ~/lpm-campaign --detach fila.log
```

Cada trabalho é `{"id", "title", "cwd", "command"}` e, opcionalmente, `log`, `depends_on` e `skip_if`; `command` é um
vetor de argumentos, nunca uma string de shell. Duas esperas estão embutidas: antes de cada trabalho ele espera a
trava da campanha (`<out>/.campaign.lock`) ficar livre, e depois de três falhas seguidas ele para — uma fila que
insiste num trabalho que não roda é um laço com log, e a terceira falha é onde uma pessoa precisa olhar.

O relatório (`benchmarks/lpm_report.py`) é o que sobra no fim: lê os cartões, as rodadas de refinamento, os snapshots e
as comparações externas de um diretório de campanha e escreve **um** PDF — a tabela por família com o veredito de cada
uma, o gráfico do erro contra o campo constante, o antes/depois do refinamento, os corpora externos, e a fila. Ele só
lê; a única coisa que escreve é o PDF, então roda contra uma campanha no meio de um fit.

**Todo número carrega o protocolo em que foi medido**, e é a regra que mais mudou o documento: o antes e o depois do
refinamento trazem a marca do snapshot e o número de corpos do held-out; cada linha de comparação traz a sua coluna
`corpos`, porque 0,293 medido em 40 corpos e 0,345 medido em 300 são protocolos diferentes e não modelos diferentes; e
as comparações internas (o DoMINO treinado no nosso espaço, medido no nosso held-out) têm seção própria, longe dos
corpora de fora — misturar as duas coisas é a leitura errada que o documento não pode induzir. A seção **a revisão
externa, e o que ela mudou** registra o que foi corrigido e o que falta, com a ordem em que faz diferença.

Duas seções não vêm de medição nenhuma e não podem faltar: **o pipeline proposto** (as nove etapas, o que cada uma faz,
o que entrega e onde está hoje no repositório) e **os experimentos** — cada pergunta com o critério de resposta
declarado antes de rodar. Um experimento que ainda não rodou aparece descrito do mesmo jeito; o que muda é o campo
*estado*, que é lido dos arquivos (`card.json`, `dataset/manifest.json`, `progress.json`, `queue.json`,
`report/comparison-*.json`) e nunca do que estava planejado. É de propósito: a rodada de refinamento em curso existe no
manifesto e no `progress.json` muito antes de existir no cartão, e um relatório que só lesse cartões diria que nada
está acontecendo enquanto a máquina trabalha.

Três seções existem para responder "o que exatamente estamos esperando deste modelo?", e cada uma tira o que mostra da
coisa que ele descreve, nunca de uma tabela paralela:

- **as geometrias**, uma figura por espaço de projeto. Os corpos de verdade (posto 3 da nuvem: asa, aeronave, corpo de
  Ahmed, casco do moinho, tube sheet, antena, suporte, dissipador, válvula, pilha, joelho de erosão, bocal) são
  **renderizados pelo módulo fotorrealista do Studio** (`pinneapple_tools.visualization.studio`, Cycles em headless). As
  curvas e as folhas (posto 1 e 2: tubo, placa fria, corredor, facada) são desenhadas planas, porque não têm volume para
  mostrar. O render é cacheado em `~/.cache/pinneapple/lpm-renders` (um ciclo de Cycles custa dezenas de segundos e o
  corpo não muda entre campanhas); `PINNEAPPLE_LPM_RENDER=0` gera o PDF sem eles;

Uma família que **escreve a geometria** entrega também a malha, por `FieldFamily.geometry_mesh(spec) -> (vertices,
triângulos)`, e o render usa ela: um cone descrito por 128 pontos renderiza como uma explosão de pastilhas, e o cone que
eles sustentam é um bocal. Hoje **onze das doze famílias 3-D** declaram malha, e a décima segunda (`pp_car`) continua
pela nuvem porque a campanha guarda os pontos do Ahmed body e não as faces. `pinneapple_neural/lpm_meshes.py` tem o que
essas malhas precisam:

- `grid_shell(rows, cols, wrap=, wrap_rows=, pole_rows=)` — a grade estruturada achatada em ordem de linha, que serve
  tanto para uma família que escreve a estação como coluna (`wrap` fecha a costura do corpo de revolução) quanto para a
  que escreve o ângulo como linha (`wrap_rows` fecha a costura do outro lado);
- `box_mesh` e `tube_shell` — os dois corpos que a família **escreve** em vez de amostrar: a chapa com sete aletas e a
  chapa com nove furos passantes não estão na nuvem (a aleta tem 1 a 3 mm e a vizinhança mais próxima de um ponto dela
  está na face oposta), então a malha sai da geometria declarada, fechada por construção;
- `outward` / `align` — a orientação. Quem escreve uma grade em ordem de linha não escolhe para onde as faces apontam, e
  um corpo com as normais para dentro não é o mesmo corpo: `signed_volume` (teorema da divergência) dá o sinal, e há
  teste para isso nas onze;
- `weld` e `merge` — colar as quinas de uma malha montada em blocos e juntar as partes de um corpo.

`render_view` diz de que lado o corpo se deixa ver: o eixo do bocal é x, então a vista é `side`; a asa é uma casca fina
que em perspectiva lê como uma folha curvada, então a vista é `top`, que é onde a planta — envergadura, afilamento,
enflechamento — aparece. A legenda de cada figura diz se ela veio da malha da família ou da nuvem de pontos: a diferença
entre um CAD e um retrato da amostra não fica escondida. Os testes de `tests/test_lpm_catalogue.py` cobram, por família,
que a malha seja finita, indexada, aberta exatamente onde o corpo é aberto (0 arestas de borda no dissipador, no tube
sheet e na antena; 16 no bocal, 24 na pilha, 64 no moinho, 160 na asa) e com **volume positivo**; `tests/test_lpm_meshes.py`
cobra as três contas contra o valor analítico — a caixa, o anel do tubo e as duas costuras da grade.
- **as equações**, em LaTeX, de `pinneapple_neural/lpm_equations.py` (`FieldFamily.equations` aponta para lá), compostas
  pelo mathtext do matplotlib e postas na tabela como figuras. Um modelo ajustado à equação errada treina perfeitamente
  e não serve para nada, então a equação fica ao lado do número desde o começo — e um teste renderiza as 56 para que
  uma equação que não compile falhe ali, não no PDF;
- **o campo**, três painéis por família medida — referência, previsão e erro — tirados do `view.json` que o fit deixa
  ao lado do cartão (o pior corpo held-out, na unidade do campo). Sai do registro da campanha, então não pode discordar
  do número da tabela; os dois primeiros painéis parecem iguais a olho mesmo quando o modelo erra, e é o terceiro que
  mostra *onde*.


## Three dimensions

The five families above are 2-D: a section, a meridian, a plate. `pinneapple_neural.lpm_families_3d` keeps the same
pipeline and answers the same five problems in three dimensions, where an industrial surrogate is actually asked for
one.

| Name | Problem | Field | Reference |
|---|---|---|---|
| `pp_wing3d` | swept, tapered, twisted wing at a compressible free stream | surface Cp (960 points) | 3-D vortex lattice on the camber surface, strip-coupled to the 2-D Hess-Smith section solution, Prandtl-Glauert |
| `pp_fin3d` | extruded-fin heat sink under a chip of known power | fin and base temperature (950 points) | 3-D conduction with a Robin boundary, immersed finite-cell method |
| `pp_bracket3d` | L-bracket under a tip load | displacement and von Mises (192 points) | 3-D linear elasticity on conforming quadratic tetrahedra (gmsh P2) |
| `pp_nozzle3d` | scarfed (vectoring) nozzle | wall Mach and p/p0 (128 points) | sector-wise quasi-1-D isentropic expansion on a surface of revolution |
| `pp_exchanger3d` | tube sheet of a shell-and-tube exchanger | temperature (194 points) | 3-D conduction with a Robin condition on every surface, immersed finite-cell method |

```python
from pinneapple_neural.lpm_families_3d import families_3d
from pinneapple_neural.lpm_pipeline import run

summary = run(families_3d()["pp_wing3d"], "out/pp_wing3d", n_geometries=80, conditions_per_geometry=3)
```

Each is checked against a property of the physics rather than against itself: the wing's composed pressure must
integrate, section by section, to the load the lattice asked for, its lift must obey Prandtl's lifting-line law as the
aspect ratio grows, a symmetric section at zero incidence must carry no load, and Cp at Mach must be Cp at zero Mach
divided by β. The heat sink must balance its energy and run cooler when the convection coefficient rises. The bracket
must be linear in the load and unchanged when the mesh is refined.

The nozzle and the exchanger name the assumption that carries them, because it is the one a reader has to weigh.
`pp_nozzle3d` expands each meridional sector as its own quasi-1-D streamtube: the sectors do not exchange mass,
momentum or heat. The real three-dimensional flow does, and the non-uniformity that communication leaves behind is
exactly the loss a scarf produces — so the family's exit Mach is the sector-wise answer, not the flow's.
`pp_exchanger3d` takes both fluids as boundary conditions (film coefficients and inlets) and solves only the metal: it
is the temperature a thermal-stress analysis would take as input, not the stress.

One thing none of them claims: there is no 3-D compressible Navier-Stokes here. `pp_wing3d` is the linearised
compressible lifting surface, so a transonic case is a subsonic field stretched by 1/β and a shock is not in it.

A note on the bracket, because it is the kind of thing a card cannot say for itself: the immersed finite-cell grid was
the first attempt, the one the heat sink uses, and it was rejected here. On a thin plate in bending at order one,
halving the grid moved the tip displacement by 55 %. Conforming P2 tetrahedra on the same part move by 0.9 % and then
0.3 %; that is the path the repository already verifies against CalculiX, and it is the one the family uses.

## Running the campaign

`benchmarks/lpm_campaign.py` runs every design space end to end: one dataset, one fit, one card, in the order that
leaves usable models if the night gets cut short.

```bash
./benchmarks/run_lpm_campaign.sh                       # plan, then start it detached, output in ~/lpm-campaign
./benchmarks/run_lpm_campaign.sh --list                # the menu: what each design space predicts and how big it is
./benchmarks/run_lpm_campaign.sh --status              # what already exists, and what each model scored
./benchmarks/run_lpm_campaign.sh --plan                # the plan and the cost estimate, nothing starts
./benchmarks/run_lpm_campaign.sh --stage dataset       # the data only
./benchmarks/run_lpm_campaign.sh --stage train         # the fits only
./benchmarks/run_lpm_campaign.sh --families pp_wing3d --geometries 800 --epochs 900   # one family, bigger
```

The sizes are **data**, in `benchmarks/lpm_recipes.json`: `full` is the campaign, `smoke` is the wiring check. Change
the file to change the campaign, or override it for the families of one run with `--geometries`, `--conditions`,
`--epochs` and `--width` — which is what you want when a family turns out to be the one worth scaling.

`--status` is the one to run before and after a night: it reads each `manifest.json` and `card.json` under `--out` and
prints, per family, the designs written, the held-out error, the constant-field baseline and the OOD probes. A model at
or above its baseline has not learnt the design space, and no amount of watching it train changes that.

or the module directly, if you would rather keep the log where you choose:

```bash
python -m benchmarks.lpm_campaign --plan                     # what would run, and the estimate
python -m benchmarks.lpm_campaign --scale smoke              # the whole wiring, about four minutes
python -m benchmarks.lpm_campaign --detach ~/lpm-campaign.log --out ~/lpm-data
```

It **resumes**: a dataset whose manifest is there is not regenerated and a model whose card is there is not refitted,
so a run that dies at the seventh family restarts at the seventh family. `--force` is the only way to change that. It
also writes `failures.json` with the traceback of any family that raised and carries on with the rest, and exits 1 at
the end so a scheduler sees it. `--detach` re-runs the command with `os.setsid()`, which is what actually protects a
long fit: `nohup` only ignores SIGHUP, and what kills it is the process group going away.

The full recipe, as estimated from the measured cost of one reference evaluation and of the 3-D wing's fit:

| Family | Bodies × conditions | Dataset | Fit | Note |
|---|---|---|---|---|
| `pp_fin`, `pp_airfoil`, `pp_nozzle`, `pp_exchanger` | 400–600 × 3-4 | under a minute | 3.6–5.4 h each | closed-form or cheap FEM references |
| `pp_bracket` | 200 × 2 | 24 s | 1.2 h | immersed FEM, 2-D |
| `pp_airfoil_rans` | the campaign's 372 runs | 19 s (a 500 MB download the first time) | 1.3 h | no design space of ours: its authors' |
| `pp_wing3d` | 400 × 3 | 72 s | 3.6 h | a lattice and a section solve per design |
| `pp_fin3d` | 300 × 2 | 16 min | 1.8 h | 3-D immersed heat, ~1.6 s per design |
| `pp_nozzle3d` | 400 × 4 | 32 s | 3.6 h | closed form per sector, milliseconds |
| `pp_exchanger3d` | 250 × 2 | 6 min | 1.5 h | 3-D immersed heat, ~0.7 s per design |
| `pp_bracket3d` | 150 × 1 | 38 min | 0.5 h | P2 tet mesh and direct solve, ~15 s per design |
| `pp_reservoir_opm` | the campaign's 539 designs (11 scenarios × 49 steps) | 3 s (reads `dataset.npz`) | ~1.4 h | no design space of ours either, and no geometry in it: the grid is fixed |
| `pp_cavity_ghia` | 160 × 2 | ~33 min | 5.4 h | 6 s per case; the only reference here checked against a measured table |

About 28 hours in all on one machine, and the two 3-D solids are half of the wall clock even though they are the two
with the fewest designs. Put `--out` outside the repository: the datasets are the bulk of it.

What to check first when the campaign lands: `campaign.json` holds the held-out error, the constant-field baseline and
the OOD probe count per family. A family whose held-out error is close to its baseline has not learnt the design space,
and the fix is more bodies, not more epochs — the 2-D families needed 60 to 240 bodies to reach 0.06-0.17 and the 3-D
wing is at 0.51 with 24, which is a smoke test, not a result.

## One design space at a time

The campaign runs its families **in sequence, in one process, on one device**: nothing is parallelised, because the
machine that runs a campaign is usually the machine somebody is working on. A lock (`<out>/.campaign.lock`, holding the
pid) makes that true across processes too — a second campaign pointed at the same `--out` refuses to start rather than
refitting what the first is fitting.

Two flags exist for a machine that has to stay usable:

```bash
./benchmarks/run_lpm_campaign.sh --threads 4    # cap the torch/BLAS pools (default: half the cores; 0 leaves them)
./benchmarks/run_lpm_campaign.sh --max-hours 6  # finish the family in flight, then stop; re-run to go on
```

`--max-hours` stops **between** families, never inside one: a dataset that is half written has no manifest and would be
thrown away, which is exactly the work a night is meant to keep. A stopped run writes what it has to `campaign.json`,
says so in `runner.json`, and exits 0.

## When it dies

A long campaign on a desk machine gets killed — a lid closed at the wrong moment, a memory spike, something the
unified log does not record. Two things make that cost minutes instead of a family.

**The fit checkpoints.** While `train(..., resume=True)` runs — what the campaign always passes — `fit` rewrites
`model/fit.pt` every fifteen minutes and after the last epoch, with the weights, the optimizer and scheduler state and
the loss history. The next start continues from the epoch after the checkpoint instead of from one, so the cosine
schedule and the Adam moments are the ones the run had. The file is deleted when the fit finishes, and a checkpoint
whose recipe (designs, epochs, batch, learning rate, seed) does not match the call is ignored and replaced, so a
`--force` with a different recipe cannot inherit an old run's history. A half-written dataset is a different case: a
dataset without a manifest is still thrown away, which is why `--max-hours` stops between families.

**Something restarts it.** Three launchd jobs, each of which can be submitted from a shell without a plist:

```bash
launchctl submit -l com.pinneapple.lpm -- /bin/bash -lc \
  "cd ~/Documents/GitHub/lpm-five && exec python3 -m benchmarks.lpm_campaign --out ~/lpm-campaign"
launchctl submit -l com.pinneapple.lpm-watch -- /bin/bash ~/lpm-campaign-watch.sh   # restarts the campaign, then the 900-body airfoil refit
launchctl submit -l com.pinneapple.lpm-guard -- /bin/bash ~/lpm-campaign-guard.sh   # restarts the two above
```

`launchctl list | grep pinneapple` is the status. The guard exits once `~/lpm-campaign/.finished` exists, which the
watcher writes after the last refit. The guard checks for a running process before submitting, because a `launchctl
submit` job leaves the table when its process exits but a process can also outlive its entry, and a second campaign
against the same `--out` would only fight over the lock.

## Following it on one screen

A fit is four hours with nothing on stdout, so a screen that read `card.json` would show every family as *pending*
until the moment it was done. The pipeline writes progress instead — `progress.json` in `dataset/` and in `model/`, at
the interval `--progress-every` asks for (five seconds by default), with the designs or epochs finished, the rate and
the time still needed. `benchmarks/lpm_monitor.py` reads those files plus `runner.json`, `campaign.json` and
`failures.json`, and serves them:

```bash
python -m benchmarks.lpm_monitor --out ~/lpm-campaign            # http://127.0.0.1:8130/
python -m benchmarks.lpm_monitor --out ~/lpm-campaign --state    # the same state as JSON, and exit
python -m benchmarks.lpm_monitor --out ~/lpm-campaign --detach ~/lpm-campaign/panel.log   # outlives the shell
./benchmarks/run_lpm_campaign.sh --watch                         # start the campaign and open the panel
```

One row per design space: what it predicts and against which reference, the stage it is in (draw → build → write →
fit → card), the progress of that stage with its ETA, the held-out error and the constant-field baseline once the card
exists, and when it was written. A family whose held-out error is at or above its baseline is marked as a fit that did
not learn the space — not as a run that failed, because it ran.

Two things the panel deliberately will not do. It does not import the families to ask how a run is going: it reads
files, so what it shows is what a run that died left behind. And it does not draw a progress file older than three
minutes on a running stage as live — it marks it stale, because a fit that stopped writing is a fit that stopped.

### The figures and the 3-D viewer

Clicking a finished design space opens its figures. They are drawn by `benchmarks/lpm_figures.py` from
`model/view.json` — the file the fit writes next to the card — using this repository's own plotting
(`pinneapple_tools.visualization`), so a figure the campaign shows and a figure a report carries come from one theme.

| Figure | What it answers |
|---|---|
| `loss` | did the fit converge, or did it stop early with the curve still falling? log scale over the sampled epochs |
| `design` | where the designs are in the design space, on its two widest parameters, with the held-out bodies in a second colour — the split is by geometry, so a separated dot is a body the model never saw |
| `geometry` | the bodies behind the samples, drawn from the point cloud the model is given, one panel per sample |
| `prediction` | the reference (solid) against the model (dashed) along the ordered query points, one row per field and one column per body, each with its own held-out relative L2 |
| `viewer` | the **Studio's own 3-D page** (`pinneapple_tools.visualization.studio.web.web_viewer`, `single_file`), served in the panel above the figures: drag to orbit, scroll to zoom, switch between the fields on its top bar |

The viewer needs a skin, and the families hand the model a point cloud, so `lpm_figures.scene` triangulates each body
in its own best-fit plane. That is the least inventive surface the points support — it makes a plate, a wing or a
bracket the thin body it is, and it fills a concave silhouette, so a nozzle's interior reads as solid. Its caption says
"the point cloud, triangulated in the best-fit plane" rather than "the body". The samples stand side by side: they are
four different bodies of the same family and, drawn at their own coordinates, they would sit on top of each other. The
field colours the skin only when the field's values were computed on the body's own points (`view.json` records that as
`at_points`), and a view written before the flag existed is decided from the data instead of guessed.

The samples are chosen, not cherry-picked: the best, the median and the worst held-out body by relative L2, plus one
training body for contrast. A picture of one held-out body is a picture of that body — it is not a statement about the
design space, and the caption says so.

A family fitted before `view.json` existed has no figures; the panel says that instead of drawing an empty chart. An
old figure is never served against a newer fit: the PNG is rebuilt when the view is newer than it.

## Three rules the pipeline enforces

**The split is by geometry, never by design.** A design space runs several operating points on the same body. Splitting
by design would let the model see a body during training and be scored on that same body at another operating point,
which reads as generalisation without being it. `_split_by_geometry` holds out whole bodies.

**The point cloud is the geometry, and everything else is conditioned.** A taller fin, a thicker section or a wider
nozzle changes the points, so the geometry code sees it. Parameters the outline cannot carry — a tube count, a
shell-to-length ratio — go into `geometry_features` and join the conditioning vector next to the operating point. A
family that leaves out a parameter its field depends on gives the model two bodies it cannot tell apart, and the fit
pays for it: `pp_exchanger` declares three such features for exactly that reason.

**A design the reference cannot represent is refused, not written.** `FieldFamily.validate` returns the reason;
`draw` re-draws the operating point and `build` raises rather than writing a number the reference never justified
(a forced-convection draw at 1e-6 m/s is numerically finite and physically meaningless).

Field scaling (`field_scale`) brings every field to order one before the loss sees it, so a family predicting a
displacement in metres and a stress in pascal does not train on the stress alone. Errors are always reported in the
family's physical units, with the scale undone.

## What a run measures

`summary.json` and `model/card.json` carry, for that run only:

- `held_out.relative_l2` and `relative_l2_p90` on bodies held out by geometry;
- `held_out.constant_field_baseline_relative_l2` — predicting the training-average field, the bar any surrogate must
  clear;
- `ensemble_spread` — the spread between bagged heads, **not** a confidence level;
- `ood` — the alarm on the family's probes outside the family and on the held-out designs, reported as measured: a
  probe the model does not flag is not thereby inside its validity domain. The signature is the **design** — geometry
  code plus the operating parameters, the parameters scaled by the range seen in training — and "far" is measured
  against the **median distance between two training designs**, not against the nearest neighbour: an archive that
  repeats the same body with small variations (the reservoir varies the time step over one geometry) has a
  near-duplicate beside every entry, and a nearest-neighbour reference collapses to that step and flags everything.
  Shape and condition are measured on **two separate scales** and the alarm answers to whichever passes its own
  threshold: one scale for both, as it was, hides one of them — the airfoil's 36 % section sat at 0.02 of the mixed
  score because the condition spread (four conditions per body) is what sets the scale. The shape side carries two
  vectors: the network's geometry code and `shape_profile` (a deterministic D2 + principal-axes + normal-orientation
  descriptor, no trainable weight), because the code is a mean over points and a mean does not see arrangement. The threshold comes from the
  **validation** split. `benchmarks/lpm_ood_rebuild.py` rewrites the reference of an
  already-trained model without touching its weights and records `rebuilt.evaluated_on`,
  `rebuilt.calibration_is_the_measure` (true when the manifest has no separate validation, as with `pp_car`) and
  `rebuilt.evaluated_is_extrapolation` (true when *every* evaluated design sits outside the trained range, as with
  `pp_reservoir_opm`, whose published number is therefore an extrapolation error);
- `trust.decision` — always `not_verified_until_independent_review`, with the list of what was not measured.

A family also declares `tolerance`, the held-out relative L2 its own gate asks for. The gate is reported with the
measured value, never used to hide it.

### A evidência: o que o número não diz sozinho

Um erro de held-out é um número sem barra de erro, medido num conjunto que também decide as escolhas do pipeline.
Quatro coisas no cartão existem para fechar essa distância, e todas são opcionais na linha de comando da campanha
porque custam tempo de máquina:

- **`--replicates K`**: o mesmo split, `K` sementes. O que muda entre as repetições é a inicialização e a ordem dos
  lotes, **não** os corpos — se o split mudasse junto, o desvio mediria a sorte do sorteio e não a do treino. O cartão
  guarda `repetitions` com as sementes, os erros e o desvio; uma diferença entre duas famílias menor que esse desvio
  não é uma diferença entre famílias.
- **`--locked F`**: uma fração das geometrias do held-out fica **travada** — medida uma vez, e consultada por nenhuma
  decisão do pipeline (o refinamento lê a validação, nunca ela). `card["locked_test"]` diz `used_for_selection: false`
  e a `view.json` marca o terceiro grupo, para que ninguém a reconstrua como treino por engano.
- **`--refine-control N`**: o grupo de controle da aprendizagem ativa. A mesma quantidade de corpos, com a mesma
  perturbação, escolhidos ao acaso numa cópia do run (`<out>/<família>-control/`). O que a aquisição comprou é a
  diferença entre as duas rodadas; sem o controle, o ganho do refinamento não tem autor.
- **a evidência por família** (`card["evidence"]`): as *métricas de engenharia* — a família declara o que o campo
  significa em número (`engineering_metrics`: a sustentação do aerofólio integrada no contorno e conferida contra
  Kutta-Joukowski, o `C_L` da asa pela malha, a resistência térmica do dissipador) — e os *portões* de
  conservação, contorno e resíduo, perguntados só onde a família declara a quantidade conservada (`field_integral`), o
  valor de contorno (`field_boundaries`) ou a equação (`field_residual`). Um portão que ninguém perguntou sai
  `not run` com a razão, nunca `passed`.

O **ponto de equilíbrio** é medido à parte, porque mede outra coisa: `python -m benchmarks.lpm_breakeven --out
<campanha> --json <campanha>/report/breakeven.json` mede o tempo do solver da própria família (mediana de corpos
**diferentes** — repetir o mesmo projeto mediria o cache), o tempo de inferência, e devolve
`N* = (T_dataset + T_treino)/(T_solver − T_inferência)`. Uma família cuja referência é fechada não tem `N*`: para ela o
surrogate não se paga, e o relatório diz isso em vez de omitir a linha.

## Adding a family

Subclass `FieldFamily` and implement two methods:

```python
from pinneapple_neural.lpm_pipeline import DesignSpec, FieldFamily, Reference

class MyFamily(FieldFamily):
    name, title, domain = "pp_mine", "...", "..."
    field_names, field_units = ("field_a",), ("Pa",)
    geometry_params = {"length_m": (0.1, 1.0)}          # how the body is drawn
    operating_params = {"load_n": (1e3, 1e4)}           # how it is run
    characteristic_length_m = 1.0                        # the geometry is divided by this
    reference = Reference("...", "...citation...", ("assumption it does not include",))
    equations = ("σ = M y / I;  M = P (L − x)",)         # what the reference solves, and what the report prints
    tolerance = 0.05                                     # the bar this family holds itself to

    def points_and_normals(self, spec: DesignSpec):      # (P, dim) points and outward normals, metres
        ...
    def field(self, spec: DesignSpec):                   # (P, len(field_names)), from the reference
        ...
```

Then add it to `families()`. If the reference has a validity range, override `validate`; if the body has geometry the
outline cannot show, declare `geometry_features` and `geometry_feature_values`; and write `equations` — one line per
equation, in the form a person would check the reference against — because the report prints it next to the family's
number and it is the only place that says *which* physics the number is about. The tests in
`tests/test_lpm_pipeline.py` are the template: every family is checked against an identity that does not come from the
family itself (lift against ρUΓ, the area-Mach round trip, ε-NTU against its closed form, the fin equation, linearity
and mesh convergence of the FEM). `tests/test_lpm_catalogue.py` adds the three gates every family in the catalogue
must pass before it can hold a dataset.

Quatro ganchos opcionais são o caminho do campo até o número que o engenheiro lê. Todos devolvem vazio/`None` por
padrão, e o cartão registra "não declarado" em vez de zero:

```python
    def engineering_metrics(self, spec, points, field):  # {"cl": ..., "r_th_k_per_w": ...}
    def field_integral(self, spec, points, field):       # a quantidade que tem de somar exato (portão de conservação)
    def field_boundaries(self, spec, points):            # [(nome, máscara, valor)] onde o campo é conhecido
    def field_residual(self, spec, points, field):       # a equação do campo, normalizada por ela mesma
```

Eles são chamados com o **alvo** e com a **previsão** nos mesmos pontos, então a comparação é de números e não de
campos: um modelo pode acertar o L2 e errar 20 % da sustentação. Uma família que declara os quatro tem os quatro
portões medidos a cada fit; uma que não declara nenhum fica com "not run, com a razão", e isso é uma afirmação sobre
a evidência, não uma nota boa.

## The industrial catalogue

Five more design spaces live in `pinneapple_neural/lpm_families_industry.py`, built the same way and answering the
problems a customer actually brings. What each one's reference is — and what it is not — is the whole point of listing
them here:

| family | field | reference | does not contain |
|---|---|---|---|
| `pp_motor` | air-gap flux density `B_n(θ)` | 1-D magnetic circuit: magnet MMF over the pole arcs, armature reaction of a sinusoidal current sheet on the d-axis, one permeance, a smooth 2.05 T saturation ceiling | slotting, fringing, leakage, a finite-element field; torque and loss are *integrals* of this field, not separate targets |
| `pp_coldplate` | surface temperature **rise** | 1-D energy balance along the channel, Shah & London / Gnielinski film coefficient, base conduction, the fin spread between two channels | the flow field, manifolds and maldistribution, 3-D conjugate conduction, two-phase |
| `pp_turbine` | blade surface `Cp` | blade-element momentum with Prandtl tip loss, section solved by the Hess-Smith panel method | a measured polar (the lift is a thin-section estimate with a stall cap), yaw, tower shadow, aeroelasticity; the section incidence is clamped at 12 deg, where the panel answer stops meaning anything |
| `pp_aircraft` | wing **and tail** `Cp` | one vortex lattice over both surfaces, each section solved at its own strip's lift, Prandtl-Glauert | the fuselage (it carries the tail, it is not in the lattice), propeller slipstream, a shock |
| `pp_car` | surface `Cp` on 1751 points | the **published** OpenFOAM k-omega SST campaign in this repository: 54 Ahmed-body runs, one shared surface | nothing of its own — it *is* data; the campaign's L1 mesh and its steady-RANS closure travel with it |

Two of them are worth stating in a sentence more than a table:

- **`pp_car` is not generated.** It reads `examples/end_to_end/ahmed_body/results/dataset/ahmed_body.npz` and hands the
  pipeline the split its authors defined — 34 runs train (the campaign's validation runs included, they were never its
  reported held-out), the 10 test runs are held out, and the 10 **extrapolation** runs (34-40 deg of slant, past the
  trained 1.5-33) are the family's own `ood_probes`. Measured probes beat invented ones.
- **`pp_coldplate` predicts the rise, not the temperature.** Three kelvin of spread over a 60 C plate is 5 % of the
  absolute value: a model that predicted the mean would score well and learn nothing. The field is the rise over the
  inlet, and the absolute temperature is `t_inlet + rise`.

### The gate: a job that only runs on top of a family that earned it

The catalogue is not queued as "next" — it is queued **conditionally**. A job may declare `requires`:

```json
{"id": "motor-full", "command": [...], "depends_on": ["fin3d-refine"], "requires": ["pp_wing3d"]}
```

Before running, the runner asks each family's card (`card_gate`): measured on bodies it never saw, **inside the
tolerance the family declared before measuring**, and better than the constant field. A card that fails it turns the
job into `skipped` with the number that stopped it, in the queue's own record; a card that does not exist yet turns it
into `blocked`. A queue that carried on regardless is how a campaign ends up with five models nothing was ever
verified against.

A requirement can also name the weaker claim:

```json
"requires": [{"family": "pp_wing3d", "criterion": "baseline"}]
```

`criterion` is `"tolerance"` (the default) or `"baseline"` — better than the constant field, nothing more. Both are
measured on held-out bodies and written into the record, so which one admitted a job is never a matter of memory.

### The two catalogues, and why there are two

The wing came back from its refit at **0.3447** on held-out bodies: twelve times the 0.10 tolerance the family declared
before it measured, and far better than the constant field's **0.953**. Two claims are on the table and only one of
them is true. A single gate would force a choice between discarding the work and overstating it; the campaign carries
**two catalogues** instead, with the same design spaces and different admission criteria:

| catalogue | criterion | what admission means |
|---|---|---|
| `rigor` | `tolerance` | the reference design space reached the tolerance it declared — the strong claim |
| `baseline` | `baseline` | the reference design space beat the constant field — the honest claim for work that does not build on its physics |

`python -m benchmarks.lpm_catalogues --queue ~/lpm-campaign/queue/queue.json` rewrites the queue so that **every** new
family has one job in each catalogue (`<família>-rigor`, `<família>-baseline`), and writes both criteria into the
queue's `catalogues` block, which the report prints. Nothing is discarded: a job the gate turned down is `skipped`
with the number that stopped it, and it stays in the record.

The pair runs **exactly once** per family. The baseline job depends on the rigor job and carries the same `skip_if`
(the family's `card.json`, which is written at the *end* of a fit — the dataset manifest exists from the start, so
skipping on it would skip a run that died mid-fit). So either the rigor job runs and the baseline job records "already
there", or the rigor job records the number that barred it and the baseline job runs. The runner re-reads the queue
file between jobs, so a catalogue that becomes admissible overnight (the wing reaching its tolerance) is picked up by
the process that is already running.

## The two programmes: forty more design spaces

`pinneapple_neural/lpm_families_programme.py` (twenty) and `lpm_families_advanced.py` (twenty) carry the catalogue past
the industrial five. Each is the same object as every family before it — a design space, a reference with its citation
and its assumptions, a field, a tolerance — and each answers with the model its question is answered with *before* a
solver:

- **P1, the first programme:** pipe flow (Colebrook), sand erosion (DNV-RP-O501), radial Darcy inflow, the billet's
  Bessel series, the furnace wall's series resistance, Jensen's wakes, the dipole's far field, TE10, the capacitor's
  Laplace problem, Euler-Bernoulli, Kirsch's hole, the logarithmic wind profile on a facade, the packaging spreading
  network, the cold aisle's energy balance, Janssen's silo, the mill's rotating charge, Manning's channel, the cardiac
  monodomain cable, Poiseuille with a stenosis, and the skin depth.
- **P2, the advanced one:** Euler's pump head, the axial stage's velocity triangles, the valve's compressible passage,
  Abramowicz's crash force, the dopant's erfc, Timoshenko's bimaterial strip, the single-particle battery model,
  condenser and evaporator coils, Rosenthal's moving source, Sims' roll pressure, the Stefan problem, classical laminate
  theory, Neuber into Basquin, Westergaard's crack tip, the hull section's panel solution, Airy waves on a pile, Stokes
  settling in a separator, the plug-flow reactor, and Krogh's cylinder.

Seven of the forty solve rather than evaluate — the capacitor's Laplace problem, the channel's gradually-varied profile,
the cardiac cable, the battery's spherical diffusion, the casting's enthalpy problem, the hull's panel solution and the
mill's nothing-to-solve pressure — and declare `implements="solver"`. The rest are closed forms.

Three rules from the first twenty carry over and are enforced by `tests/test_lpm_catalogue.py`, which builds every
family in the catalogue:

1. **the field must vary** — a target with no spread teaches a model nothing, and the test fails on it;
2. **`validate` must accept what the family draws** — a rejection function that says no to its own draws is a design
   space that will empty a dataset;
3. **the reference is checked against something outside the family** — Kirsch's factor of three, the skin depth's
   `exp(-z/δ)`, the plug-flow reactor's `1 - exp(-kt)`.

Where a family's field would have been dominated by a constant, the field is the **difference** instead: the pipe's
pressure drop, not its absolute pressure; the cold plate's rise, not its temperature; the aorta's stenosis loss, not
120 mmHg; the wake's deficit, not the free stream. The mean of a field is a number a model learns in one epoch, and a
campaign whose target is 95 % mean measures nothing.

## The space and multiphysics collections: eight subsystems and four couplings

Two more modules extend the catalogue past an industrial component and into a *vehicle* and into a *coupling*:

`pinneapple_neural/lpm_families_space.py` — **Space & Propulsion**, the subsystems of a launch vehicle, because the
whole rocket is not a design space and the parts are:

| family | question | reference |
|---|---|---|
| `pp_thermalshield` | how hot does the shield get through its thickness during entry? | Sutton-Graves stagnation flux into the semi-infinite solid (exact similarity solution, `ierfc`) |
| `pp_cryotank` | how much heat reaches the propellant through the insulation? | radial conduction through a spherical shell in series with external convection |
| `pp_spacethermal` | how hot does the radiator panel run from the equipment to the tip? | 1-D radiating fin, `ktwT'' = 2εσ(T⁴ − T_s⁴)w`, solved by secant linearisation |
| `pp_slosh` | how high does the propellant surface move, and at what frequency? | linear sloshing modes, `ω² = gk tanh(kh)`, `k = ε/R` with `J₁'(ε) = 0` |

`pinneapple_neural/lpm_families_multiphysics.py` — **Multiphysics**, where the second field exists *because of* the
first, and the gate is the coupling rather than either field:

| family | coupling | reference |
|---|---|---|
| `pp_cht` | convection + wall conduction | counterflow recuperator as a coupled 3N linear system (three temperature fields, axial wall conduction) |
| `pp_aeroelastic` | aerodynamics + elasticity | elliptic spanload on an Euler-Bernoulli beam with Saint-Venant torsion, and the divergence speed |
| `pp_poroelastic` | porous flow + deformation | Terzaghi's 1-D consolidation, exact Fourier series |
| `pp_thermalstress` | temperature + elasticity | Timoshenko-Goodier thermal stress in a fully restrained plate |

These eight are the ones that made the evidence hooks a property of the catalogue instead of a property of three
families: seven declare a conserved quantity, six an exact boundary value, six the residual of the equation the field
obeys, and twelve an engineering quantity. `tests/test_lpm_evidence.py` pins those counts, so a hook that quietly
degrades into `return field` fails a test before it reaches a report.

Two of them exist because the reference was wrong in a way the L2 could not see, and the gate did:

- `pp_cryotank` had the sign of the radial profile inverted, and the field came out at **−235 K** — finite, smooth,
  Laplace-residual perfect, physically impossible. The spherical shell heats *outwards*; the conservation gate
  (`Q = 4πk r² dT/dr` the same at every radius) and a monotonicity test now pin it.
- `pp_thermalshield` wrote the surface rise as `√(t/(πα))` where the solution says `√(αt/π)` — a factor of α. The field
  was right and the declared boundary was wrong, so the *boundary* gate failed at 8,4 × 10⁶ relative while the accuracy
  gate passed at zero. Two families, two gates, two bugs that a held-out L2 would have called a success.

The thermal shield also carries the honest limit of a semi-infinite reference: a passive solid cannot swallow
150 W/cm² for a minute without ablating, so `validate` rejects any design whose surface would pass 2500 K or whose
thermal front would reach the back face. The design space is what the model represents, not what looks impressive.

## The solver-backed families: when the reference is not a form

Every family above has a closed form on the other side: a series, an integral, an ODE this repository solves. That is
what makes them checkable — and it is also the limit of the claim, because a model fitted to a form learns the form.
`pinneapple_neural/lpm_families_solver.py` adds two families whose reference is the **solver**: OpenFOAM for the
channel, CalculiX for the contact. The field the model learns is what the solver returned, which is the same kind of
pipeline a surrogate for real work has to live on. `pinneapple_neural/lpm_real_reservoir.py` adds a third, and it is
the hardest of the three on purpose: its reference is a **campaign we ran** — eleven SPE10 Model 1 scenarios solved by
OPM Flow 2026.04, read back from the dataset the campaign wrote (see `PINNEAPPLE_LPM_RESERVOIR`).

| family | case | solver | what the field is |
|---|---|---|---|
| `pp_channelbump` | channel with a bump in it, Re 60–300 | OpenFOAM `simpleFoam`, five-block conforming mesh | `C_p` along the bump contour |
| `pp_contact2d` | block pressed onto a rigid base, face with a micro-metre out-of-parallelism | CalculiX `ccx`, `*CONTACT PAIR` with Coulomb friction | contact pressure along the interface |
| `pp_reservoir_opm` | a 100 × 1 × 20 slice of SPE10 Model 1, eleven injection scenarios over 5.4 years | OPM Flow 2026.04 (`simr-opm:2026.04`) | pressure (MPa) and the two saturations in 400 of the 2,000 cells |
| `pp_cavity_ghia` | lid-driven cavity, aspect ratio 0.7–1.4, Re 100–1000 | OpenFOAM `simpleFoam`, uniform 64-cell mesh, **verified against Ghia et al. (1982)** | `u` on the vertical centreline and `v` on the horizontal one |

The reservoir is the first family where **the geometry does not change**: the grid is the same in all eleven scenarios,
so the point cloud is identical for every design and the model learns the field from the operating point, the time and
three scalars summarising the permeability realisation. Two scenarios with the same three scalars have different
fields, and that difference is the floor of the family's error. It is in the catalogue because a real surrogate rarely
gets a case where the geometry carries all the information — and because the card should say so rather than let the
held-out number imply otherwise.

Three things change when the reference is a solver, and all three are in the card:

- **The reference has an error of its own, and it is measured.** `mesh_convergence` runs a second mesh and compares:
  0.018 on the contact pressure and 0.03–0.04 on the `C_p`. A held-out error below that is measuring the mesh, not the
  physics, so the number sits next to the held-out error rather than only in a log.
- **The field has to close by statics.** `equilibrium_error` integrates the contact pressure and compares it with the
  reaction the solver itself printed at the prescribed support: 1.9% on the worst accepted design. That check does not
  exist for a closed form — it is what replaces "the formula is right".
- **The cost is real.** 7 s per CFD field and 1 s per contact field, against 1–60 ms for the forms. The campaign
  queue carries it as `field_seconds`, so the estimate is honest, and the break-even in the report uses it.

The local `C_p` is worth a note: the first version used the absolute pressure, and mesh convergence stopped at 5% —
because the number being measured was the channel's pressure drop, not the bump. Subtracting a reference probe far
from the bump brought it to 3–4%. The contact case had three bugs of the same kind, each of which produced a finite,
plausible field:

- the wedge gap written as `height·width·tan(θ)` came out in millimetres for a 0.3° angle, so the block never touched
  and the solve went cutback after cutback. The gap is now the out-of-parallelism in µm, which is what a seat is
  actually specified with;
- the second parameter of `*FRICTION` is the stick slope, not a stress limit. At `1e12` the node was held by a rigid
  spring in `x` and the solve oscillated between two states with a 0.39 µm correction — never converging;
- `ccx` lists only the slave nodes that made contact, so anchoring the grid on the smallest node id inverted the field
  on the tilted seat (equilibrium error to 480%), and filling the missing end node with zero put a 48 MPa → 0 step at
  the edge. The interpolation is over the nodes that exist.

`validate` also refuses a seat that closes less than 60% of the interface: there the reference's own integral is off by
8%, and a reference that is wrong before the model is wrong is not a reference.

The first campaign of the contact family measured a fifth lesson, and it is about the **field**, not the solver. Held-out
came out at 0.343 with 8 of 60 bodies worse than predicting the mean, while the engineering metrics said the shape was
right (peak position off by 2.7%) and the magnitude was wrong (peak and mean pressure off by 131% and 155%). The
contact pressure scales with `E·δ/h`, so across a design space from 4 GPa to 200 GPa the raw target spans 0.02 to
1.5 MPa — and a squared error on MPa is dominated by the high-pressure designs: the low-pressure ones sit near zero in
the gradient and the model returns the mean for them. The field the model learns is now `p/(E·δ/h)`, dimensionless and
O(1) everywhere, which is the same reason the channel learns `C_p` and not `p`. The engineering metrics stay in MPa
(they multiply the ratio by the case's reference stress), and so does the integral that closes with the support
reaction. Nothing about the solver changed, and the same solver cases came from the cache: what changed is the field
the model is asked to learn. Measured, same recipe, same split, same seed:

| | pressure in MPa | `p/(E·δ/h)` |
|---|---|---|
| held-out | 0.343 | **0.183** |
| median per design | 0.334 | **0.090** |
| bodies worse than the mean (of 60) | 8 | **1** |
| error of the peak pressure | 131% | **10.4%** |
| error of the mean pressure | 155% | **17.2%** |

The family still does not reach its declared 0.06 — the aggregate is pulled by a tail (p90 0.38) — but half of the
bodies are already below it, and the engineering quantities now sit within the error of a screening calculation.

The tail has a name: the five worst held-out bodies all have `indentation/tilt < 1.2`, the seat that is only just
closed. There the field is a thin sliver whose edge moves with the load, and the model misses where the edge is. That
is a reason to look at the representation — the same lesson the depth study gives from the other side — and **not** a
reason to shrink the design space: `validate` already refuses the seats that close less than 60% of the interface
because the *reference* is off there, and these five have 33% open, which the mesh resolves in thirteen elements. The
model is what is not resolving it.

### What the next solver-backed families would be

The other 59 design spaces keep their closed form, and for most of them that is not a shortcut: Terzaghi's series and
the Timoshenko-Goodier profile *are* the solution of the PDE, and no solver would say anything different. The ones worth
promoting are the ones whose closed form is an approximation of the physics it names:

| family | what its form leaves out | solver |
|---|---|---|
| `pp_fin3d`, `pp_exchanger3d` | constant `h`, no radiation, no axial conduction in the tubes | OpenFOAM `buoyantSimpleFoam` / `chtMultiRegionFoam` |
| `pp_bracket3d`, `pp_plate`, `pp_cantilever` | linear 2-D or coarse-tet elasticity on one load case | CalculiX `ccx` (`*STATIC`) |
| `pp_nozzle`, `pp_nozzle3d` | quasi-1-D: no boundary layer, no shock train | OpenFOAM `rhoCentralFoam` |
| `pp_welding`, `pp_hotrolling`, `pp_casting` | moving source and phase change only as an analytic factor | `ccx` thermal + `OpenFOAM` for the flow |
| `pp_airfoil`, `pp_wing3d` | potential flow, no separation at all | OpenFOAM `simpleFoam`/`pimpleFoam` at the declared Re |

Each of them is a day of deck work plus the per-design cost this section just measured (seconds, not milliseconds), so
the order in the table is the order of what the closed form leaves out, not what is easiest to write.

## The gate every design passes before it is written

A field is only a reference if the geometry that produced it is a body. `pinneapple_neural/lpm_stages/validity.py` is
that check, and the dataset stage runs it on **every** design — not on a sample, not on the first one of each body —
before anything reaches the disk. Three layers, in the order the problem would appear:

| layer | what it looks at | what refuses the design |
|---|---|---|
| the cloud | the surface points and normals every family returns | a non-finite value, a wrong shape, a cloud collapsed to a single point, and an extent that is not a plausible fraction of the declared `characteristic_length_m` (a unit error) |
| the mesh | `geometry_mesh`, for the families that write their body | a zero-area triangle, a non-manifold edge, a face index that points at a vertex that does not exist |
| the solver's mesh | `mesh_quality`, for the families whose reference meshes the body | OpenFOAM `checkMesh` not saying "Mesh OK", a CalculiX CPE4 with a non-positive signed area, an element with sides past 50:1 |

Two severities, and the difference is the design of the gate. A **reason** refuses the design and lands in the
manifest's `failed` with the gate that refused it (`geometry`, `solver` or `reference`). A **note** does not refuse
anything and is written beside the design in `gate_notes`: a polar grid's repeated point at its axis, a family whose
field lives on a line and therefore declares `dim = 2` with one flat axis (seventeen of them do), a family with zero
normals because it has no surface, an open patch instead of a closed solid (six of the catalogue's meshes are patches),
and the two that a **welded assembly** produces by construction — faces that land exactly on top of each other
(`pp_fin3d` welds eight fins onto a base: 564 intersecting pairs, 508 of them coincident) and a face wound inside out
(`pp_bracket3d`, 36 edges). Banning a family over a property it declares in every design would close the catalogue
instead of improving it — and hiding the measurement would be worse than the defect.

The gate found one on its first run: `pp_antenna`'s sphere of directions had 32 zero-area triangles after the pole rows
were welded, which left it with 34 non-manifold edges and 33 shells instead of a closed sphere. `lpm_meshes.weld` now
drops a triangle that collapses in the weld, and the sphere is watertight again. The manifest records the verdict:
`design_gate` names the schema, `n_rejected_by_geometry` counts the refusals, and each design carries its own
`design_gate` metrics (aspect, extent over length, rank, spacing, and the mesh counts when there is a mesh).

A campaign that began before the gate existed keeps datasets without a verdict. `python -m benchmarks.lpm_audit --out
<dir>` walks each `manifest.json`, asks the family for the geometry again and writes `gate_audit.json` beside it —
reusing the same gate, without re-solving any field.

## The three routes: calculator, solver, surrogate

A design space answers a customer's case in one of three ways, and they are not the same product:

| route | what it does | when it is the right answer | cost per design |
|---|---|---|---|
| `calculator` | evaluates the family's reference **now**, for the design the customer describes | the field fits in a formula — there is no model to fit and no solver to wait for | instant |
| `solver` | runs OpenFOAM, CalculiX or OPM Flow on that one case | there is no formula, and the customer needs the real flow | seconds to hours |
| `surrogate` | queries the model trained over the whole design space | the customer wants to explore thousands of variants in seconds | milliseconds |

The rule that decides which of them exists is in `pinneapple_neural/lpm_fidelity.py`: **a field that fits in a formula
is not a surrogate use case** — a model fitted to a formula reproduces a formula. Today 7 of the 69 families have their
field from a solver (three run here, three read a published campaign, one is the outside validation corpus), 34 are the
real problem collapsed into 1-D/network/strip theory, 10 are the exact closed form of a complete PDE, 9 are
correlations and 9 are a PDE solved in-process on a reduced model.

`python -m pinneapple_neural.lpm_routes` prints, family by family, which routes exist, which are `planned` (with the
backend that would make them real and why they are not) and what each costs.

### Running a reference directly, with no model in the middle

`pinneapple_neural/lpm_direct.py` is the other pipeline: one design in, the reference's own field out — a formula when
the family has one, a solver run when it has one. Same interface for both, because the caller should not have to know.

```bash
python -m pinneapple_neural.lpm_direct --list                       # what answers today
python -m pinneapple_neural.lpm_direct --family pp_plate \
    --design '{"hole_mm": 8, "plate_width_mm": 200, "thickness_mm": 4}' --operating '{"tension_mpa": 100}'
python -m pinneapple_neural.lpm_direct --family pp_cavity_ghia \
    --design '{"aspect": 1.0}' --operating '{"reynolds": 400}' --out /tmp/cavity   # runs OpenFOAM
```

The result carries `route`, `backend`, the measured `seconds`, the engineering numbers, the field's summary and the
reference's own assumptions and licence — so a report can say which of the three produced the number. A design outside
the reference's range is refused with the family's own reason, and a case above the budget is refused **before** it
runs, with the command that would run it.

## Limits

- The five references are screening models: potential flow has no boundary layer, quasi-1-D flow has no shocks or
  separation, fin theory is 1-D, the exchanger holds UA constant with fixed water properties, and the bracket is
  linear 2-D elasticity. Each family lists its own assumptions.
- The models are only as good as their data. A design space of a few dozen bodies is a smoke test; the held-out error
  falls with the number of bodies, which is what generating the full datasets is for.
- Six families have a solver on the other side (`pp_channelbump`, `pp_cavity_ghia`, `pp_contact2d`, `pp_airfoil_rans`,
  `pp_car`, `pp_reservoir_opm`), plus the outside corpus `pp_shift_wing`; the rest do not, and for those nothing here
  validates a model against a solver run or a test. That is an independent review, and the card's
  `trust.not_measured` says so. `pinneapple_neural.lpm_fidelity` names, for each of them, what would make it a real
  solution and what that costs.

## Train an LPM on your own physical problem

The same pipeline can now learn a caller-defined design space without adding a registered family.
The portable problem contract records the coordinate dimension, parameter bounds, named field units,
field scales, characteristic length, reference source/licence, and the target tolerance. Inference
and refitting require no original simulator code. A case supplies surface points and outward unit
normals in metres, queries in metres (surface or distinct points), and field targets in the declared
physical units. The library normalises those internally. All geometry parameters and operating
parameters condition the model; explicitly represent any additional physical input that changes the field.

### Example: manufactured temperature field on circular domains

This is a deliberately inexpensive synthetic example, **not a validated heat-transfer solver**.
Replace `simulate` with a callback that builds and meshes your geometry, calls your numerical solver,
checks its convergence, and extracts the requested field.

```python
import numpy as np
import pinneapple as pp

problem = pp.lpm.problem(
    "custom_thermal", dim=2, fields={"temperature": "K"},
    geometry_params={"radius": (0.5, 1.5)},
    operating_params={"heater_temperature": (290., 350.)},
    characteristic_length_m=1.0, field_scale=(300.,), tolerance=0.05,
    reference={"name": "Manufactured linear field", "implements": "analytic",
               "provenance": "Example T(x,y)=heater_temperature+x", "licence": "Apache-2.0"},
)

def simulate(spec):
    angles = np.linspace(0, 2*np.pi, 32, endpoint=False)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    points = spec.geometry["radius"] * normals
    query = points[::2] * 0.5
    target = (spec.operating["heater_temperature"] + query[:, 0])[:, None]
    return pp.lpm.case(spec, points=points, normals=normals, query=query, target=target)

result = pp.lpm.fit(problem, simulate=simulate, architecture="smart", out_dir="runs/custom",
                    n_geometries=40, conditions_per_geometry=3, epochs=100,
                    holdout_fraction=0.25, locked_fraction=0.5)
print(result["gates"], pp.lpm.card("runs/custom")["trust"])
```

`simulate(spec)` receives the requested geometry, operating conditions, and geometry group ID;
return the same spec and the resulting arrays. A raw callback owns its solver execution; alternatively use
the native adapter below to automate the geometry/mesh/solver/extraction stages.
DoMINO and GeoTransolver require `query=points` in this integration (same order and shape);
MLP, attention and SMART accept the independent query points above.

### Generate CFD/thermal fields automatically with the solver adapter

Issue #3648 starts with an external OpenFOAM adapter. Discover the two initial templates via
`pp.lpm.solver_templates()` and neural GPU availability via `pp.lpm.devices()`.
The high-level API does not infer physics from parameter names. Specify the physical contract,
then choose a matching template (or a custom `CaseDefinition` factory).

```python
import pinneapple as pp

problem = pp.lpm.problem(
    "thermal_slab", dim=2, fields={"T": "K"},
    geometry_params={"width_m": (0.6, 1.2), "height_m": (0.3, 0.6)},
    operating_params={"cold_temperature_k": (290., 310.),
                      "hot_temperature_k": (360., 400.)},
    field_scale=(400.,), characteristic_length_m=1.,
    reference={"name": "OpenFOAM laplacianFoam", "implements": "solver",
               "provenance": "local steady conduction simulations", "licence": "user-generated"},
)
simulate = pp.lpm.solver_adapter(
    "openfoam", problem=problem, template="thermal_slab",
    material="steel", mesh_size_m=0.05, query="volume",
    work_dir="runs/slab-cases", device="cpu",
    foam_bashrc="/path/to/OpenFOAM/etc/bashrc",  # or omit to use FOAM_INST/discovery
)
print(simulate.preflight())
pp.lpm.generate_dataset(problem, "runs/slab-data", simulate=simulate,
                        n_geometries=32, conditions_per_geometry=3, cache_local=False)
pp.lpm.fit(dataset="runs/slab-data", architecture="smart",
           out_dir="runs/slab-model", epochs=100, device="auto")
```

The adapter writes an isolated case for each sampled design, calls `checkMesh`, then the solver.
It screens residuals: the final linear residual for direct steady conduction and the final outer
iteration's initial residuals for steady flow (including turbulence equations when specified).
It requires a nonzero final written time matching the screened iteration. Volume queries use
OpenFOAM's `postProcess -func writeCellCentres -latestTime` (the solver's cell centres, not
vertex-average approximations). Surface points are non-empty boundary face centres and outward
normals, with front/back empty patches excluded in 2-D. The targets follow the declared field
order and use physical units. Surface queries read boundary values, rejecting absent/unsupported
values instead of guessing them; `query="surface"` is required for the current PhysicsNeMo
DoMINO/GeoTransolver integrations. Flow channels are `Ux`, `Uy`, `Uz` in m/s and `p` in m²/s²
(kinematic pressure, **not Pa**). The `channel_flow` template uses velocity at x_min, pressure
at x_max and no-slip walls; select `material="water"` and suitable mesh and flow conditions.
The 3-D templates require `depth_m` in addition to width and height.

For other shapes or boundary conditions, supply `build_case(spec)` returning a
`pinneapple_neural.lpm_case.case.CaseDefinition`, rather than the template. The factory is only
responsible for physical inputs (geometry, materials, named surfaces, BCs and mesh policy).
The same adapter handles the mesh, solver and extraction, with `solver="laplacianFoam"` or
`solver="simpleFoam"`. Reuse `lpm_case.cad.case_from_geometry`, structured mesh or Gmsh
meshing, and imported CAD support; see [case pipeline](lpm_case_pipeline.md).
Other solvers and transient/multiregion cases remain outside this first bridge.

#### GPU simulation and training are independent

Use an installed OpenCFD OpenFOAM **v2606 or later compiled for GPU** (v2612 incorporates the
offloading work into its main release). Follow the vendor build instructions for the target
hardware and architecture. The GPU path selects the recommended GAMG/twoStageGaussSeidel
linear solvers rather than serial DIC/GaussSeidel. It is not a command-line GPU switch.
Sources: [v2606 infrastructure](https://www.openfoam.com/news/main-news/openfoam-v2606/infrastructure),
[v2612 infrastructure](https://www.openfoam.com/news/main-news/openfoam-v2612/infrastructure).

```python
simulate = pp.lpm.solver_adapter(
    "openfoam", problem=problem, template="thermal_slab",
    material="steel", mesh_size_m=0.05, query="volume",
    work_dir="runs/slab-gpu-cases",
    device="gpu", gpu_vendor="nvidia", gpu_build=True,
    foam_bashrc="/path/to/gpu-build/etc/bashrc",
)
print(simulate.preflight())
pp.lpm.fit(problem, simulate=simulate, architecture="smart",
           out_dir="runs/slab-gpu-model", n_geometries=32,
           conditions_per_geometry=3, epochs=100, device="cuda")
```

The GPU adapter checks the declared build version, solver commands and visible hardware
(`nvidia-smi -L` or `rocminfo` for AMD). `gpu_build=True` is the operator's attestation, not
proof of offload. No GPU utilization, CPU/GPU numerical parity, or speedup is claimed; profile
the selected binary and compare against CPU/reference fields before using results commercially.
GPU execution is experimental; this runner is single-partition only. For PyTorch, `device="auto"`
prefers available CUDA, then MPS for supported native backbones, then CPU. An explicitly requested
unavailable CUDA device fails before dataset generation; CUDA training works independently of
which OpenFOAM build produced the dataset.

Each accepted sample records solver/version, requested compute policy, mesh/case IDs,
mesh verdict, residual screen, log SHA-256 and case directory in the dataset manifest.
The case directory retains inputs, raw fields, logs and `adapter_report.json`, including failures.
Numerical residuals are **not** PDE verification, conservation, mesh independence, or production
approval; run VeriPhysics and independent references for those. At this stage all selected query
points are retained; use appropriately sized meshes and monitor memory. Automatic retry/resume,
solver plugins, multi-GPU scaling and generalized CAD/BC templates remain roadmap work.
The optional hardware test runs with `PINNEAPPLE_OPENFOAM_GPU_BASHRC` and optional
`PINNEAPPLE_OPENFOAM_GPU_VENDOR=amd`; the normal unit tests mock external commands.

### Import an existing dataset or connect an external solver

When your CFD, FEA, experimental, or other data are already available, assemble cases with
`pp.lpm.case(geometry_id=..., geometry={...}, operating={...}, points=..., normals=..., query=..., target=...)`.
Every case of a physical body must have the **same integer geometry ID**, including remeshed versions.
Pass an iterable of those cases and fit multiple candidates without regenerating the fields:

```python
# cases is an iterable of pp.lpm.case objects prepared from your own data
pp.lpm.generate_dataset(problem, "runs/custom-data", cases=cases)
pp.lpm.fit(dataset="runs/custom-data", architecture="attention", out_dir="runs/custom-attention")
pp.lpm.benchmark("runs/custom-data", architectures=["attention", "smart"],
                 out_dir="runs/custom-comparison", seed=0)
```

To predict, create a case with the new geometry, operating parameters, surface, normals and queries;
leave `target` out, then call `pp.lpm.predict("runs/custom", case=new_case)`. Predictions return physical
units, ensemble spread (not calibrated uncertainty), OOD and the original research trust card.
For custom imports, malformed values or failed simulations abort dataset creation rather than silently
substituting data. Native cloud gates, per-case SHA-256 verification on reload, and geometry-disjoint
splits are provided; identical represented point clouds cannot be assigned conflicting IDs. The data
owner must still group geometries represented by different meshes and check independent solver/experiment
provenance. The held-out card includes relative L2 per field; the pooled physical-unit L2 mixes unlike
units when fields differ, so inspect each field separately. A schema v1 problem is metadata, not executable code.

### Extending the contract

A specialist can subclass `pinneapple_neural.lpm_pipeline.CustomProblem` to implement the native
`field_integral`, `field_boundaries`, `field_residual` and `engineering_metrics` hooks (physical-unit
points and values). Pass the instantiated subclass to `fit`, or `problem=instance` alongside an existing
custom dataset; it must match the stored contract exactly. Only metadata is saved, so a later fit without
that instance cannot perform those domain-specific checks. Undeclared checks report **not run**, not pass;
the model card remains research evidence rather than certification. Independent OOD probes are not
fabricated for a custom problem. Future adapters can map `PhysicsDataBundle`, CAD/mesh and solver outputs
into this contract, add time/state inputs and boundary-condition fields, and support volume-based external
operators, dataset streaming and distributed pretraining. They are not automatic features of this first contract.
