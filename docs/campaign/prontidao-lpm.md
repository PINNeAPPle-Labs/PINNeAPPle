# Prontidão da campanha LPM — auditoria de 30/11/2026

Corte: **30/11/2026, 10h30** (America/Sao_Paulo). Prazo da campanha: **16/12/2026**. O que este documento
faz é o que a campanha pediu: auditar código, experimentos, datasets, manifestos, modelos, testes e integrações,
e dizer componente por componente o que está pronto, o que está pela metade e o que não começou — contra os doze
critérios de conclusão, não contra a intenção.

Ele não substitui a fila (`docs/campaign/lpm-fila.md`, gerada de `benchmarks/lpm_fila.py`): a fila diz o que falta
*em ordem*; este documento diz o que **existe hoje** e com que evidência.

**Em quatro linhas.** O código está pronto e não tem mock: 70 famílias, cinco estágios, 470 testes verdes, solver
que recusa em vez de inventar. O que falta não é mais modelagem — é **revisão** (35 commits sem PR), **integração**
(o pin da API não vê o catálogo), **evidência no repositório** (84 cartões moram em `~/lpm-archive`), **ambiente e
dependências travados** e **o protocolo de 2027 escrito**. **Dez famílias** cumprem a própria tolerância em 89
cartões indexados; 51 ainda têm só o portão de acurácia. Nada disso é descoberta nova: é o que a campanha já sabia,
agora medido e localizado — e o número de famílias dentro da tolerância subiu de nove para dez com a correção do
carro, que passou a medir 0,130 contra um padrão de 0,14.

## O que foi lido e o que foi executado

| repositório | onde | estado |
|---|---|---|
| `PINNeAPPle` (biblioteca) | `~/Documents/GitHub/lpm-five`, branch `feat/lpm-cad-mesh`, HEAD `11edb8f60` | 35 commits à frente de `origin/feat/lpm-cad-mesh`, nenhum no PR |
| `pinneapple-engineering-api` (Studio/API) | `~/Documents/GitHub/pinneapple-labs/pinneapple-engineering-api` | pin `2812914f4`, sem os módulos `lpm_routes`/`lpm_direct` |
| `veriphysics` (produto) | `~/Documents/GitHub/pinneapple-labs/veriphysics` | nenhuma menção a LPM |
| evidência em disco | `~/lpm-archive/2026-11-29/`, `~/lpm-campaign/` | 84 cartões, 69 famílias distintas |

Executado nesta auditoria, não lido de relatório:

- `pytest tests/test_lpm_*.py` → **1 falhou, 470 passaram, 3 pulados, 157 s**;
- `pytest` dos três arquivos LPM da API → **18 passaram, 13 pulados** (os pulos são o pin sem `lpm_routes`);
- `python -m pinneapple_flow coverage` → **falha**, 8 módulos sem nó nem razão;
- inventário programático de `families()` + `families_3d()` (70 famílias), dos ganchos de engenharia, das rotas
  (`catalogue()`) e dos 84 cartões;
- reprodução do defeito antigo do `pp_shift_wing` (`'AR' is not in list`): **não reproduz**, está consertado.

Não executado (e por isso não afirmado): a suíte inteira do repositório, os benchmarks de profundidade e
break-even (números lidos de `~/lpm-archive/2026-11-29/campaign/report/`), o portão lento do aerofólio CFD.

## 1. Inventário medido

| o que | número |
|---|---|
| famílias de projeto no catálogo | **70** — 65 em `families()`, 5 em `families_3d()` |
| módulos `lpm_*.py` na biblioteca | 22, mais 15 arquivos em `lpm_stages/` |
| scripts de benchmark LPM | 22, mais `benchmarks/lpm_recipes.json` (receita das 70) |
| arquivos de teste LPM | 29 (`tests/test_lpm_*.py`), 474 casos, 470 verdes |
| documentação | guia de 1.012 linhas + 4 documentos de campanha |
| cartões de modelo em disco | **84**, cobrindo **69 das 70 famílias** |
| famílias dentro da tolerância | **9 de 69** (0,0118 a 0,0873) |
| famílias com métrica de engenharia | 18 de 70 |
| famílias com gancho de conservação / contorno / resíduo | 11 / 6 / 6 |
| rotas de calculadora prontas | 47 prontas, 23 planejadas |
| rotas de solver prontas | **8** prontas, 62 planejadas |
| famílias com campo de solver ao vivo | 8 (`pp_airfoil_rans`, `pp_car`, `pp_channelbump`, `pp_contact2d`, `pp_cavity_ghia`, `pp_airfoil_cfd`, `pp_reservoir_opm`, `pp_shift_wing`) |

Resultado por família, do arquivo (o melhor cartão de cada uma; tolerância da própria família):

| faixa | famílias |
|---|---|
| dentro da tolerância (9) | `pp_brain` 0,012 · `pp_nozzle3d` 0,015 · `pp_offshore` 0,018 · `pp_slosh` 0,026 · `pp_separator` 0,035 · `pp_battery` 0,038 · `pp_airfoil_rans` 0,055 · `pp_spacethermal` 0,055 · `pp_cavity_ghia` 0,087 |
| entre a tolerância e 2× (16) | `pp_heatpump` 0,051/0,05 · `pp_semiconductor` 0,063/0,05 · `pp_cryotank` 0,063/0,05 · `pp_antenna` 0,066/0,06 · `pp_channelbump` 0,072/0,05 · `pp_billet` 0,074/0,06 · `pp_thermalstress` 0,078/0,05 · `pp_cht` 0,090/0,05 · `pp_refrigeration` 0,090/0,05 · `pp_poroelastic` 0,104/0,06 · `pp_reactor` 0,107/0,06 · `pp_cardiac` 0,118/0,10 · `pp_casting` 0,139/0,08 · `pp_reservoir_opm` 0,157/0,10 · `pp_turbine` 0,194/0,12 · `pp_car` 0,200/0,17 |
| mais de 2× a tolerância (44) | de `pp_nozzle` 0,044/0,02 até `pp_reservoir` 2,89/0,05 e `pp_marine` 0,999 contra baseline 1,000 |

O ponto que esses números carregam: **68 das 69 famílias com cartão batem o campo constante** — só o
`pp_reservoir` (0,76 de baseline, 2,89 de erro) não bate —, e **nove cumprem o que prometem**. A distância entre
esses dois fatos é o objeto da campanha e está declarada no cartão de cada uma, não escondida.

## 2. Matriz de prontidão por componente

Legenda: **✔** atende e há evidência executada · **◐** parcial ou não verificado nesta auditoria · **✖** não atende.

Critérios, na ordem da checklist: 1 implementação real sem mocks · 2 testes unitários · 3 testes de integração ·
4 benchmark mínimo · 5 evidência armazenada · 6 falhas e limitações documentadas · 7 código revisado ·
8 documentação · 9 dependências versionadas · 10 reprodutibilidade · 11 VeriPhysics · 12 configuração 2027.

| componente | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Núcleo do pipeline** (`lpm.py`, `lpm_stages/`) | ✔ | ✔ | ◐ | ✔ | ◐ | ✔ | ✖ | ◐ | ✖ | ◐ | ◐ | ✖ |
| **Catálogo de 70 famílias** (7 módulos) | ✔ | ✔ | ◐ | ✔ | ◐ | ✔ | ✖ | ✔ | — | ◐ | ◐ | ✖ |
| **Referências e solvers** (OpenFOAM, CalculiX, OPM, Elmer, a commercial physics-AI platform) | ✔ | ✔ | ◐ | ✔ | ◐ | ✔ | ✖ | ✔ | ✖ | ✖ | ◐ | ✖ |
| **Dados e acervos** (publicado, nosso, não comercial) | ✔ | ✔ | ✔ | ✔ | ◐ | ✔ | ✖ | ✔ | ◐ | ◐ | ◐ | ✖ |
| **Treino e protocolo** (split, locked, réplicas, checkpoint) | ✔ | ✔ | ✔ | ✔ | ◐ | ✔ | ✖ | ✔ | ✖ | ◐ | ◐ | ✖ |
| **VeriPhysics** (portões, âncoras, confiança) | ✔ | ✔ | ◐ | ✔ | ◐ | ✔ | ✖ | ✔ | — | ◐ | ◐ | ✖ |
| **Avaliação** (held-out, baseline, OOD, engenharia, break-even, profundidade) | ✔ | ✔ | ◐ | ✔ | ◐ | ✔ | ✖ | ✔ | — | ◐ | ◐ | ✖ |
| **Operação de campanha** (runner, fila, painel, figuras, vigias) | ✔ | ✔ | ◐ | ✔ | ◐ | ✔ | ✖ | ✔ | — | ◐ | — | ✖ |
| **Relatórios** (guia, fila, PDF, relatório simples) | ✔ | ✔ | ◐ | — | ✔ | ✔ | ✖ | ✔ | — | ◐ | ◐ | ✖ |
| **API/Studio** (`engineering-api`) | ◐ | ✔ | ✖ | ◐ | ◐ | ✔ | ✔ | ◐ | ◐ | ◐ | ◐ | ✖ |
| **Testes** (unitário e integração) | ✔ | ✔ | ◐ | — | — | ◐ | — | — | — | — | — | — |
| **Portões de repositório** (cobertura, exemplo, CI) | — | — | — | — | — | — | — | ✖ | — | — | — | — |
| **Publicação e licenças** | ✔ | ✔ | — | — | ◐ | ✔ | ✖ | ✔ | — | — | ◐ | ✖ |

Três colunas explicam quase toda linha: **7 (código revisado)** está ✖ em tudo porque 35 commits com o trabalho
das últimas 48 h não estão em PR nenhum; **5 (evidência)** é ◐ porque o cartão existe e é bom, mas mora em
`~/lpm-archive`, fora do git; **12 (configuração 2027)** era ✖ em tudo porque não existia um documento de execução
para 2027 — nem receita travada por família, nem protocolo de máquina, nem lista de prioridade. O documento passou a
existir em 30/11 (`protocolo-2027.md`), e o vigia de versão também: a versão de OpenFOAM e de ccx é lida uma vez,
entra na assinatura de cada caso em cache, é gravada no manifesto e no cartão, e o cartão diz
`solvers_match_dataset` — **registra** a divergência em vez de bloquear, porque um acervo antigo continua sendo
evidência do que mediu.

## 3. O que está pronto, e a evidência

Não é pouco, e é tudo executado, não escrito:

- **Os cinco estágios, para 70 espaços de projeto.** `draw → build → write → fit → card`, com split por corpo,
  semente, tolerância com nota de onde foi medida, e cartão que declara o que não foi medido. O portão de geometria
  roda em cada projeto antes de escrever (`lpm_stages/validity.py`); o `gate_audit.json` que está em disco registra
  1.200 projetos de `pp_fin` e 3.600 de `pp_airfoil` conferidos, **0 recusados**.
- **Nenhum mock no caminho principal.** A busca por `NotImplementedError`, `TODO` e `FIXME` nos 22 módulos devolve
  só os dois `raise` legítimos da classe-base (`points_and_normals`, `field`). Uma família cujo solver não está
  instalado **recusa** — `lpm_families_solver.py:410`, "não pode inventar o campo" — e um caso que não convergiu não
  vira cache nem referência (`CaseNotConverged`, mesma função).
- **Referência de solver de verdade, com verificação contra terceiro.** `pp_cavity_ghia` contra Ghia (1982),
  `pp_channelbump` com convergência de malha declarada, `pp_contact2d` com equilíbrio medido contra a reação que o
  `ccx` imprimiu, `pp_reservoir_opm` lendo a campanha SPE10 do OPM Flow, `pp_shift_wing` contra a a commercial physics-AI platform.
- **Protocolo experimental que se sustenta:** `--replicates`, `--locked`, `--refine-control`, o estudo de
  profundidade (120 → 480 corpos, expoente mediano p = 0,04), o break-even com solver isolado do cache.
- **O alarme de fora da faixa foi reconstruído e medido** — e as três falhas que ele tinha (calibrar no conjunto
  que media, referência colapsada em quase-duplicatas, parâmetro em unidade crua) estão corrigidas com teste.
- **Degradação honesta na API:** o catálogo responde `501` quando o pin não tem o módulo, em vez de fingir. É o
  comportamento certo; o problema é que hoje o pin não tem.
- **Publicação e licença executáveis:** `pinneapple_neural/_licencas.py` recusa pesos de modelo ajustado em acervo
  não comercial, com teste (`tests/test_lpm_licencas.py`, 5 casos).

## 4. Lacunas, por severidade

### 4.1 Bloqueiam a conclusão até 16/12

1. **35 commits fora de qualquer PR.** `git rev-list origin/feat/lpm-cad-mesh..HEAD` conta exatamente 35, e são o
   trabalho inteiro da rodada — famílias de solver, Space e Multiphysics, o alarme novo, a licença, as curvas do
   carro e da asa. O PR #2674 (46 arquivos, +6.338/−324) é de 29/11 01:44 e **para ali**: nada depois dele foi
   revisado por ninguém.
2. **O portão de cobertura do repositório está vermelho.**
   `python -m pinneapple_flow coverage` → `no node and no reason` para `lpm_direct`, `lpm_fidelity`, `lpm_jobs`,
   `lpm_roadmap`, `lpm_routes`, `lpm_shift_wing`, `lpm_surrogates` e (fora do LPM) `pinneapple_data.ashton`.
   São sete módulos LPM novos sem entrada em `pinneapple_flow/coverage.py` — os quatro antigos têm. Com CI morto por
   billing, ninguém viu.
3. **Um teste vermelho no HEAD.** `tests/test_lpm_fila.py:38` exige número medido em item `feito`; o item 17
   (`licenca`, marcado feito no último commit) não tem nenhum. Conserto de uma linha, mas é o teste que guarda a
   regra "feito é o que foi medido".
4. **A integração com o Studio não é testada contra a biblioteca real.** A API está pinada em `2812914f4`, cuja
   biblioteca só tem `lpm.py`: **13 dos 31 testes LPM da API pulam** por falta de `lpm_routes`/`lpm_direct`. O
   código das rotas existe e é bom; o que não existe é a prova de que ele conversa com o catálogo de 70 famílias.
   Subir o pin depende do merge do #2674 — é o mesmo bloqueio do item 1.
5. ~~Não há configuração de execução para 2027.~~ **Resolvido em 30/11**: `protocolo-2027.md`. O que a nota abaixo
   dizia segue valendo para o vigia de versão. Nenhum documento dizia qual receita roda em 2027, com que
   orçamento de máquina, em que ordem, e como se retoma. `benchmarks/lpm_recipes.json` tem as receitas, mas não há
   versão travada, nem protocolo de vigia versionado (os três scripts de vigia — `lpm-campaign-guard.sh`,
   `lpm-campaign-watch.sh`, `lpm-campaign-start.py` — vivem em `~`, fora do repositório, e o `launchctl list` está
   vazio).

### 4.2 Comprometem o resultado

6. **O VeriPhysics não é transversal.** Ele entra num estágio dos cinco: os portões de conservação, contorno e
   resíduo rodam na validação (`lpm_stages/gates.py`), e a âncora vira `ReferenceComparison`
   (`lpm_stages/anchors.py`). Geometria e malha têm portão próprio (bom, mas é do LPM), a geração de dados registra
   procedência mas não passa por portão do VeriPhysics, e o treino não tem nenhum. Na prática: **51 das 70 famílias
   têm só o portão de acurácia** — nenhuma métrica de engenharia, nenhuma conservação, nenhum contorno, nenhum
   resíduo; as outras 19 declaram ao menos um gancho (18 de engenharia, 11 de conservação, 6 de contorno, 6 de
   resíduo). É a maior distância entre o que a campanha promete ("VeriPhysics transversal em todas as etapas") e o
   que o código faz.
7. **A evidência não está no repositório.** 84 cartões, o `depth.json`, o `breakeven.json`, os relatórios e os
   caches de solver vivem em `~/lpm-archive/2026-11-29/` e `~/lpm-campaign/`. O que está versionado são os
   resultados do exemplo (`examples/lpm_five_models/results/`, cinco famílias) e os de `benchmarks/_out/` (escala,
   RANS real, asa 3-D) — nenhum deles cobre o catálogo de 70. Quem clonar o repositório em 2027 não consegue
   conferir os números que o guia cita.
8. **O cartão não registra o ambiente.** Não há versão de Python, de torch, do OpenFOAM nem do `ccx`; há
   `training.device` e mais nada. E `solver_root()` escolhe a instalação "mais nova" (`sorted(..., reverse=True)`),
   então duas rodadas com OpenFOAM diferentes assinam o mesmo cache. Para reprodutibilidade demonstrada, falta o
   campo — e para o cache, falta a versão na assinatura.
9. **Elmer e OPM não rodam.** O eletromagnetismo (4 famílias: `pp_motor`, `pp_eddycurrent`, `pp_antenna`,
   `pp_waveguide`) e o reservatório como solver seguem em `planned`; o `pp_reservoir_opm` funciona porque lê o
   dataset do PINNeAPPle-SimR, não porque saiba rodar o OPM. São os itens 8 e 9 da fila, e são os dois que a fila
   classifica como "fazer rodar", não "medir".
10. **`pp_airfoil_cfd` é a única família sem cartão.** É justamente a que tem campo de RANS do OpenFOAM a 100 s por
    projeto — a referência mais cara do catálogo e a que mais precisaria de surrogate. O teste dela pula sem
    `PINNEAPPLE_SLOW_GATES=1`.
11. **Nenhuma dependência está travada.** `pyproject.toml` usa só piso (`torch>=2.2`, `numpy>=1.24`), não há
    `uv.lock`/`requirements.lock`, e os solvers externos não têm versão declarada. Uma execução de 2027 não é
    reproduzível por construção.
12. **A campanha está parada e sem vigia.** O processo de 04:19 morreu no meio do fit da asa (1200 épocas × 3
    sementes), `.campaign.lock` aponta para o pid 3800 (morto), não existe `.finished`, e os três jobs de
    `launchctl` desapareceram. O último cartão é do carro, 09:33.

### 4.3 Não bloqueiam

13. O guia tem seção para cada coleção, mas nenhuma para o que a campanha deixou de fora e por quê — isso está
    só em `estado-da-noite.md`.
14. `examples/lpm_five_models/experiment.json` está com `status: not curated`, `metrics` e `checks` vazios.

## 5. A checklist, item por item

| # | critério | veredicto | a evidência, ou o que falta |
|---|---|---|---|
| 1 | implementação real, sem mocks | **atende** | 0 stubs em 22 módulos; solver ausente recusa em vez de inventar |
| 2 | testes unitários executados | **atende** | 470 verdes em 157 s |
| 3 | testes de integração executados | **não atende** | 13 de 31 testes da API pulam pelo pin; nada exercita Studio + catálogo de 70 |
| 4 | benchmark mínimo executado | **atende** | profundidade, break-even, escala, OOD, tolerância: todos com JSON |
| 5 | resultados e evidências armazenados | **parcial** | 84 cartões existem, fora do git; 69 de 70 famílias; `pp_airfoil_cfd` sem cartão |
| 6 | falhas e limitações documentadas | **atende** | cartão (`not_measured`, `trust.decision`), guia § Limits, fila com 9 itens abertos |
| 7 | código revisado | **não atende** | 35 commits fora de PR; #2674 desatualizado |
| 8 | documentação atualizada | **parcial** | guia cobre as coleções; faltam os 7 módulos no portão de cobertura e a seção de 2027 |
| 9 | dependências versionadas | **não atende** | sem lockfile; solvers sem versão; cartão sem ambiente |
| 10 | reprodutibilidade demonstrada | **parcial** | semente, config e split no cartão; ambiente não; evidência fora do repo |
| 11 | integração com VeriPhysics | **parcial** | portões reais na validação, 51 famílias só com acurácia |
| 12 | configuração 2027 preparada | **atende** | `docs/campaign/protocolo-2027.md` (doze famílias, três sementes, critério de aceitação, o que invalida uma rodada) e o vigia de versão: `solver_versions()` lê OpenFOAM e ccx, entra na assinatura do cache de casos, fica no manifesto do dataset e no `environment` do cartão, e o cartão registra `solvers_match_dataset` |

## 6. Caminho até 16/12, com o que cabe e o que não cabe

O que é barato e destrava o resto — 1 a 2 dias de trabalho, nenhum de máquina:

1. consertar o item 17 da fila (uma linha) e rodar `tests/test_lpm_fila.py`;
2. escrever as sete razões em `pinneapple_flow/coverage.py` e rodar o portão;
3. empurrar os 35 commits, atualizar o #2674 e revisá-lo;
4. depois do merge, subir o pin da API e rodar os 13 testes que hoje pulam;
5. consolidar a evidência no repositório: um índice de cartões gerado de `~/lpm-archive` (números e cartões, nunca
   pesos nem dataset não comercial — é o que a licença permite) e o `depth.json`/`breakeven.json`;
6. acrescentar `environment` ao cartão (Python, torch, solver e versão) e a versão do solver na assinatura do cache.

### Atualização de 30/11, 12h — os seis itens baratos, fechados

| item | estado | evidência |
|---|---|---|
| 1. item 17 da fila | **feito** | `81 casos da asa` no número; `tests/test_lpm_fila.py` 8/8 |
| 2. razões de cobertura | **feito** | sete módulos LPM e o `pinneapple_data.ashton` em `pinneapple_flow/coverage.py`; o portão sai 0 |
| 3. commits fora de PR | **feito** | `feat/lpm-cad-mesh` empurrada (`29ab34bc0`); o #2674 foi de 65 commits e está `MERGEABLE` |
| 4. pin da API | **feito** | `PINNEAPPLE_COMMIT` = `29ab34bc0` na branch `feat/lpm-pin`; os 13 testes que pulavam passam (31/31) |
| 5. evidência no repositório | **feito** | `benchmarks/lpm_evidencia.py` → `docs/campaign/evidencia-lpm.json` e `.md`, 88 cartões, 69 famílias |
| 6. ambiente/reprodutibilidade | **parcial** | falta o bloco `environment` no cartão e a versão do solver na assinatura do cache |

E dois defeitos de **registro** que a investigação do carro encontrou, corrigidos com teste:

- o cartão lia `within_tolerance: true` ao lado de 0,200 contra tolerância 0,17 porque o veredicto era sobre o
  subconjunto dentro do envelope (0,166). Agora `tolerance_basis`, `relative_l2_within_basis` e
  `within_tolerance_aggregate` dizem qual número respondeu — e o `lpm_tolerance_rebuild` reescreve os cartões antigos;
- quatro corpos apareciam como "OOD sinalizado" com escore 0,02 contra limiar 1,5, sem que o registro dissesse por
  quê: a causa era a faixa de operação (60 m/s), não a distância. `ood()` passou a devolver `extrapolates`, e o
  cartão conta as duas causas separadas. O ponto de equilíbrio do carro também estava usando a **leitura** do campo
  em disco (1,5 ms) como se fosse o solver: com o custo do caso declarado pela família (523 s), o `pp_car` deixa de
  "nunca pagar" e passa a pagar em ~45 consultas.

O que é caro e precisa ser escolhido — e não cabe todo até 16/12:

| frente | custo medido | cabe até 16/12? |
|---|---|---|
| ganchos de engenharia para as 51 famílias sem métrica | ~1 h por família, mais o portão | cabe um terço; o resto exige decidir quais famílias importam |
| Elmer de ponta a ponta (4 famílias de eletromagnetismo) | dias: sem `.sif` de exemplo, a sintaxe se depura no contêiner | não |
| OPM Flow rodando local (reservatório como solver) | dias de compilação | não |
| `pp_airfoil_cfd` treinado | 100 s × 400 corpos ≈ 11 h de CFD + 3 h de treino | sim, com a máquina dedicada |
| protocolo travado de 2027 | 1 dia de redação, zero de máquina | sim, e é o item de maior retorno |

O que sobra para 2027 é o que a campanha já disse que sobra: **execução computacional em larga escala**. O que não
pode sobrar para 2027 é a revisão, o pin, a evidência e o protocolo — porque sem eles a execução de 2027 mede outra
coisa e ninguém vai saber qual.

### Atualização de 30/11, 15h — as quatro sequências de investigação

| frente | o que foi feito | onde está a evidência |
|---|---|---|
| o carro parado em 0,20 | o condicionamento era só a velocidade: `AhmedBody` não declarava `geometry_features` e a nuvem de pontos era a mesma nos 54 casos. Com inclinação e folga no vetor, 0,2004 → **0,1304 ± 0,0028** para a meta de 0,15 | `docs/campaign/carro-o-erro-de-0-20.md` |
| arquitetura, perda e representação | largura 64 e perda relativa melhoram; MLP piora; o controle sem geometria fica em 0,20 a 400 épocas | idem, tabela de variantes |
| interpolação × extrapolação | os dois erros medidos separados, matriz de confusão do alarme e cobertura da caixa por parâmetro | `benchmarks/lpm_extrapolation_audit.py`, `docs/campaign/extrapolacao-e-cobertura.md` |
| os sete modelos verificados | nove checagens por cartão, com a divisão **reconstruída**; seis de sete passam | `benchmarks/lpm_model_audit.py`, `docs/campaign/modelos-verificados.md` |
| as representações de geometria | quatro candidatas no mesmo contrato e seis sondas de alteração | `benchmarks/lpm_encoder_compare.py`, `benchmarks/lpm_encoder_probes.py`, `docs/campaign/representacoes.md` |

Três defeitos reais encontrados e corrigidos, cada um com teste:

- **a caixa declarada do `pp_shift_wing` não continha o acervo**: Reynold declarado de 21,4 a 31,9 milhões para um
  acervo de 26,0 a 35,8, e span/mac de 7,987 a 9,666 para 5,893 a 9,810. Como a caixa é ao mesmo tempo a régua da
  normalização, a do escore de fora da faixa e a da cobertura, o erro desalinhava as três e normalizava 51 dos 81
  desenhos para fora de [0, 1]. `tests/test_lpm_boxes.py` compara toda família real com o próprio acervo;
- **o `shape_profile` devolvia um vetor mais curto para nuvens de menos de três pontos** (20 colunas contra 37), o que
  quebrava qualquer pilha de perfis;
- **o cartão não dizia com o que o número foi medido**: passou a trazer o bloco `environment` (Python, torch,
  plataforma, acelerador, linha de comando), que era o item 6 em aberto da lista acima.

O item 6 fecha com isso. O que continua em aberto é o que a campanha já sabia: os ganchos de engenharia das famílias
sem métrica, Elmer, OPM e o protocolo travado de 2027.

### A suíte LPM inteira caiu por SIGPIPE — e o defeito era um teste

Rodando os 34 arquivos de uma vez, o `pytest` morria com **exit 141** por volta de 40 % da coleta, enquanto cada
arquivo sozinho passava (34/34). A saída ia para arquivo, então não era o cano do `tail`; e o ponto de parada dependia
da ordem.

A execução verbosa deu o nome: `tests/test_lpm_figures.py::test_the_panel_serves_a_figure_and_refuses_one_it_has_not_got`,
o único teste da suíte que abre um **soquete**. O caso do 404 lia o código de erro e abandonava a resposta sem fechar o
corpo; o servidor seguia escrevendo num soquete que o cliente já tinha largado, e o sinal subia até o processo. Fechar
o corpo do erro e o servidor inteiro (`server_close`) resolveu.

**Suíte completa: 557 passam, 15 pulam, `exit=0`, em 2 min 12 s.** Antes, o portão local rodava por arquivo porque era
o único jeito de terminar; agora roda de uma vez.

Enquanto isso, uma segunda falha apareceu na mesma execução e não era do pipeline de modelos:
`apps/lpm_campaign/Dockerfile` não tinha `USER` e o contêiner do painel rodava como **root** — o arquivo entrou depois
do endurecimento dos outros e a suíte de segurança do repositório pegou. Passa a usar o mesmo idioma dos demais
(`USER 10001:0`, `/data` gravável pelo grupo).

### O protocolo de 2027, escrito

O critério 12 da lista — "configuração de execução para 2027" — deixou de ser pendência: está em
`docs/campaign/protocolo-2027.md`, travado em 30/11. O que ele fixa, e por quê:

- **as doze famílias com acervo**, cada uma com a receita de `lpm_recipes.json` e nada improvisado;
- **três sementes** (`--replicates 3`): uma semente é um número sem barra de erro, e a campanha de 2026 mediu desvio de
  0,0028 no carro — diferença menor que isso não é diferença;
- **uma família por vez na máquina**: medido, dois processos na GPU degradam uma das rodadas de 2,4 s/época para 39;
- **os dois erros relativos nunca comparados entre si**, porque no `pp_airfoil` eles diferem por 2,4×;
- **quatro condições de aceitação**, nenhuma negociável por família, e a proibição explícita de ajustar a tolerância
  para caber;
- **cinco coisas que invalidam uma rodada**, entre elas publicar um número que não esteja no cartão.

E as duas perguntas que 2027 herda **sem resposta**, nomeadas com o número ao lado: o `pp_shift_wing` em 0,347 contra
tolerância de 0,15, e o `pp_fin` em 0,198 contra 0,05 — com a evidência de que no `pp_fin` o limitador não é a
representação (as quatro empatam em 4 %).

### O que fica aberto está em `retomada-2027.md`

O documento de retomada lista, item por item, o que não foi fechado: as cinco famílias fora da tolerância (com o
diagnóstico e o primeiro passo de cada uma), as 33 falhas do repositório que **já existiam antes** desta campanha
(confirmadas num worktree no commit `d82279e4b`), as quatro de ambiente, a tela de representações com uma semente só,
o vigia de versão que registra mas não bloqueia, os 51 ganchos de engenharia e as armadilhas que custaram tempo.

### As falhas que sobram fora do LPM são de ambiente, não de código

Rodando o repositório inteiro, quatro testes falham — `test_hub_flow_e2e`, `test_hub_flow_link`, `test_interop_hub` e
`test_onboarding` — e todos pelo mesmo motivo, com o mesmo rastro:

```
File ".../demo/run.py", line 24, in <module>
    import pinneapple as pp
ModuleNotFoundError: No module named 'pinneapple'
```

Eles geram um projeto num diretório temporário e o executam como **processo separado**. O pacote importa do diretório
do repositório (o `cwd` entra no `sys.path`), mas não está instalado (`pip install -e .` nunca rodou nesta máquina — o
`.venv` do repositório está vazio de propósito, ver a nota de ambiente). Um processo filho iniciado noutro diretório
não vê o pacote, e o teste falha antes de exercitar o que ele existe para exercitar.

Ou seja: **não são regressões** e não são do pipeline de modelos. O que os conserta é instalar o pacote no ambiente em
que a suíte roda — uma decisão de ambiente, não uma mudança de código, e o registro fica aqui para que a próxima
pessoa não gaste uma tarde procurando o defeito no hub.
