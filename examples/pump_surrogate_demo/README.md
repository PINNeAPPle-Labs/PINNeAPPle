# Do DXF e das simulações ao surrogate treinado, medido e verificado

Script de demonstração do pipeline completo, do jeito que ele roda hoje no PINNeAPPle:

```bash
python examples/pump_surrogate_demo/01_pipeline_do_victor.py            # corpus de demonstração, ~2 min
python examples/pump_surrogate_demo/01_pipeline_do_victor.py --rapido   # ensaio, ~30 s
python examples/pump_surrogate_demo/01_pipeline_do_victor.py --data minha-pasta/
```

## O que ele faz, em seis passos

| passo | o que aparece |
|---|---|
| **[1/6] os dados** | a pasta descrita por um `dataset.json`: campos, unidades, vetor de projeto, split por geometria, impressão digital dos dados |
| **[2/6] arquiteturas** | a tabela de modelos disponíveis e a **origem** de cada um — `pinneapple` ou `physicsnemo` |
| **[3/6] o treino** | várias arquiteturas, mesmo orçamento de parede, sementes repetidas, leaderboard na geometria de teste |
| **[4/6] a geometria que o modelo nunca viu** | o erro de cada caso de teste, com barra |
| **[5/6] a verificação** | os portões do VeriPhysics sobre a predição, com o veredito — e o que **não** pode ser perguntado |
| **[6/6] os artefatos** | `config.json`, `metrics.json`, `leaderboard.md`, `report.md`, `predictions.npz` |

Resultado de uma execução de referência (60 épocas, uma semente, corpus de demonstração):

```
| 1 | transolver     | pinneapple  | operator | 0.0326 ± 0 | 0.9991 | 0.6424 | 51.16 s |
| 2 | geotransolver  | physicsnemo | operator | 0.0584 ± 0 | 0.9974 | 0.7799 | 63.56 s |

pressao        accuracy  passou  0.0296 ≤ 0.05
velocidade_x   accuracy  passou  0.0379 ≤ 0.05
velocidade_y   accuracy  passou  0.0305 ≤ 0.05
-> veredito: APROVADO
```

## Como apontar para os dados de verdade

A pasta precisa de três coisas:

```
minha-pasta/
  dataset.json          descrição (modelo em dataset.example.json, nesta pasta)
  cases/*.npz           um arquivo por simulação — ou .csv, ou .vtk/.vts/.vtp
  geom/*.dxf            opcional: um contorno por geometria
```

O `dataset.json` diz:

* **unidades** de cada campo e das coordenadas (`"unknown"` é permitido, e fica registrado como tal);
* **o vetor de projeto** de cada caso (vazão, rpm, …) — o mesmo conjunto de chaves em todos os casos, e cada
  parâmetro tem de variar de fato: um canal constante é recusado;
* **o split** — ids explícitos, ou frações sorteadas **por `geometry_id`**, de modo que a mesma geometria nunca
  aparece dos dois lados (vazamento é erro, não aviso);
* **o bloco `geometry`** — cada DXF vira um descritor de forma fixo (caixa, perímetro, área, compacidade, aspecto,
  centroide, raio de giração) que entra no vetor de projeto como canais `dxf_*`. É assim que a forma que a simulação
  usou chega ao modelo sem ninguém tabular parâmetro de forma na mão.

O formato dos arquivos de caso:

| formato | como | observação |
|---|---|---|
| `npz` | um `.npz` por caso, com as chaves que o `dataset.json` nomeia (`xy`, `p`, `u`, `v`) | o mais direto a partir de um export do COMSOL |
| `csv` | uma tabela por caso, colunas nomeadas | bom para export de sonda/ponto |
| `vtk` | `.vtk` / `.vts` / `.vtu` / `.vtp` via pyvista | as coordenadas vêm da malha; o campo é lido pelo nome do array no arquivo |

Antes de rodar, vale conferir a descrição — ele lista tudo que está errado, uma linha por problema, e sai com 1:

```bash
python -m pinneapple_arena.fieldbench validate minha-pasta/dataset.json
python -m pinneapple_arena.fieldbench geometry minha-pasta/geom/voluta_a.dxf --points 128
```

## O que a verificação exige para ir além da acurácia

O VeriPhysics tem quatro portões para um modelo: **acurácia**, **conservação**, **contorno** e **resíduo**. Numa nuvem
de pontos só a acurácia pode ser perguntada — os outros três precisam que o estudo declare mais coisa, e o pacote
recusa-se a aprová-los sem isso:

| portão | o que falta para poder perguntar |
|---|---|
| conservação | um eixo temporal: o integral da grandeza ao longo do tempo, na predição **e** no dado |
| contorno | condições de Dirichlet declaradas nas bordas de um bundle estruturado |
| resíduo | a equação governante nomeada (`advection`, `burgers`, `diffusion`, `heat`, `wave`) ou um operador próprio |

`--portoes acuracia,contorno,residuo` declara mais de um; o que não puder ser respondido aparece como
**não executado, com o motivo** — e o veredito deixa de ser APROVADO. É de propósito: um carimbo que não pode ser
respondido não é um carimbo.

## Onde cada peça vive

- descrição, leitura e validadores: `pinneapple_arena/fieldbench/dataset.py`
- DXF: `pinneapple_arena/fieldbench/geometry.py`
- arquiteturas (PINNeAPPle e PhysicsNeMo): `library.py`, `external.py`
- treino, seeds e artefatos: `experiment.py`
- portões: `pinneapple_veriphysics/surrogate_gates.py`
- guia: [Bringing your own simulations](../../docs/guides/open_surrogate_experiments.md)
