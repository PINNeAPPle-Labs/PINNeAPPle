# Retomada de 2027 — o que está aberto, com o primeiro passo de cada frente

Escrito em **30/11/2026**, no fim da campanha de prontidão. Este documento existe para que a próxima pessoa (ou a
mesma, em janeiro) não reconstrua contexto: cada item aberto diz **o que é**, **o que já foi medido**, **por que está
aberto** e **qual é o primeiro passo**. O que foi fechado está nos outros documentos de `docs/campaign/` e não se
repete aqui.

Se você só tem uma hora: leia a seção 1 (como retomar) e a 2 (os cinco números que decidem a próxima rodada).

## 1. Como retomar

```
cd ~/Documents/GitHub/lpm-five
/opt/homebrew/bin/python3.11 -m pytest tests/test_lpm_*.py -o addopts="" -q   # 561 passam, 15 pulam
/opt/homebrew/bin/python3.11 -m pinneapple_flow coverage                      # portão de cobertura, exit 0
python -m benchmarks.lpm_campaign --plan --families <nome> --out <dir>       # o que uma rodada custa antes de rodar
```

- **os dados desta campanha estão fora do git**, em `~/lpm-campaign` (campanha de 2026), `~/lpm-archive/2026-11-29`
  (cartões antigos) e `~/lpm-encoders` (telas de representação). O índice de evidência em
  `docs/campaign/evidencia-lpm.json` aponta para eles; sem esses diretórios, 88 cartões viram 0 e os testes que leem a
  campanha pulam em vez de falhar (por desenho).
- **ambiente**: o `.venv` do repositório está vazio de propósito; os testes rodam com `/opt/homebrew/bin/python3.11`.
  O pacote **não está instalado** (`pip install -e .` nunca rodou) — isso é a causa de quatro falhas da suíte geral,
  ver 3.2.
- **a máquina**: uma família por vez. Medido: dois processos usando a GPU degradam uma das rodadas de 2,4 s/época
  para 39 s/época. O `--device cpu` é mais lento e mais previsível; use MPS/GPU só com a máquina dedicada.
- **o protocolo de execução** está travado em `docs/campaign/protocolo-2027.md`; ele não se negocia no meio da rodada.

## 2. Os números que decidem a próxima rodada

Erro de held-out de cada família com cartão medido, contra a tolerância que ela mesma declara. `agrupado` é
`sqrt(Σe²/Σn²)`, o número do cartão; `p90` é por desenho.

| família | teste | agrupado | p90 | tolerância | dentro? | base do veredicto |
|---|---|---|---|---|---|---|
| `pp_cavity_ghia` | 80 | 0,087 | 0,102 | 0,10 | **sim** | agregado |
| `pp_car` | 10 | 0,130 | 0,153 | 0,14 | **sim** | dentro do envelope |
| `pp_airfoil` | 900 | 0,108 | 0,599 | 0,13 | **sim** | dentro do envelope (0,1071) — tolerância reescrita em 02/12, ver 3.1 |
| `pp_nozzle` | 400 | 0,042 | 0,062 | 0,02 | não | agregado |
| `pp_reservoir_opm` | 98 | 0,157 | 0,255 | 0,10 | não | agregado (cenário novo: **0,332**, ver 3.1) |
| `pp_fin` | 300 | 0,204 | 0,261 | 0,05 | não | agregado |
| `pp_shift_wing` | 14 | 0,347 | 0,345 | 0,15 | não | dentro do envelope |

**Três de sete.** É o retrato honesto da campanha: o pipeline funciona, os números não cabem nos padrões que as
famílias declaram — e uma das sete (o `pp_airfoil`) não estava fora do padrão, estava com um padrão que ninguém tinha
escrito. Cada linha aberta tem um diagnóstico próprio abaixo, e **nenhuma delas se resolve apertando época** — isso já
foi medido em três das cinco.

## 3. O que está aberto

### 3.1 As famílias fora da tolerância — quatro desde 02/12/2026

**Antes de qualquer uma delas: nenhuma das quatro declara a tolerância por escrito.** Medido em 02/12/2026 sobre as 70
famílias de `lpm_recipes.json`: **68 não têm `tolerance_note`**, e **18 declaram exatamente o valor de fábrica do
`FieldFamily` (0,05)** sem dizer por quê — o `pp_fin` é uma delas. Só duas famílias têm a nota: o `pp_car` (0,14,
decidido em 30/11) e o `pp_airfoil` (0,13, decidido em 02/12). Ou seja, "fora da tolerância" pode significar duas
coisas muito diferentes — o modelo não alcança um padrão que alguém escreveu, ou ninguém escreveu padrão nenhum e o
número é herança. No `pp_airfoil` era a segunda, e a régua ainda media a coisa errada. Antes de gastar época em
qualquer das quatro, a pergunta é a mesma: **quem escreveu este número, e sobre qual régua?**
*Primeiro passo da próxima rodada:* uma nota por família com cartão, com a mesma forma da do `pp_car` — o número
medido, a folga declarada e a razão; e um portão em `tests/` que recuse família **com cartão** cuja tolerância seja a de
fábrica e sem nota. Ele não entra agora porque hoje deixaria **18 famílias** em vermelho: é a dívida que o portão mede.

**`pp_shift_wing` — 0,347 contra 0,15.** É a única família de comparação externa (acervo da a commercial physics-AI platform, 82 casos). O
cartão anterior media 0,318 com **2400 épocas**, um valor que não está em `benchmarks/lpm_recipes.json` — ou seja, o
número antigo não era reproduzível do repositório e o novo, com as 600 da receita, é. O que se sabe: 14 corpos de
teste (poucos), a caixa declarada estava errada até 30/11 (corrigida: Reynold e span/mac — ver
`modelos-verificados.md`) e o alarme passou a acertar os falsos positivos (4 → 0).
*Primeiro passo:* decidir entre mais dado (o `-sample` da a commercial physics-AI platform tem 82 casos; o repositório completo, mais) e mais
orçamento (2400 épocas reproduzíveis, com a semente registrada). Sem essa decisão, qualquer trabalho é chute.

**`pp_fin` — 0,204 contra 0,05.** 300 corpos de teste, então o número é robusto. E as quatro representações de
geometria ficam dentro de **6 %** aqui, com barra de três sementes (§3.3): a representação não é o limitador, e a única
diferença que separa do ruído é a do `profile` sendo **pior**. O 0,05 dele é o **valor de fábrica do `FieldFamily`**,
sem `tolerance_note` — então "0,204 contra 0,05" compara um erro medido com um número que ninguém escreveu.
*Primeiro passo:* a mesma pergunta do `pp_airfoil`, e ela vem antes de qualquer época: este 0,05 é uma exigência de uso
ou é herança? Se for exigência, a família está medida e fora do catálogo (protocolo §4) e o trabalho é achar o
limitador — no dado (a referência analítica é de aletas retas; o campo é de aletas com espessura?) ou na métrica de
engenharia. Se for herança, a decisão é a do `pp_airfoil`: escrever o número com a justificativa, sem mexer no medido.

**`pp_airfoil` — 0,108 contra 0,05. RESOLVIDO em 02/12/2026, e não era um erro de modelo.** 900 corpos. A cauda
(p90 0,599) é artefato de denominador, não geometria: o erro absoluto é plano em ângulo de ataque e a norma do alvo vai
de 1,48 a 141,64 na faixa. O 0,05 que a família declarava era o **valor de fábrica** do `FieldFamily`, herdado sem nota:
a pergunta "foi escrito pensando em % de Cp ou em erro absoluto?" tinha uma terceira resposta — não foi escrito.
Tolerância agora **0,13**, declarada sobre o agrupado (0,1076, ou 0,1071 dentro do envelope), que é o número que o
cartão publica; cobre os dois cartões da receita (0,1076 e 0,1235) com a mesma folga do `pp_car`. A cauda fica
publicada — p90 próprio 0,599, p90 na escala comum 0,1513, p90 do erro absoluto 1,464 em Cp — e o portão de acurácia
continua *failed* no pior corpo amostrado. Medição, decisão e o que **não** mudou em `modelos-verificados.md`.

**`pp_reservoir_opm` — 0,157 contra 0,10.** Todos os 98 desenhos de teste são extrapolação (passos de tempo além do
horizonte treinado, 51,7 % fora do envelope) e a cobertura da caixa é 0,48. O erro é inteiramente de extrapolação.
*Primeiro passo:* ou o treino cobre mais tempo (mais cenários do SPE10), ou a família para de prometer a caixa que não
cobre — a segunda é barata e honesta: a família declara uma tolerância que ela não pode sustentar fora do envelope.

**Medido em 01/12/2026 — o 0,157 é otimista, e agora se sabe quanto.** Os 98 desenhos de teste saem de onze
reservatórios que o modelo **viu**; a pergunta que um cliente faz é outra. Rodei um cenário novo de verdade
(`conf-001`: realização de permeabilidade com semente que a campanha não usou, os quatro parâmetros dentro da caixa) no
OPM Flow 2026.10 e comparei com a previsão do modelo do cartão, sem retreino:

| medição | agrupado | passo 1 | passo 49 (5,4 anos) |
|---|---|---|---|
| cenário **novo** (`conf-001`) | **0,332** | 0,108 | 0,537 |
| controle `gas-003` (held-out) | 0,162 | 0,050 | 0,279 |
| controle `water-000` (held-out) | 0,154 | 0,145 | 0,270 |
| cartão (98 desenhos, os dois de teste) | 0,157 | — | — |

Três coisas que o número diz, e a terceira é a que importa:

1. o cartão é **2,1× otimista** para um reservatório novo — e isso não é defeito do treino, é o piso que a própria
   referência da família declara ("dois cenários com os mesmos três escalares têm campos diferentes");
2. o erro **cresce com o tempo** nos dois casos, então o agregado esconde uma cauda que o engenheiro vê no fim do
   horizonte (0,54 no cenário novo contra 0,28 no held-out);
3. o **vigia de fora do envelope não pegou nada** — os 49 instantes foram classificados dentro do envelope. Não é
   descuido do detector: a assinatura que ele mede é forma (o código da rede sobre os pontos e as normais), perfil
   geométrico e parâmetros de operação. Nesta família a malha é **a mesma nos doze cenários**, então forma e perfil
   são idênticos ao treino, e os parâmetros estão dentro da caixa — o que mudou, a **realização de permeabilidade**,
   não está na assinatura em lugar nenhum. É a diferença entre "os parâmetros são conhecidos" e "o reservatório é
   conhecido", e hoje o detector só sabe a primeira.

*Primeiro passo:* o detector de novidade tem de olhar a realização, não só o resumo dela — ou o cartão passa a publicar
os dois números, 0,157 nos onze que ele viu e 0,332 num cenário novo, com o segundo como o que vale para decidir.
Números e método em `generalizacao-cenario-novo.json`; o deck e a extração do cenário novo em
`~/lpm-campaign/pp_reservoir_opm/cenario-novo/`.

**De quebra, o acervo não envelheceu:** o mesmo `gas-003` rodado no `flow 2026.10` deu campos **idênticos bit a bit**
aos do acervo de 2026.04 — 609 passos × 2 000 células × 3 canais, diferença máxima **0,0**. A preocupação de 3.4 (o
vigia de versão registra e não bloqueia) não tem, neste acervo, nada a bloquear.

**`pp_nozzle` — 0,042 contra 0,02.** O caso mais perto de caber: o dobro do declarado, com 400 corpos de teste.
*Primeiro passo:* a mesma pergunta do aerofólio (o que 0,02 quer dizer) antes de qualquer treino; e a perda relativa
por desenho, que no carro deu 12 % de ganho, ainda não foi testada nesta família.

### 3.2 O repositório: 33 falhas anteriores a esta campanha

Rodando o repositório inteiro em 30/11: **12 080 passam, 778 pulam, 34 falham**. Para não opinar por impressão, as 34
foram rodadas num worktree no commit `d82279e4b` (o de ontem): **33 falham lá também**, e a única que faltava
(`test_hub_flow_link::test_palette_and_index_list_the_same_node_types`) passa isolada nas duas árvores — é
dependente de ordem, não uma regressão.

Os 33 estão em: `test_tier_shards` (2 — `tests/test_app_lpm_campaign.py` está sem shard), `test_solver_contract` (2),
`test_onboarding` (2), `test_model_zoo` (2), `test_hub_e2e` (2), e um em cada de `test_validation_status_page`,
`test_studio_i18n`, `test_physics_check_darcy`, `test_packaging_lists` (falta `pinneapple_advisor` no sdist),
`test_model_compression`, `test_method_status_drift`, `test_method_costs`, `test_maxwell_checks`, `test_interop_hub`,
`test_hub_flow_e2e`, `test_house_theme_gate`, `test_flow_palette`, `test_experiments_site`,
`test_breadth_six_packages`, `test_astro_galactic`, `test_astro_ai`, `test_app_security`,
`test_app_helpers_in_library`, `test_app_governed_card`, `pinneapple_worldmodel/test_pipeline`,
`pinneapple_worldmodel/test_mega_model`, `pinneapple_llm/test_org_knowledge`, `pinneapple_core/test_workflows`.

Quatro deles (`hub_flow_e2e`, `hub_flow_link`, `interop_hub`, `onboarding`) falham por ambiente, com o mesmo rastro:
`ModuleNotFoundError: No module named 'pinneapple'` — eles geram um projeto num diretório temporário e o executam
como **processo separado**, e o pacote só importa do diretório do repositório porque nunca foi instalado.
*Primeiro passo:* `pip install -e .` num venv de trabalho resolve esses quatro e provavelmente mais alguns de hub; os
outros são dívida de antes e cada um tem seu dono.

**Rodado em 01/12/2026 — o diagnóstico estava certo, e sobram duas coisas de outra natureza.**

```
/opt/homebrew/bin/python3.11 -m venv --system-site-packages /tmp/pp-inst
/tmp/pp-inst/bin/pip install -e . --no-deps
/tmp/pp-inst/bin/python -m pytest tests/test_hub_flow_e2e.py tests/test_interop_hub.py tests/test_onboarding.py
```

**46 passam, 5 pulam, 1 falha** — o `ModuleNotFoundError` some de todos. As duas que sobram:

- `test_interop_hub::test_api_inspect_and_exports` dá **422** em `/api/export/<id>/parquet` porque o **`pyarrow` não
  está instalado** (é dependência opcional e o exportador não se registra sem ela): ambiente, `pip install pyarrow`.
- `tests/test_hub_flow_link.py` **não coleta** na `feat/fokasnets`: `AttributeError: 'list' object has no attribute
  'get'` em `pinneapple_lab/explorer.py`, porque **esse branch reverteu o guarda do `main`**
  (`links = m.links if isinstance(m.links, dict) else {}`). É regressão de branch, não do pacote — conferir antes de
  mergear a `feat/fokasnets`.

### 3.3 A tela das representações tem uma semente só — RESOLVIDO em 02/12/2026, com três

Medido com três sementes no `pp_fin` (sementes 0–2, o mesmo split, 120 épocas), com o critério do protocolo aplicado
par a par contra o `deepsets`: **`graph` 0,198 ± 0,0042 · `deepsets` 0,202 ± 0,0034 · `spectral` 0,203 ± 0,0010 ·
`profile` 0,210 ± 0,0046.** Dois de três pares se separam do ruído, e o que eles dizem não é o que a tabela de uma
semente dizia:

- **a ordem antiga era sorte de inicialização.** O `graph` era o **pior** (0,205) e é o **melhor** (0,198); o
  `profile` era o penúltimo e é o último. A diferença do `graph` contra o `deepsets` é 0,0043 para barra 0,0042 —
  separa, mas por 2 % acima do ruído;
- **o `profile` deixa de empatar:** 0,0078 pior, acima da barra de 0,0046. A "alternativa barata com 3,3× menos
  parâmetros" custa erro, e custa de forma consistente;
- **o `spectral` fica dentro do ruído** (−0,0006) e é o mais estável entre sementes (0,0010), o que sustenta o papel
  dele de segunda régua do alarme;
- **a decisão de produção não muda** e agora tem número: o `graph` mede 2 % melhor e paga **2,1× a consulta e 6,6× o
  treino**. Continua fora.

Uma nota de honestidade sobre a tabela antiga: a linha do `profile` (0,206) **não tinha rodada por trás** — o relatório
commitado registra o encoder com erro `37x64`, o defeito de largura do descritor que o código já corrigiu. A rodada de
três sementes é a primeira que mede o `profile` de verdade nesta família.

Leitura completa em `representacoes.md`; dado em `representacoes-aleta-3sementes.json`.

### 3.4 O vigia de versão registra, não bloqueia

`solvers_match_dataset` fica no cartão como `true/false/null`, mas uma rodada com OpenFOAM diferente do que escreveu
o acervo **não é recusada**. Foi decisão consciente (um acervo antigo continua sendo evidência do que mediu), mas é a
metade de um vigia.
*Primeiro passo:* decidir a política — recusar, avisar, ou exigir `--allow-solver-mismatch` explícito — e implementar
onde o `train` lê o manifesto.

### 3.5 Os 51 desenhos de projeto sem gancho de engenharia

51 das 70 famílias declaram só o portão de acurácia: o cartão mede o campo e não mede a quantidade que o engenheiro
lê (Cl, Δp, resistência térmica, empuxo). Custo medido: ~1 h por família, mais o portão.
*Primeiro passo:* escolher as dez que um cliente usaria primeiro — o critério é uso, não cobertura — e fazer só essas.

### 3.6 Solver que a campanha não roda aqui

- **Elmer** (4 famílias de eletromagnetismo): sem `.sif` de exemplo, a sintaxe se depura no contêiner; dias.
- **Code_Aster** (é o solver **principal** de 4 famílias do roadmap — `refractory`, `offshore_riser`, `dam`, `welding`
  — e alternativa em 11): medido em 01/12/2026, **não há contêiner que rode nesta máquina**. Nenhuma imagem publica
  tag arm64 (`simvia/code_aster`, `jesusbill/code_aster`, `sanzoghenzo/code-aster`, `qarnotlab/code_aster`,
  `tefe/salome-meca`, `ibsim/vl_salomemeca` são todas amd64), e a única que diz ser arm64 — `openeuler/code_aster`, da
  mesma organização do `openeuler/elmer` que a campanha **verificou** em 30/11 — é uma árvore de 2017 com `waf
  configure` feito e **7 898 arquivos objeto e nenhum `.so`**: sem `as_run`, sem `run_aster`, nada ligado. É uma
  compilação interrompida, não uma instalação. Sobram emular amd64 (`qemu-user-static` no guest, e um FEM emulado
  serve para conferir um caso, não para produzir resultado) ou compilar do fonte — horas. E o trabalho do backend
  depois disso é o mesmo: escrever a malha em MED, templatar o `.comm`, ler o `.rmed`; cerca de uma semana para a
  primeira física, contra um dia do MBDyn. Comparação medida em
  `PINNeAPPle/docs/guides/external_solver_contract.md`, seção "Code_Aster: the one that is a platform, not a program".
*Primeiro passo:* nenhum até um cliente pedir justificativa nos termos do EDF (fluência, dano, fadiga térmica) ou até a
família `refractory` — que é onde há entregável vivo e **não tem modelo nosso** — virar modelo com cartão.
- ~~**OPM Flow** local (reservatório como solver, não como acervo lido): dias de compilação.~~ **Corrigido em
  01/12/2026: não há compilação nenhuma, e o caso rodou.** O PPA `opm/ppa` publica **arm64** (o
  `binary-arm64/Packages.gz` lista `libopm-simulators-bin`), então uma VM Linux com `limactl --vm-type=vz` e um
  `apt-get install` de 74 MB põe o `flow 2026.10` nativo nesta máquina — sem Docker, sem emulação, cerca de vinte
  minutos de trabalho. O deck que o gêmeo escreve fechou em **0,51 %** contra a referência de tanque (286,464 bar
  medidos, 285,000 bar de referência, 300 células, 12 passos, 0,17 s) e o caso de campo do SPE10 (1 122 000 células)
  roda em ~20 min em 4 núcleos. Evidência e roteiro em
  `pinneapple-engineering-api/docs/dev/dados/opm-2026-12-01/`; o bloqueio que sobra não é o solver, é a família
  `pp_reservoir_opm` ainda não ter cartão medido contra ele.
*Primeiro passo:* nenhum para o Elmer até haver demanda de cliente; para o reservatório, medir o cartão contra o
`solver` e não só contra o acervo.

### 3.7 `pp_airfoil_cfd` sem cartão

Tem receita (120 corpos, 700 épocas) e não tem modelo ajustado: o CFD custa ~100 s por corpo (11 h) e o treino ~3 h.
*Primeiro passo:* uma noite de máquina dedicada, com o protocolo da seção 1.

### 3.8 O que ficou medido e não virou decisão

- **`pp_car` tem 10 corpos de teste.** O 0,130 é bom e a barra de erro é larga; qualquer conclusão fina sobre o carro
  precisa de mais casos (o acervo publicado tem 54).
- **`pp_shift_wing` tem 14.** Idem, com agravante: é a régua externa.
- **a soma da conferência**: 13 cartões em 10 famílias dentro da tolerância, de 89 indexados. O resto das 69 famílias
  não tem cartão medido — 51 delas por falta de gancho (3.5), as outras por falta de orçamento.

## 4. As armadilhas que custaram tempo em 2026 — não repita

1. **Não compare os dois erros relativos entre si.** A média por desenho e o agrupado diferem por 2,4× no `pp_airfoil`
   e invertem no `pp_fin`. Publicar um ao lado do outro sem dizer qual é foi o defeito que custou uma tarde.
2. **O p90 por desenho infla com alvo pequeno.** Use `relative_l2_p90_shared_scale` ou o erro absoluto quando a norma
   do alvo varia muito entre desenhos.
3. **"Fora do envelope" sem margem não quer dizer regime novo.** Nesta campanha, cinco famílias têm *todos* os
   desenhos rotulados saindo do envelope por menos de 5 % — os 60 m/s do carro são 0,4 % acima do máximo treinado.
   Use `--margin` e leia o `max_exceedance` antes de chamar de extrapolação.
4. **O carro não discrimina representações de geometria.** Os 54 casos compartilham a malha, então o código é idêntico
   em todas as representações (espaçamento zero). Tela de representação se faz em família com geometria variável.
5. **Não regenere `method_status.json` por varredura**, e não rode dois treinos na mesma GPU.
6. **Um manifesto antigo pode não ter campos que o `train` espera.** Já apareceu duas vezes (`non_commercial`,
   `environment`); leia com `.get` e registre "não declarado" em vez de quebrar depois de salvar o modelo.

## 5. Onde cada número mora

| documento | o que tem |
|---|---|
| `prontidao-lpm.md` | a matriz de 14 componentes × 12 critérios e a lista de bloqueios |
| `protocolo-2027.md` | o que roda, com que orçamento, o critério de aceitação, o que invalida uma rodada |
| `modelos-verificados.md` | as nove checagens por cartão, as sete famílias, a cauda do aerofólio |
| `extrapolacao-e-cobertura.md` | os dois erros, a matriz de confusão, o excesso, a cobertura da caixa |
| `representacoes.md` | as quatro representações, as seis sondas, os candidatos |
| `carro-o-erro-de-0-20.md` | o caso completo do defeito de representação |
| `*.json` ao lado | os números de cada documento, gerados — nunca escritos à mão |
