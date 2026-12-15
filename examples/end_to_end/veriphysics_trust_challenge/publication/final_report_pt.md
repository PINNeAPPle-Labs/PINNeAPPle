# VeriPhysics Trust Challenge — relatório consolidado

**Pergunta.** Duas simulações do mesmo carro, no mesmo projeto, parecem igualmente convincentes. Em qual se pode
apoiar uma decisão, e com que evidência?

**Resposta curta.** Modelo A erra o coeficiente de arrasto em 2,5 %; modelo B, no mesmo projeto, erra 22 % — e passa
por todas as verificações que não precisam de uma referência. O que separa os dois não é a aparência do campo: o campo
de velocidade do B está a 2,6 % do campo medido, tão perto quanto o do A. O que os separa é a evidência.

---

## 1. O que foi executado

| etapa | o que produziu | estado |
|---|---|---|
| `01_reference_campaign.py` | **25 runs de CFD** (OpenFOAM v2606, simpleFoam, RANS k-omega SST, meia-carroçaria com plano de simetria e estrada móvel) com o **volume** amostrado numa malha fixa de 115 200 pontos: 14 projetos maximin, as seis inclinações medidas, uma sonda de repetibilidade e quatro projetos de reforço | 25/25 ok, mediana 1 104 s por projeto, 4 ranks |
| `02_models.py` | dois surrogates POD-GP (volume U/p, Cp de pele e coeficientes): **A** treinado em 23 projetos, **B** apenas nos 13 com inclinação ≥ 20° | ~30 s |
| `03_reference_quality.py` | reprodutibilidade da referência e calibração dos limiares no nível de resíduo da própria referência | 21 projetos pareados |
| `04_scenarios.py` | as três decisões e a campanha de falhas controladas (5 perturbações × 5 intensidades) | ~3 min |
| `04b_fallback.py` | resolve o projeto da pergunta C, mede, e volta a decidir | 1 run, 307 s |
| `05_visuals.py` | 9 figuras 2-D + 13 stills 3-D (corpo com Cp, plano de esteira, linhas de corrente, mapa de erro) | renderizado |
| `06_dashboard.py` | página local com as três decisões lado a lado e consulta ao vivo | construída |
| `07_video.py` | filme principal de 73 s, curto, 9:16, 1:1, GIF e miniatura | renderizado |
| `08_report.py` | `report.html`, `report.md`, `evidence.zip` com SHA-256 e `experiment.json` | gerado |

Testes: 17 passam (`pytest`), `ruff` limpo, 4 commits locais em `feat/veriphysics-trust-challenge` (não enviados).

## 2. Resultados científicos

**As três decisões** (mesmo projeto: inclinação 14,97°, folga 0,034 m, velocidade 49,4 m/s):

| | modelo | CD | erro vs referência | estado |
|---|---|---|---|---|
| A | POD-GP em todos os projetos medidos | 0,2486 | **2,5 %** | **APPROVED** |
| B | POD-GP só na metade da esteira separada | 0,3112 | **22,0 %** | **REJECTED** |
| C | A, num projeto sem medição (0°, 0,08 m, 60 m/s) | 0,2687 | sem referência | **UNVERIFIED** |

- **A**: passam todas as verificações exigidas — conservação de massa 0,0003, continuidade 0,086, momento 0,067,
  limites de Cp 0, consistência campo–escalar 0,0018, campo vs referência 2,1 %, arrasto vs referência 2,5 %, domínio
  validado a cobrir o projeto.
- **B**: o campo de velocidade está a **2,6 %** da referência — visualmente igual ao do A — mas o arrasto está 22 %
  alto e o próprio campo de pressão contradiz o CD_pressure declarado em **32,2 %**. Duas verificações independentes o
  apanham; nenhuma delas é a comparação visual.
- **C**: todas as verificações que não precisam de referência passam; as que precisam não podem correr e o domínio não
  tem companhia medida a uma distância de um espaçamento de projeto. É ausência de evidência, não violação.

**Precisão retida (sweep de inclinação a 60 m/s, projeto não visto no ajuste)**: A erra 0,2 % a 25°, 7,9 % a 30°,
33,4 % a 40°; B erra 0,2 % a 25°, 7,8 % a 30°, 33,0 % a 40°. Ambos falham na banda separada — o domínio validado
exclui essa região em vez de a aprovar.

**A referência não é a verdade**: 21 projetos re-resolvidos aqui e pareados com a campanha comprometida dão CD
mediano a 0,45 % (p95 9,7 %); contra o túnel de vento de Ahmed et al. (1984), a mediana é **10,9 %** e chega a 47 % a
35°. Os limiares dos testes foram calibrados nesse nível, antes de qualquer modelo ser julgado.

**Custo medido de uma resposta**: uma inferência (campo e escalares de um projeto, 115 200 pontos da malha de
amostragem) leva **11,4 ms** em mediana, sobre 9 repetições; um solve de referência do mesmo caso leva **1 104 s** em
mediana, sobre os 25 runs da campanha — fator de ~96 900. Não é o argumento deste exemplo: as duas decisões saem na
mesma velocidade e uma delas está errada.

**O que as verificações conseguem ver** (perturbações injetadas num bom resultado, sempre rotuladas como injeção):
ruído 100 %, escala global de velocidade 40 %, desfoque / preenchimento de esteira / deslocamento de pressão 0 %. O
caso limpo não dispara nenhum alarme falso. Os pontos cegos são reais e estão no relatório: uma comparação de campo
média por volume dilui um erro confinado à esteira, um viés constante de pressão diferencia-se para zero na equação de
momento e integra-se em força nula num corpo fechado, e suavizar preserva as equações.

## 3. O mecanismo de fallback, executado

C foi respondido como UNVERIFIED. O pipeline pediu o número ao solver em vez de adivinhar: o caso foi resolvido
(307 s), amostrado na mesma malha e devolvido ao domínio. A medição deu CD 0,2716; o modelo tinha dito 0,2687 (1,1 % de
erro) e o veredito passou a **APPROVED**, com o novo run como a evidência que o permitiu. O *physics linter* correu
também sobre o próprio caso e encontrou um aviso (a estrada móvel, que é a condição de fronteira certa para este caso e
está por declarar ao linter) e um erro (o resíduo de continuidade do campo do solver, 1,4 %, acima do 1 % por omissão).
A referência é verificada pela mesma ferramenta que os modelos, e também não sai perfeita.

## 4. Materiais

- `results/report.html` — o relatório com figuras, tabelas de verificações, limiares e a campanha de falhas.
- `results/report.md` — o mesmo em texto.
- `results/evidence.zip` — os JSON de origem e as figuras, com manifesto SHA-256 (0 problemas).
- `results/stills/` — 13 imagens 3-D; `results/figures/` — 11 figuras 2-D.
- `results/dashboard/index.html` — o painel (servir com `06_dashboard.py --serve`).
- `~/Downloads/veriphysics-trust/` — filme 1080p, curto, 9:16, 1:1, GIF e miniatura.
- `publication/linkedin_en.md`, `linkedin_pt.md`, `github.md`, `technical_summary.md`.

## 5. Limitações, declaradas

1. **RANS estacionário com funções de parede** não reproduz o pico de arrasto perto de 30°; é a razão pela qual a
   banda separada (≥ 35°) fica fora do domínio validado, e não uma escolha de conveniência.
2. **O surrogate de volume** assenta nos 24 projetos resolvidos aqui, não na campanha completa de 84 runs (que guardou
   pele e coeficientes, não o volume).
3. **A condição de parede não é decidível na malha de amostragem**: a primeira célula de fluido está a centímetros da
   superfície, fora da camada limite. A verificação é reportada como *não executada*, com essa razão, e a condição é
   verificada na malha do solver (y+, PC203 no linter).
4. **Pontos cegos das verificações**, medidos e reportados (secção 2).
5. **O domínio validado é uma vizinhança, não uma garantia**: um projeto aprovado é um julgamento documentado para o
   uso declarado, não uma prova de validade universal.

## 6. Decisões técnicas tomadas durante a execução

- O raio do domínio validado é **um espaçamento do plano de experiências** (mediana dos vizinhos mais próximos dos
  pontos DOE), não de todos os projetos medidos. A primeira regra — dois espaçamentos — foi escrita antes de qualquer
  veredito e mostrou o próprio defeito: numa caixa tridimensional, dois espaçamentos alcançam quase todo o cubo e 15
  de 20 projetos falhavam a sua própria cobertura. Nenhum limiar mudou com a correção.
- **Modelo B** é o surrogate que só viu a metade separada (≥ 20°). A primeira versão — treinada em tudo menos a banda
  alta — falhava no extremo alto do envelope, onde o domínio corretamente não certifica nada. Uma falha fora do
  domínio não testa o domínio.
- **Quatro projetos de reforço** foram resolvidos depois de o primeiro juízo do domínio encontrar um único projeto
  medido a um espaçamento da pergunta. São evidência, apenas: a pergunta nunca entra no treino.
- **Duas correções de biblioteca**: `CaseFields.wall` não devolvia `area` (o `ExternalFlow.read` levantava `KeyError`
  depois de o solver já ter corrido) e o `CHECK_ALIASES` do contrato não tinha nomes para as verificações de
  escoamento (nove aliases acrescentados).

## 7. Como reproduzir

```bash
export FOAM_BASHRC=/Volumes/OpenFOAM-v2606/etc/bashrc
E=examples/end_to_end/veriphysics_trust_challenge
python $E/01_reference_campaign.py --workers 3    # ~25 runs, ~8 h em 4 ranks
python $E/02_models.py
python $E/03_reference_quality.py
python $E/04_scenarios.py
python $E/04b_fallback.py                          # opcional, 1 run
python $E/05_visuals.py
python $E/06_dashboard.py --serve
python $E/07_video.py --out ~/Downloads/veriphysics-trust
python $E/08_report.py
python -m pytest $E/tests -q
```

Tudo é retomável: um projeto com registo em disco é saltado, e cada etapa lê o que a anterior escreveu. O que não é
possível reproduzir sem solução nova está marcado como "não medido" no relatório, nunca estimado.

## 8. Prontidão

O caso de uso está completo e verificado localmente: pipeline real, verificações reais, uma aprovação, uma rejeição,
uma extrapolação, o fallback executado, visualizações derivadas dos cálculos, filme e materiais de publicação. Não foi
enviado nem publicado nada, e não houve merge. O que depende de terceiros: os ficheiros oficiais de logótipo da CHORDIQ
(os materiais já usam a identidade do site — fundo `#060910`, `--chord #33c8b8`, `--signal #e9a23d` e a tipografia
Archivo, tudo num só módulo, `vp_trust/brand.py` — mas não redesenham a marca) e a revisão editorial dos textos de
publicação.
