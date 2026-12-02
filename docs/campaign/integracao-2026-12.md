# A integração das branches, 2026-12-02

O Actions está sem saldo desde 2026-11-05, então quem decide se um merge entra é o gate local:
`integ-gate-pp.sh` (ruff E9, suíte rápida, changelog, licenças e os testes dos arquivos tocados, com o critério de
"só falha nova" contra a main pura). Este documento registra o que entrou, o que já estava e o que sobrou para quem
escreveu.

## O que foi mesclado

- PRs abertos: todos os das duas casas entraram (a lista fica no histórico do repositório).
- Branches sem PR: entraram as que mesclavam limpo com a main e as que só conflitavam em arquivo gerado
  (`docs/org/reference/**`, `docs/dev/test_shards.md`, `api/core.json`, `examples/.house_theme_base`) — nesses o lado
  da branch é tomado e o gerador roda de novo, então o arquivo sai do script e não de uma resolução à mão.
- Os conflitos de registro entram por união estrutural e não por linha: `tests/tier_shards.json` é unido por `id` de
  shard (e um `path` que não existe na árvore é descartado), `pinneapple_studio/tool_reasons.json` e
  `pinneapple_presets/registry.py` por chave. União linha a linha já quebrou o JSON uma vez.

## O que não precisava entrar

Boa parte das branches antigas não tem conteúdo próprio: o que elas mudaram já está na main, escrito de outro jeito
por um PR posterior. A sonda que mede isso mescla a branch, resolve todo conflito a favor da main e olha o que sobra.
Zero arquivo diferente = a branch não acrescenta nada. Essas não precisam de merge nem de revisão; podem ser
apagadas quando alguém quiser arrumar a lista.

## O que sobra, e por quê

Sobram as branches em que, resolvendo os conflitos a favor da main, ainda fica conteúdo próprio — e o conteúdo é de
um desenho que a main já não tem:

- **Implementação paralela da mesma ideia.** A branch traz um módulo que a main reimplementou depois com outro nome
  e outra API (auditoria por `AuditedLLM` contra o `RecordedLLM` de hoje; `wake.py`/`verification.py` do vento contra
  o `twin.py`; o custo de método medido pela branch contra o `costs.py` reescrito). Mesclar as duas deixaria dois
  caminhos para a mesma coisa — é decisão de quem escreveu, não de merge.
- **Experimento que virou outra coisa.** `research/*`, `claude/*`, `import/*` e os `feat/*` de outubro: código de
  campanha que a main absorveu em parte e abandonou em parte.
- **Branch que se contradiz.** Algumas trazem teste afirmando um comportamento que o próprio código da branch não
  tem (o `local_scale` do mapa de altura, que devolve `f(z)/z` com piso só no denominador, e a identificabilidade de
  `C_D` num voo de 1 s). Entrar assim deixaria a suíte vermelha; corrigir por conta própria seria inventar a
  intenção do autor.

Cada uma dessas precisa de uma frase de quem escreveu dizendo qual das duas versões vale.

## O que o caminho ensinou

- `app/web/studio.js` não se une: cada tela entra em quatro pontos do arquivo e a união linha a linha já deixou a
  main sem parsear. É cola manual, sempre.
- Regenerar `docs/dev/lint_debt.json` com `--record` aceita a dívida que apareceu no caminho; o registro que vale é o
  da main, então o arquivo fica com o lado dela.
- O `api/core.json` estava parado: `test_core_api_matches_the_committed_snapshot` falhava na main. Regenerado com
  `python -m pinneapple_stability.api --write` (PR separado).
- A facade (`pinneapple/__init__.py`) tinha o bloco do `constraint_engine` repetido; união de linha duplica bloco,
  não o deduplica por acidente.
