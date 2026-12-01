# Onde cada issue vai, e por quê

Duas coisas parecidas que não são a mesma: a **campanha** (método, acervos publicados, verificação — aberta) e o
**produto** (o Studio, o gêmeo, o que é vendido — fechado). A regra é essa, e ela decide o repositório de cada issue:

| repositório | o que entra | por quê |
|---|---|---|
| `PINNeAPPle-Labs/PINNeAPPle` (público) | curva de treino, famílias, conversões 3-D, míssil, padrão de aceitação, licença | é o método e o acervo publicado; o número só vale se puder ser conferido por quem não trabalha aqui |
| `PINNeAPPle-Labs/pinneapple-engineering-api` (privado) | gerador Elmer do gêmeo, OPM no gêmeo, telas e fluxos do Studio | é produto: o código e a receita de build não saem |

Documentação segue a mesma linha: o que descreve o método fica no público (`docs/campaign/`), o que descreve o
produto fica no privado (`docs/dev/`). As issues do produto moram no outro repositório, em `docs/dev/issues/`, com o
script de abertura delas — cada repositório é dono das suas.

## Abrir

```bash
scripts/abrir_issues.sh --seco   # mostra o que faria
scripts/abrir_issues.sh          # abre, pulando o que já existe pelo título
```

Os corpos das issues são os arquivos desta pasta — ficam versionados junto do código que eles descrevem, então a
issue e o documento não divergem por esquecimento.
