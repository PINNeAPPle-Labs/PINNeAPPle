#!/usr/bin/env bash
# Abre as issues do método neste repositório (público) e comenta a que já existe.
#
# Por que um script e não uma lista de comandos colada num comentário: são três escritas, e a diferença entre público e
# privado é uma decisão que precisa ficar registrada em algum lugar que não seja a memória de quem abriu. O critério
# está em docs/campaign/issues/README.md. As issues do produto (Elmer, OPM) ficam no repositório privado, com o script
# dele: pinneapple-engineering-api, docs/dev/issues/.
#
# Uso:
#   scripts/abrir_issues.sh            # abre o que falta (pula o que já existe pelo título)
#   scripts/abrir_issues.sh --seco     # só mostra o que faria
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISSUES="$RAIZ/docs/campaign/issues"
PUBLICO="PINNeAPPle-Labs/PINNeAPPle"
SECO="${1:-}"

normalizar() {  # título -> forma comparável: minúsculas, só letras, números e espaços simples
  printf '%s' "$1" | tr 'A-Z' 'a-z' | tr -cd 'a-z0-9 ' | tr -s ' '
}

já_existe() {  # repo, título -> número, se existir
  # Casa pelo título normalizado e não por `--search "título in:title"`: com títulos longos, travessões e parênteses
  # a busca não devolve nada, o guarda falha em silêncio e o script abre duplicata. Foi o que aconteceu em 30/11.
  local repo="$1" alvo busca numero
  alvo="$(normalizar "$2")"
  busca="$(printf '%s' "$2" | cut -d' ' -f1-4)"
  gh issue list -R "$repo" --state all --limit 100 --search "$busca" --json number,title \
    --jq '.[] | "\(.number)\t\(.title)"' 2>/dev/null |
    while IFS=$'\t' read -r numero titulo; do
      if [[ "$(normalizar "$titulo")" == "$alvo" ]]; then printf '%s\n' "$numero"; break; fi
    done
}

abrir() {  # repo, título, arquivo
  local repo="$1" titulo="$2" arquivo="$3" numero
  numero="$(já_existe "$repo" "$titulo")"
  if [[ -n "$numero" ]]; then
    echo "já existe  $repo#$numero  $titulo"
    return
  fi
  if [[ "$SECO" == "--seco" ]]; then
    echo "abriria    $repo  $titulo  ($arquivo)"
    return
  fi
  gh issue create -R "$repo" --title "$titulo" --body-file "$arquivo" | tail -1
}

comentar() {  # repo, número, arquivo — idempotente pelas primeiras linhas do comentário
  local repo="$1" numero="$2" arquivo="$3" inicio existentes
  # normalizar remove as quebras de linha, então o corpo inteiro vira uma linha só e a comparação é substring
  inicio="$(normalizar "$(head -c 200 "$arquivo")" | cut -c1-60)"
  existentes="$(normalizar "$(gh issue view "$numero" -R "$repo" --json comments \
                   --jq '[.comments[].body] | join(" ")')")"
  if printf '%s' "$existentes" | grep -qF -- "$inicio"; then
    echo "já comentado $repo#$numero  ($arquivo)"
    return
  fi
  if [[ "$SECO" == "--seco" ]]; then
    echo "comentaria $repo#$numero  ($arquivo)"
    return
  fi
  gh issue comment "$numero" -R "$repo" --body-file "$arquivo" | tail -1
}

# --- público: método, acervo publicado e verificação ------------------------------------------------
abrir "$PUBLICO" \
  "Resume the wing campaign: three seeds at 1,200 epochs (queue item 6)" \
  "$ISSUES/publico-01-asa-sementes.md"
abrir "$PUBLICO" \
  "The six 3-D conversions and the missile family (queue items 10-16)" \
  "$ISSUES/publico-02-conversoes-3d-missil.md"
abrir "$PUBLICO" \
  "Write the 3-D case writer that unblocks six families (queue items 10-15)" \
  "$ISSUES/publico-03-escritor-caso-3d.md"
comentar "$PUBLICO" 1886 "$ISSUES/publico-comentario-1886.md"
comentar "$PUBLICO" 2727 "$ISSUES/publico-comentario-2727.md"

echo
echo "as issues do produto (Elmer, OPM) estão no privado: pinneapple-engineering-api/scripts/abrir_issues.sh"
echo "a retomada das rodadas é outra coisa: python -m benchmarks.lpm_cadeia --lista"
