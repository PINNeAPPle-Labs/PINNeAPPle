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

já_existe() {  # repo, título -> imprime o número se existir
  gh issue list -R "$1" --state all --search "$2 in:title" --json number,title \
    --jq ".[] | select(.title == \"$2\") | .number" 2>/dev/null | head -1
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

comentar() {  # repo, número, arquivo
  local repo="$1" numero="$2" arquivo="$3"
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
comentar "$PUBLICO" 1886 "$ISSUES/publico-comentario-1886.md"

echo
echo "as issues do produto (Elmer, OPM) estão no privado: pinneapple-engineering-api/scripts/abrir_issues.sh"
echo "a retomada das rodadas é outra coisa: python -m benchmarks.lpm_cadeia --lista"
