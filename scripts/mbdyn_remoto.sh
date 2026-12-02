#!/usr/bin/env bash
# Roda um caso do MBDyn numa VM Lima, trazendo os artefatos de volta.
#
# Por que isto existe: o MBDyn não tem pacote para macOS, conda-forge nem Ubuntu 24.04, então o binário desta casa vive
# numa VM Linux. O backend fala com um **comando**, não com um caminho (`PINNEAPPLE_MBDYN`), justamente porque um
# solver fora do sistema de arquivos do host não tem caminho para apontar. Este script é o adaptador mais simples que
# honra esse contrato: copia o caso, roda, traz o resultado, e devolve o código de saída do solver — que é o que o
# contrato usa para dizer se a rodada terminou.
#
# Uso:
#     export PINNEAPPLE_MBDYN="$PWD/scripts/mbdyn_remoto.sh"
#     export PINNEAPPLE_MBDYN_VM=opm          # opcional; o padrão é "opm"
#     export PINNEAPPLE_MBDYN_BIN=mbdyn       # opcional
#
# O diretório de trabalho é o do processo chamador: o backend cria o caso ali, chama este script com o nome do arquivo,
# e lê o `.mov` do mesmo diretório quando ele volta.
set -euo pipefail

ARQUIVO="${1:-}"
if [ -z "$ARQUIVO" ]; then
    echo "uso: $0 <arquivo.mbd> | $0 -v" >&2
    exit 2
fi

VM="${PINNEAPPLE_MBDYN_VM:-opm}"
BIN="${PINNEAPPLE_MBDYN_BIN:-mbdyn}"

# Uma opção (`-v`, `--version`) é pergunta ao binário, não caso a rodar: vai direto, sem cópia nenhuma. Sem isto, a
# sondagem de versão do contrato tentaria copiar `-v` para dentro da VM.
case "$ARQUIVO" in
    -*)
        exec limactl shell "$VM" -- "$BIN" "$@"
        ;;
esac
ORIGEM="$(pwd)"
REMOTO="/tmp/mbdyn-remoto-$(basename "$ORIGEM")-$$"

limpar() {
    limactl shell "$VM" -- rm -rf "$REMOTO" >/dev/null 2>&1 || true
}
trap limpar EXIT

limactl shell "$VM" -- mkdir -p "$REMOTO"
limactl copy "$ORIGEM/$ARQUIVO" "$VM:$REMOTO/" >/dev/null

# O locale não é enfeite: em `C` o solver pode abortar sem mensagem, como o Flow.
set +e
limactl shell "$VM" -- sh -c "cd '$REMOTO' && LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 '$BIN' '$ARQUIVO'"
CODIGO=$?
set -e

# Traz tudo o que a rodada escreveu, menos o arquivo de entrada (que já está aqui e é do chamador).
limactl shell "$VM" -- sh -c "cd '$REMOTO' && tar cf - --exclude='$ARQUIVO' ." | tar xf - -C "$ORIGEM"
exit "$CODIGO"
