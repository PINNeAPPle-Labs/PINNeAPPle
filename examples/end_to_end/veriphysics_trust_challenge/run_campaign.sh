#!/bin/sh
# Start the reference campaign detached, so it survives the session that launched it.
#   ./run_campaign.sh [workers]
cd "$(dirname "$0")" || exit 1
export PINNEAPPLE_QUIET_EXPERIMENTAL=1
export FOAM_BASHRC=${FOAM_BASHRC:-/Volumes/OpenFOAM-v2606/etc/bashrc}
LOG=_runs/campaign.log
mkdir -p _runs
nohup /opt/homebrew/bin/python3.11 01_reference_campaign.py --workers "${1:-3}" >> "$LOG" 2>&1 &
echo "campaign started (pid $!); tail -f $LOG"
