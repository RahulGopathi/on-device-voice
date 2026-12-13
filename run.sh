#!/bin/bash
# Run one setup on a cabled iPhone. Usage: ./run.sh <setup>   e.g. ./run.sh amphionlive
set -euo pipefail
cd "$(dirname "$0")"
s=${1:-}
if [ -z "$s" ] || [ ! -x "setups/$s/run.sh" ]; then
  echo "usage: ./run.sh <setup>"; echo "setups: $(ls setups | tr '\n' ' ')"; exit 1
fi
shift
exec "setups/$s/run.sh" "$@"
