#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    printf 'Usage: %s [WEIGHTS_DIR]\n' "$0" >&2
    exit 2
fi

exec pgseg weights --weights-dir "${1:-weights}"
