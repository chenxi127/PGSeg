#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run.sh"
run_evaluation ade150_in_domain "$@"
