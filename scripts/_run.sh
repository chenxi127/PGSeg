#!/usr/bin/env bash

repo_dir=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

manifest_for_output() {
    local output=$1
    if [[ -e "$output" || -L "$output" ]]; then
        printf 'Choose a new output directory: %s\n' "$output" >&2
        return 1
    fi
    printf '%s/%s.manifest.jsonl\n' "$(dirname -- "$output")" "$(basename -- "$output")"
}

run_training() {
    local dataset=$1
    shift
    local usage="Usage: $0 DATA_ROOT OUTPUT_DIR [TRAIN_OPTIONS...]"
    if [[ ${1:-} == -h || ${1:-} == --help ]]; then
        printf '%s\nSet NPROC_PER_NODE to select the GPU count (default: 4).\n' "$usage"
        return
    fi
    if (( $# < 2 )); then
        printf '%s\n' "$usage" >&2
        return 2
    fi

    local data_root=$1 output=$2 manifest
    shift 2
    manifest=$(manifest_for_output "$output")
    pgseg prepare --dataset "$dataset" --split train --data-root "$data_root" --output "$manifest"
    torchrun --standalone --local-addr=127.0.0.1 --nproc-per-node="${NPROC_PER_NODE:-4}" -m pgseg.train \
        --config "$repo_dir/configs/train/$dataset.json" --data-root "$data_root" \
        --manifest "$manifest" --output "$output" "$@"
}

run_evaluation() {
    local profile=$1
    local dataset=${profile%_in_domain}
    shift
    local usage="Usage: $0 DATA_ROOT WEIGHTS_DIR OUTPUT_DIR [EVAL_OPTIONS...]"
    if [[ ${1:-} == -h || ${1:-} == --help ]]; then
        printf '%s\n' "$usage"
        return
    fi
    if (( $# < 3 )); then
        printf '%s\n' "$usage" >&2
        return 2
    fi

    local data_root=$1 weights_dir=$2 output=$3 manifest
    shift 3
    manifest=$(manifest_for_output "$output")
    pgseg prepare --dataset "$dataset" --split val --data-root "$data_root" --output "$manifest"
    pgseg eval --config "$repo_dir/configs/eval/$profile.json" --data-root "$data_root" \
        --manifest "$manifest" --weights-dir "$weights_dir" --output "$output" "$@"
}
