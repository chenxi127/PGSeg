#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 DATA_ROOT WEIGHTS_DIR OUTPUT_DIR" >&2
    exit 2
fi

data=$1
weights=$2
output=$3
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$output/manifests"

datasets=(coco81 coco171 ade150 ade847 pc59 pc459 city19)
for dataset in "${datasets[@]}"; do
    pgseg prepare --dataset "$dataset" --data-root "$data" \
        --output "$output/manifests/$dataset.jsonl"
done

for profile in "${datasets[@]}" ade150_in_domain; do
    dataset=${profile%_in_domain}
    pgseg eval --config "$repo/configs/eval/$profile.json" \
        --data-root "$data" --weights-dir "$weights" \
        --manifest "$output/manifests/$dataset.jsonl" --output "$output/$profile"
done
