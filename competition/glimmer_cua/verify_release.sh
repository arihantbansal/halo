#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ! $1 =~ ^[0-9a-f]{40}$ || ! $2 =~ ^[0-9a-f]{40}$ ]]; then
    echo "Usage: bash $0 V2_COMMIT_SHA EVAL_COMMIT_SHA NEW_OUTPUT_DIRECTORY (use full lowercase Hub SHAs)" >&2
    exit 2
fi

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
mkdir -- "$3"
for seed in 42 43 44; do
    for model in base v2; do
        if [[ $model == base ]]; then
            checkpoint=meta-models/Muse-Glimmer-30B
            revision=1297fd7dfeac4598948a5d15886968435c81c2b7
        else
            checkpoint=arihantbansal/Glimmer-CUA-30B-v2
            revision=$1
        fi
        python competition/glimmer_cua/eval_cua.py \
            --model-path "$checkpoint" --revision "$revision" \
            --eval-source arihantbansal/glimmer-cua-eval-v2 --eval-revision "$2" \
            --exclude-gate360 --batch-size 6 --add-special-tokens=false --seed "$seed" \
            --output-json "$3/$model-$seed.json"
    done
done
