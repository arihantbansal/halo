#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash competition/glimmer_cua/run_pipeline.sh [DATA_ROOT]
Build and evaluate the Glimmer-CUA v2 proposer on one GPU.
DATA_ROOT defaults to ${HALO_DATA_ROOT:-/data}/cua_v2.
Set EVAL_CACHE_DIR to reuse sealed images, EVAL_SOURCE to override the public
evaluation dataset, and PREVIEW_ADAPTER to evaluate a matching Pass-2 LoRA.
HELP
    exit 0
fi
if [[ $# -gt 1 ]]; then
    echo "Supply at most one DATA_ROOT argument." >&2
    exit 2
fi

root="${1:-${DATA_ROOT:-${HALO_DATA_ROOT:-/data}/cua_v2}}"
mkdir -p -- "$root"
root=$(cd -- "$root" && pwd -P)
eval_cache="${EVAL_CACHE_DIR:-$root/eval_full}"
if [[ "$eval_cache" != /* ]]; then
    eval_cache="$PWD/$eval_cache"
fi
preview_adapter="${PREVIEW_ADAPTER:-}"
if [[ -n "$preview_adapter" && "$preview_adapter" != /* ]]; then
    preview_adapter="$PWD/$preview_adapter"
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
recipe=competition/glimmer_cua
datasets="$root/datasets"
checkpoints="$root/checkpoints"
sft_merged="$checkpoints/sft_v2_merged"
grpo_merged="$checkpoints/glimmer_cua_30b_v2_final"
proposer="$checkpoints/glimmer_cua_30b_v2_proposer"
if [[ -e "$proposer" ]]; then
    echo "A proposer already exists at $proposer. Choose a new DATA_ROOT for training." >&2
    exit 2
fi

export HF_HOME="${HF_HOME:-$root/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TMPDIR="${TMPDIR:-$root/tmp}"
export HALO_DATA_ROOT="$root"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p -- "$TMPDIR" "$checkpoints" "$root/evals"
configs=$(mktemp -d "$root/.configs.XXXXXX")
trap 'rm -r -- "$configs"' EXIT

base_revision=$(python - "$recipe" "$configs" "$root" <<'PY'
import sys
from pathlib import Path

import yaml

recipe, configs, root = map(Path, sys.argv[1:])
for stage, name, dataset in (
    ("sft_v2", "sft_glimmer_cua_v2.yaml", "sft_v2_dict"),
    ("grpo_v2", "offline_grpo_glimmer_cua_v2.yaml", "offline_grpo_v2_dict"),
):
    config = yaml.safe_load((recipe / name).read_text(encoding="utf-8"))
    config["dataset"] = [str(root / "datasets" / dataset)]
    config["output_dir"] = str(root / "checkpoints" / stage)
    if stage == "sft_v2":
        print(config["model_revision"])
    else:
        config["model_name_or_path"] = str(root / "checkpoints" / "sft_v2_merged")
    (configs / name).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY
)

adapter_dir() {
    python - "$1" <<'PY'
import sys
from pathlib import Path

def complete(path):
    return (path / "adapter_config.json").is_file() and any(
        (path / filename).is_file() and (path / filename).stat().st_size > 0
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    )

root = Path(sys.argv[1])
if complete(root):
    print(root)
else:
    checkpoints = [
        path for path in root.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit() and complete(path)
    ]
    if not checkpoints:
        sys.exit(f"No complete PEFT adapter under {root}. Run Halo training before merging.")
    print(max(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-"))))
PY
}

# Build the collection with the seed recorded in the published v2 audit.
if [[ -n "${EVAL_SOURCE:-}" ]]; then
    python "$recipe/build_dataset.py" --output-dir "$datasets" --eval-cache-dir "$eval_cache" \
        --seed 20261208 --eval-source "$EVAL_SOURCE"
else
    python "$recipe/build_dataset.py" --output-dir "$datasets" --eval-cache-dir "$eval_cache" --seed 20261208
fi

torchrun --nproc_per_node=1 scripts/training/sft.py "$configs/sft_glimmer_cua_v2.yaml"
sft_adapter=$(adapter_dir "$checkpoints/sft_v2")
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$sft_adapter" --output_dir "$sft_merged" --base_revision "$base_revision" --streaming

python "$recipe/generate_grpo_rollouts.py" \
    --sft-merged-dir "$sft_merged" --pool-jsonl "$datasets/grpo_pool_v2.jsonl" \
    --output-dir "$datasets/offline_grpo_v2_dict" --seed 42
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$configs/offline_grpo_glimmer_cua_v2.yaml"
grpo_adapter=$(adapter_dir "$checkpoints/grpo_v2")
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$grpo_adapter" --output_dir "$grpo_merged" --streaming

base_dir=$(python - "$configs/sft_glimmer_cua_v2.yaml" <<'PY'
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(snapshot_download(config["model_name_or_path"], revision=config["model_revision"], token=False))
PY
)
python "$recipe/blend_proposer.py" \
    --sources "base=$base_dir" "grpo_v2=$grpo_merged" \
    --weights base=0.35 grpo_v2=0.65 --output "$proposer"

set -- --model-path "$proposer" --eval-source "$eval_cache" \
    --zoom-pro --exclude-gate360 --text-guard --add-special-tokens=False \
    --output-json "$root/evals/proposer_holdout.json"
if [[ -n "$preview_adapter" ]]; then
    set -- "$@" --preview-adapter "$preview_adapter"
fi
python "$recipe/eval_cua.py" "$@"
