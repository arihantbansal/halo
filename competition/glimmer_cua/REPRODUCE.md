# Reproduce Glimmer-CUA v2

Run these commands from the Halo checkout containing this entry. The upstream base is [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). It supplies the trainers. The competition directory supplies the recipe, data builder and evaluator.

## Check the saved results on CPU

Use Python 3.10+ and NumPy for the first command. Browser verification uses only the standard library.

```sh
python competition/glimmer_cua/results/summarize.py
python -m competition.glimmer_cua.browser.verify
```

The first command reads [paired.csv](results/paired.csv), excludes screenshots used for checkpoint selection and prints the [report table](REPORT.md#how-we-scored-the-models) with paired confidence intervals. Expect 4,655 tasks and 677 matched drags. The second checks the [140 recorded browser trials](browser/README.md) against the fixture definitions. Neither runs the model.

## Score a checkpoint on one H200

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with the entry mounted at `/workspace`. Run from that directory with writable scratch storage. Use the same image, GPU, batch size and data revision for both checkpoints. The release check needs anonymous access to both Hub repositories and their exact 40-character commit IDs.

```sh
export HF_HOME="${SCRATCH:?Set SCRATCH to a writable directory}/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m unittest competition.glimmer_cua.test_schema_and_eval competition.glimmer_cua.browser.test_episodes
bash competition/glimmer_cua/verify_release.sh "$V2_REV" "$EVAL_REV" "$SCRATCH/scores"
```

[verify_release.sh](verify_release.sh) runs the same evaluator on Muse-Glimmer and v2 for seeds 42, 43 and 44. It creates a new output directory and writes one JSON file per model and seed. These are proposed verification runs. The [archived numbers](results/metrics.json) come from one greedy run per model. Changing the seed need not change greedy predictions.

For one run, substitute the model and revision as a pair. The base command is

```sh
python competition/glimmer_cua/eval_cua.py \
  --model-path meta-models/Muse-Glimmer-30B \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --eval-source arihantbansal/glimmer-cua-eval-v2 --eval-revision "$EVAL_REV" \
  --exclude-gate360 --batch-size 6 --add-special-tokens=false --seed 42 \
  --output-json "$SCRATCH/base-42.json"
```

The evaluator preserves the full inference batches and excludes selection screenshots when scoring. The chat template supplies its own beginning-of-sequence token. The primary metric is the equal-weight mean of four single-pass strict accuracies. Report the text check separately. Add `--zoom-pro` only to measure a second crop on ScreenSpot-Pro. Preview is a separate experiment and needs its own adapter.

## Train from the base model

Use a fresh data root. Allow space for four roughly 60 GB model copies plus datasets, adapters, caches and temporary files. The original Modal environment used the Hopper image with `whitehalo==1.3.0`, `typing_extensions>=4.14` and `aiohttp>=3.12`. The scripts do not install packages. Check the clean image separately before treating its results as equivalent.

```sh
bash competition/glimmer_cua/run_pipeline.sh "${SCRATCH:?Set SCRATCH}/cua_v2"
```

1. [Build the collection](build_dataset.py) with seed 20261208 using [the pinned sources](REPORT.md#materials-and-versions). To reuse a materialized cache, set `EVAL_CACHE_DIR` to the directory containing four benchmark JSONL files and their images. Leave `EVAL_SOURCE` unset. On an empty cache, `EVAL_SOURCE` can override the default Hub dataset. Training and scoring use the same cache. The builder needs the evaluation images to check overlap.
2. Train with Halo’s `scripts/training/sft.py` and the [supervised config](sft_glimmer_cua_v2.yaml). Merge the adapter after step 1,272.
3. [Generate and score rollouts](generate_grpo_rollouts.py), then run Halo’s `scripts/training/grpo/offline.py` with the [GRPO config](offline_grpo_glimmer_cua_v2.yaml). The original run reached step 371. Sampling can change which groups qualify.
4. Merge the second adapter and [blend weights](blend_proposer.py). The checkpoint goes to `checkpoints/glimmer_cua_30b_v2_proposer` under the data root. The script writes single-pass and zoom results to `evals/proposer_holdout.json`.

The pipeline rewrites dataset and output paths in temporary copies of the configs. It reproduces the chosen recipe and skips the earlier checkpoint sweep. Use the recorded outcomes to compare runs, since GPU kernels and sampled rollouts can change predictions.
