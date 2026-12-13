# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius
- Team lead: @arihantbansal
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

We post-trained `meta-models/Muse-Glimmer-30B` with Halo to act as a System-1 GUI grounding model that outputs exact `click(x, y)`, `drag(x1, y1, x2, y2)`, or `not_found()` actions on a 0–1000 coordinate grid. In `competition/glimmer_cua/`, we built a zero-overlap dataset builder (`build_dataset.py`), a two-stage Halo recipe (Stage 1 SFT LoRA for 1,272 steps on 20,350 conversations, followed by Stage 2 offline GRPO LoRA for 371 steps on 989 spatially scored rollout groups), an FP32 weight blender (35% base + 65% GRPO), a unified evaluator (`eval_cua.py`), and a 140-trial live Chromium DOM harness (`browser/`). On DragOn, strict drag accuracy rose 6.5× (5.11% → 33.52%), and even on the 677 drags where both models already emitted valid syntax, exact dual-box hits rose from 45 to 223.

## Result

Headline metric (equal-weight mean of four single-pass strict accuracies): **57.09% → 70.48%** (+13.38 percentage points, 95% screenshot-cluster bootstrap CI 12.20 to 14.49). Conditions: 1× NVIDIA H200 (Halo Hopper 1.3.0 image), greedy decoding (`do_sample=false`), batch size 6, `add_special_tokens=false`, seed 42, 1 archived greedy run per model, excluding 837 selection-screenshot overlaps (4,655 tasks across 3,383 unique screenshots).

- DragOn (n=880): 5.11% → 33.52%
- ScreenSpot-Pro (n=1,458): 49.04% → 60.43%
- WebClick (n=1,045): 84.59% → 91.96%
- ScreenSpot-v2 (n=1,272): 89.62% → 95.99%
- Chromium live browser visible targets (n=80): 50.0% → 70.0% (40/80 → 56/80)
- Chromium live browser missing targets refused (n=60): 40.0% → 5.0% (24/60 → 3/60)
- Chromium live browser overall standalone (n=140): 45.71% → 42.14% (64/140 → 59/140)

Full details, paired outcomes, and interactive browser trials: https://huggingface.co/spaces/arihantbansal/glimmer-cua (X post: https://x.com/arihantbansal/status/2132206305142325274) and `competition/glimmer_cua/REPORT.md`.

## How to reproduce

```bash
python competition/glimmer_cua/eval_cua.py --model-path arihantbansal/Glimmer-CUA-30B --eval-source arihantbansal/glimmer-cua-eval --exclude-gate360 --batch-size 6 --add-special-tokens=false --seed 42 --output-json /tmp/glimmer_cua_v2_eval.json
```

Needs 1× NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Full end-to-end training from `meta-models/Muse-Glimmer-30B` runs via `bash competition/glimmer_cua/run_pipeline.sh /data/cua_v2` (see `competition/glimmer_cua/REPRODUCE.md`). Saved numbers verify on CPU via `python competition/glimmer_cua/results/summarize.py` and `python -m competition.glimmer_cua.browser.verify`.

## What it builds on

- `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- `mlfoundations-cua-dev/easyr1-103k-4MP-jedi-ui-vision-gta1-data-bbox-filtered-0p05` (`836cfb070e50b64bc253e4eee27724df1ec0b48a`)
- `mlfoundations-cua-dev/agentnet-clicks` (`97d22ca7ee3cdbf19230f3502bfa67939d858e5b`, OpenCUA, https://arxiv.org/abs/2508.09123)
- `HuggingFaceH4/ultrachat_200k` (`8049631c405ae6576f93f445c6b8166f76f5505a`)
- `Hcompany/DragOn` (`3451c1fc3543c18fc3361a32bfe1f12cc69b64b5`), `likaixin/ScreenSpot-Pro` (`210e78d3844251110bff86c95835ebd37a6930fa`), `OS-Copilot/ScreenSpot-v2` (`5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c`), `Hcompany/WebClick` (`9482a7d5aaa8f4cd5d28d9ed0c8e0c48d20b1e4a`)

## Limits

Earlier development examined errors on the full benchmark suite, so the holdout split is retrospective, and exact RGB/dHash filtering cannot rule out visually similar screens. Standalone Glimmer-CUA regresses on missing-target refusal in Chromium (24/60 → 3/60; 59/140 vs Base 64/140); an optional visual Preview adapter recovers 16/39 missing drags (75/140) but still dispatches all 21/21 missing clicks. Archived benchmark scores are from 1 greedy run per model (seed 42).

## Acknowledgment

- Rules read and accepted by: @arihantbansal, 2026-12-03
