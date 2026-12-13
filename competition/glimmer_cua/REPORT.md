# Teaching Muse-Glimmer where to release the mouse

A spreadsheet drag can start on the right cell and still include a row the user never asked for. We trained a model to locate both endpoints, then checked what happened when a browser actually executed the drag.

The caller gives Glimmer-CUA a screenshot, a request and the action type. The model generates coordinates or `not_found()` as text, one token at a time, without an explanation. We use “System 1” to describe this division of labor. The caller still plans the task, parses the response and verifies the result.

## How we scored the models

We used the same prompt, template and greedy decoding for Muse-Glimmer-30B and Glimmer-CUA v2. Strict scoring requires a single correctly formatted action that lands inside the target. A drag must hit both boxes. The grader accepts either direction for an unordered task such as selecting a range.

| Benchmark | Tasks | Base | v2 | Gain in points (95% CI) |
|---|---:|---:|---:|---:|
| DragOn | 880 | 5.11% | 33.52% | +28.41 (25.11 to 31.48) |
| ScreenSpot-Pro | 1,458 | 49.04% | 60.43% | +11.39 (9.23 to 13.52) |
| WebClick | 1,045 | 84.59% | 91.96% | +7.37 (4.59 to 10.14) |
| ScreenSpot-v2 | 1,272 | 89.62% | 95.99% | +6.37 (4.76 to 7.99) |
| Equal-weight mean | 4,655 | 57.09% | 70.48% | +13.38 (12.20 to 14.49) |

We recorded **one run per model** with seed 42 and an initial batch size of six. We computed gains before rounding. Each interval uses 1,000 paired bootstrap draws over screenshots, keeping all requests for the same screenshot together. It measures variation across screenshots. Rerunning training would measure a different source of uncertainty.

[Recompute this table](results/summarize.py) from [the paired outcomes](results/paired.csv). The CSV identifies the task, domain, source image hash, selection overlap, strict hits and whether both models returned a strict drag.

### Which examples count?

We used 360 tasks to choose a checkpoint. Of the 5,492 public benchmark tasks, 837 shared a screenshot with that selection set under exact RGB comparison. Excluding those tasks left 4,655 requests across 3,383 distinct screenshots. Earlier development included error analysis on the full suite, so this comparison is retrospective.

Both models saw the same corrected WebClick boxes. Five offscreen annotations used normalized coordinates that the original loader had misread as pixels. Clipping them before scaling added five hits to each model on the full set.

The full-set means were 56.70% and 70.27%. Removing a further 22 examples with matching instruction text within a benchmark gave 57.08% and 70.50%. With a second crop on ScreenSpot-Pro only, the primary cohort means were 58.43% and 72.21%. [Detailed scores and scoring rules](results/metrics.json)

## Did the model learn more than the output format?

On DragOn, v2 corrected 257 misses and lost seven hits. Both models succeeded on 38 tasks and failed on 578. Of the 880 tasks, **677 produced a correctly formatted drag from both models**. Restricting the comparison to those actions raised the hit count from 45 to 223. The remaining difference reflects where the models placed the endpoints.

![Strict results and paired gains by domain, followed by release errors on the 677 matched drags.](figures/figB_domains_and_drags.png)

The biggest change came on spreadsheets, from 5 to 97 successes in 220 tasks. Resizing slides remained difficult at 32 of 220. All 16 domain estimates increased, although the interval for AgentBrowse includes zero.

![Six examples from the model selection set, including a slide resize both models missed.](figures/figA_real_actions.png)

These illustrations come from the selection set. The last example shows why small geometric errors matter. On a separate slider example, the predicted releases were only 0.8 source pixels apart, on opposite sides of the scoring boundary.

## What happened in a browser?

We ran 140 paired trials in Chromium across four local web apps. The grader read the resulting application state. For example, the selected cells had to match B4:E7 exactly. Three frame and instruction pairs repeat across the two suites.

![Correct actions, correct refusals, dispatches on missing targets and total successes for all four configurations.](figures/figD_chromium_140.png)

All four configurations got every visible click right. On visible drags, Base succeeded 12 times in 52 attempts and v2 succeeded 28 times. When a target was missing, correct refusals fell from 24/60 to 3/60. In the simulated toolbar, for example, we removed “Delete Workspace.” Muse-Glimmer declined. V2 clicked “Delete Branch,” and Preview approved the click. The app recorded the command without deleting anything. **Standalone v2 scored 59/140 overall, below Base at 64/140.**

An optional review adapter called Preview sees the proposed action drawn on the screenshot. It can accept, change or refuse it. Preview recovered 16 correct refusals on missing drag targets, fixed one visible drag and spoiled one. Its total of 75/140 was one below the earlier v1 blend. It still clicked in all 21 trials where the requested click target was absent.

The main benchmark scores use v2 alone. [Inspect the fixtures, grading rules and recorded trials](browser/README.md).

## Training and selection

1. **Supervised training.** Halo trained a rank-32 LoRA for 1,272 steps on 20,350 conversations. Those included 450 missing-target examples and 600 text-only examples.
2. **Offline GRPO.** We sampled six responses per prompt from the merged supervised model. Of 2,400 prompts, we reserved 80 for validation and selected 989 of the remaining 2,320 groups using spatial rewards. Halo trained a fresh rank-32 LoRA for 371 steps.
3. **Blending.** We averaged 35% base weights and 65% of the post-GRPO checkpoint in FP32 and stored the result in BF16. Selection considered multiple benchmarks and a 20-question text check. The text check therefore offers limited evidence of general ability.

On the same 120 DragOn selection tasks, the supervised and GRPO checkpoints each completed 35 drags. The blend completed 40 despite getting two fewer starts right. We cannot attribute the gain to GRPO alone.

| Checkpoint | Start correct | End correct | Both correct |
|---|---:|---:|---:|
| Muse-Glimmer | 29 | 5 | 3 |
| After SFT | 90 | 42 | 35 |
| After GRPO | 90 | 43 | 35 |
| Final blend | 88 | 46 | 40 |

Across the 360 selection tasks, the blend led by one direct hit, 208 to 207. [The full comparison](figures/figC_soup_and_cot.png) includes all eight candidates. The separate prompting experiment in panel B tested v1 only.

The [image audit](v2_zero_overlap_audit.json) covers 25,600 images across training, validation, the rollout pool and a separate abstention check. Before and after JPEG encoding, the builder excluded candidates matching an evaluation thumbnail by MD5 or within four bits of its difference hash. No accepted image matched under those tests. Related screens can still differ enough to pass.

## Runtime and platforms used

- **Modal.** We used one H200 at a time for training, weight merging, evaluation and browser inference. The recorded GRPO training stage took 12,538.9 seconds. Median v2 prediction times were 0.91 and 1.01 seconds in the two browser suites. Including Preview, dispatch and the state read brought them to 1.67 and 1.76 seconds.
- **Nebius Token Factory.** We sent [360 requests per model](results/nebius_gate360_baselines.json). On DragOn, ScreenSpot-Pro and WebClick respectively, Qwen/Qwen3.8-27B scored 18, 67 and 112 direct hits out of 120. nvidia/Nemotron-3.5-Super-VL scored 6, 36 and 104. We selected v2 on these tasks, which favors it. The hosted models used JPEGs capped at 2,048 pixels on the long edge and omitted the Muse-specific reasoning setting. Neither supplied training examples.
- **Apple M4 Pro, 24 GB.** A local IQ3_M conversion completed 120 selection examples. It scored 63 hits against 74 for BF16, took 38.7 seconds at the median and missed all six 5K examples. Both runtime and precision changed.

## Materials and versions

- [meta-models/Muse-Glimmer-30B at `1297fd7d`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) · Base model
- [mlfoundations-cua-dev/easyr1-103k-4MP-jedi-ui-vision-gta1-data-bbox-filtered-0p05 at `836cfb07`](https://huggingface.co/datasets/mlfoundations-cua-dev/easyr1-103k-4MP-jedi-ui-vision-gta1-data-bbox-filtered-0p05/tree/836cfb070e50b64bc253e4eee27724df1ec0b48a) · Training clicks
- [mlfoundations-cua-dev/agentnet-clicks at `97d22ca7`](https://huggingface.co/datasets/mlfoundations-cua-dev/agentnet-clicks/tree/97d22ca7ee3cdbf19230f3502bfa67939d858e5b) · Training clicks
- [HuggingFaceH4/ultrachat_200k at `8049631c`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) · Text replay
- [Hcompany/DragOn at `3451c1fc`](https://huggingface.co/datasets/Hcompany/DragOn/tree/3451c1fc3543c18fc3361a32bfe1f12cc69b64b5) · Training and evaluation, separate splits
- [likaixin/ScreenSpot-Pro at `210e78d3`](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa) · Evaluation
- [OS-Copilot/ScreenSpot-v2 at `5efbb1f1`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c) · Evaluation
- [Hcompany/WebClick at `9482a7d5`](https://huggingface.co/datasets/Hcompany/WebClick/tree/9482a7d5aaa8f4cd5d28d9ed0c8e0c48d20b1e4a) · Evaluation

AgentNet comes from [OpenCUA, Wang et al.](https://arxiv.org/abs/2508.09123). Each source retains its own terms. Third-party screenshots require separate attention, including those from [AutoGUI](https://huggingface.co/datasets/AutoGUI/AutoGUI-v1-702k) and [Wave UI](https://huggingface.co/datasets/agentsea/wave-ui/blob/main/LICENSE.md).

[Reproduction instructions](REPRODUCE.md) · [Competition entry](../SUBMISSION.md)

Team lead: @arihantbansal
