# Glimmer-CUA-30B

We asked Muse-Glimmer to select B4 through E7. It grabbed an extra row, turning 16 cells into 20. After post-training with Halo, Glimmer-CUA v2 stopped at E7.

![Illustration of the recorded spreadsheet selections. Muse-Glimmer includes row 8. Glimmer-CUA v2 stops at row 7.](figures/spreadsheet.png)

[Research report](REPORT.md) · [Reproduce the results](REPRODUCE.md) · [Browser trials](browser/README.md) · [Competition entry](../SUBMISSION.md)

## What the model does

Glimmer-CUA plays a “System 1” role. A planner supplies a screenshot, a request and the action type (click or drag). The model writes one action, token by token, without a written chain of thought. For the spreadsheet above it returned `drag(178, 340, 399, 444)`. Coordinates run from 0 to 1000 along each axis, starting at the upper left.

The model can also return `click(x, y)` or `not_found()`. Verify that the target exists before acting. On 80 browser trials with a visible target, successes rose from 40 to 56. On 60 trials with the target missing, **correct refusals fell from 24 to 3**. [Compare all four browser runs](REPORT.md#what-happened-in-a-browser).

## How much better was its aim?

| Benchmark | Tasks | Muse-Glimmer | Glimmer-CUA v2 |
|---|---:|---:|---:|
| DragOn | 880 | 5.11% | **33.52%** |
| ScreenSpot-Pro | 1,458 | 49.04% | **60.43%** |
| WebClick | 1,045 | 84.59% | **91.96%** |
| ScreenSpot-v2 | 1,272 | 89.62% | **95.99%** |
| Equal-weight mean | 4,655 | 57.09% | **70.48%** |

Each benchmark gets one vote. We excluded exact screenshot matches to the 360 tasks used for model selection. These are single-pass results from one saved greedy run. [Check the paired scores and uncertainty](REPORT.md#how-we-scored-the-models).

A drag counts only when both endpoints land in their target boxes. On the 677 tasks where both models already returned a well-formed drag, the number of hits rose from **45 to 223**.

## Check the numbers locally

From the repository root, with Python and NumPy installed, run

```sh
python competition/glimmer_cua/results/summarize.py
python -m competition.glimmer_cua.browser.verify
```

These commands aggregate the recorded outcomes on CPU. The [GPU instructions](REPRODUCE.md) cover fresh inference, supervised fine-tuning, offline GRPO and the final weight blend.

Built for the White Circle Halo Competition, Meta post-training track (`ft-meta`). Team lead: @arihantbansal
