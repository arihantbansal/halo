# Chromium episode audit

Run from the repository root with Python 3.12 or newer. Both commands use only the standard library.

```sh
python -m competition.glimmer_cua.browser.verify
python -m unittest competition.glimmer_cua.browser.test_episodes
```

The verifier regenerates task metadata, checks the recorded counts and prints a table from [episodes.csv](episodes.csv). It does not run inference or launch a browser. The tests grade two examples using excerpts from the original DOM states.

## What each row represents

Each `(suite, id)` pairs base, v1 soup50, v2 and v2 with Preview on the same instruction and before-frame PNG. The three runs agreed on the recorded SHA-256 for each row. The CSV retains one hash per row and omits the images. The 140 episodes cover 131 distinct frames and 137 distinct frame/instruction pairs. Three Split Pane pairs repeat across seeds.

Default-60 (seed 927614) uses normal, shifted and target-removed variants of 20 tasks. Stress-80 (seed 133742) adds a shifted-and-removed variant. Both ran on Chromium 159.0.8154.6. [apps.py](apps.py) supplies the four offline apps. [episodes.py](episodes.py) generates each task, viewport and HTML via `generate_episodes(seed, variant_mode)` and `Episode.html()`.

The v2 columns record the proposal before review. Where Preview changed the action, the runner dispatched the proposal in a fresh instance of the same fixture to score it separately. The preview columns record the final action and outcome. A blank action means invalid output. Coordinates use the normalized 0–1000 grid.

## Scoring

- **Present** and **Drags** count successes on present targets and the present drag subset. The DOM grader requires the correct action and starting element, then checks the change in app state. A range selection must match exactly. A slider must move from its thumb to within 4% of its full range from the requested value.
- **Not found** counts `not_found()` with unchanged state on removed targets. **Dispatched** counts actual clicks or drags on those episodes. **Clicks** restricts that count to removed click targets. **Decoys** counts hits on the designated lookalike. Invalid outputs earn no credit.
- **Preview repairs and losses** count changes in success on the same row. The timing columns cover v2 prediction, the additional review, and the total including DOM dispatch and state read. All exclude page setup and artifact export.
