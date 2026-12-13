"""Check the recorded Chromium episodes against the task generator and recount the paired outcomes."""

import csv
import re
import sys
from pathlib import Path
from statistics import median
from typing import get_args

from .episodes import Action, Episode, Outcome, generate_episodes

SUITES = (("Default-60", 927614, "default"), ("Stress-80", 133742, "stress"))
MODELS = ("base", "soup50", "v2", "preview")
# Archived counts per suite and model, in table order.
EXPECTED = (
    ((18, 4, 8, 8, 5, 4), (27, 13, 7, 13, 6, 8), (27, 13, 1, 19, 7, 14), (28, 14, 7, 13, 7, 8)),
    ((22, 8, 16, 18, 10, 9), (29, 15, 13, 27, 12, 17), (29, 15, 2, 38, 14, 28), (28, 14, 12, 28, 14, 18)),
)


def verify_row(row: dict[str, str], episode: Episode) -> None:
    fields = {
        "id": episode.id,
        "app": episode.task.app,
        "task_kind": episode.task.action_kind,
        "instruction": episode.task.instruction,
        "variant": episode.variant,
        "target_present": str(episode.target_present).lower(),
    }
    if any(row[k] != v for k, v in fields.items()) or not re.fullmatch("[0-9a-f]{64}", row["frame_sha256"]):
        raise ValueError(f"Restore the metadata and before-frame hash for {episode.id}.")
    for model in MODELS:
        text = row[f"{model}_action"]
        action = Action.parse(text)
        outcome = row[f"{model}_outcome"]
        if (
            outcome not in get_args(Outcome)
            or (action is None and (text or outcome != "invalid_action"))
            or (action is not None and action.kind not in (episode.task.action_kind, "not_found"))
            or (not episode.target_present and (text == "not_found()") != (outcome == "success"))
        ):
            raise ValueError(f"Check the recorded {model} action and outcome for {episode.id}.")


def summarize(suite: str, rows: list[dict[str, str]]) -> tuple:
    present = [r for r in rows if r["target_present"] == "true"]
    removed = [r for r in rows if r["target_present"] == "false"]
    drags = [r for r in present if r["task_kind"] == "drag"]
    clicks = [r for r in removed if r["task_kind"] == "click"]
    totals = (len(present), len(drags), len(removed), len(removed), len(clicks), len(removed))
    results = []
    for model in MODELS:
        outcome, action = f"{model}_outcome", f"{model}_action"
        counts = (
            sum(r[outcome] == "success" for r in present),
            sum(r[outcome] == "success" for r in drags),
            sum(r[outcome] == "success" for r in removed),
            sum(r[action] not in ("", "not_found()") for r in removed),
            sum(r[action].startswith("click(") for r in clicks),
            sum(r[outcome] == "decoy_wrong_action" for r in removed),
        )
        results.append(counts)
        cells = "".join(f"{n}/{total}".rjust(11) for n, total in zip(counts, totals, strict=True))
        sys.stdout.write(f"{suite:11} {model:8}{cells}\n")
    return tuple(results)


def main() -> None:
    with Path(__file__).with_name("episodes.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    sys.stdout.write("Suite       Model       Present      Drags  Not found Dispatched     Clicks     Decoys\n")
    for (suite, seed, mode), expected in zip(SUITES, EXPECTED, strict=True):
        subset = [r for r in rows if r["suite"] == suite]
        for row, episode in zip(subset, generate_episodes(seed, mode), strict=True):
            verify_row(row, episode)
        if summarize(suite, subset) != expected:
            raise ValueError(f"Counts differ from the recorded {suite} run. Check the episode outcomes.")
        prediction = median(float(r["v2_ms"]) for r in subset)
        reviewed = median(float(r["v2_ms"]) + float(r["preview_ms"]) for r in subset)
        total = median(float(r["total_ms"]) for r in subset)
        sys.stdout.write(f"Median ms for v2 {prediction:.0f}, with review {reviewed:.0f}, with dispatch {total:.0f}\n")
    if len(rows) != 140:
        raise ValueError("Expected 140 paired rows. Check the suite names and episode IDs.")
    summarize("Pooled", rows)
    repairs = sum(r["v2_outcome"] != "success" and r["preview_outcome"] == "success" for r in rows)
    losses = sum(r["v2_outcome"] == "success" and r["preview_outcome"] != "success" for r in rows)
    frames = {r["frame_sha256"] for r in rows}
    pairs = {(r["frame_sha256"], r["instruction"]) for r in rows}
    sys.stdout.write(
        f"Preview repaired {repairs} and lost {losses}. Distinct frames {len(frames)}, pairs {len(pairs)}.\n"
    )


if __name__ == "__main__":
    main()
