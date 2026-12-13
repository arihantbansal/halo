"""Recompute the single-pass table and paired drag counts from the archived scores."""

import csv
import sys
from pathlib import Path

import numpy as np

BENCHMARKS = ("dragon_eval", "screenspot_pro", "webclick", "screenspot_v2")
LABELS = ("DragOn", "ScreenSpot-Pro", "WebClick", "ScreenSpot-v2")


def load_pairs() -> list[dict[str, str]]:
    with Path(__file__).with_name("paired.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len({(row["benchmark"], row["id"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate benchmark item. Restore the original paired scores.")
    excluded = {row["screenshot_sha256"] for row in rows if int(row["selection_image"])}
    return [row for row in rows if row["screenshot_sha256"] not in excluded]


def gain_interval(cells: np.ndarray) -> np.ndarray:
    # Draw whole screenshots together, including every task and both models on each one.
    rng = np.random.default_rng(42)
    samples = []
    for start in range(0, 1000, 64):
        draws = rng.integers(len(cells), size=(min(64, 1000 - start), len(cells)))
        counts = cells[draws].sum(axis=1)
        samples.append(((counts[:, :, 2] - counts[:, :, 1]) / counts[:, :, 0]).mean(axis=1))
    gains = np.concatenate(samples)
    return np.percentile(gains * 100, [2.5, 97.5])


def summarize(rows: list[dict[str, str]]) -> None:
    screenshots, indices = np.unique([row["screenshot_sha256"] for row in rows], return_inverse=True)
    cells = np.zeros((len(screenshots), len(BENCHMARKS), 3), dtype=np.int32)
    for row, index in zip(rows, indices, strict=True):
        cells[index, BENCHMARKS.index(row["benchmark"])] += (1, int(row["base_hit"]), int(row["v2_hit"]))

    bounds = [gain_interval(col[col[:, 0] > 0, None, :]) for col in cells.transpose(1, 0, 2)]
    bounds.append(gain_interval(cells))
    totals = cells.sum(axis=0)
    rates = totals[:, 1:] / totals[:, :1]
    sys.stdout.write("| Benchmark | Tasks | Base | v2 | Gain in points (95% CI) |\n")
    sys.stdout.write("|---|---:|---:|---:|---:|\n")
    for label, n, (base, v2), (low, high) in zip(
        (*LABELS, "Equal-weight mean"), (*totals[:, 0], len(rows)), (*rates, rates.mean(axis=0)), bounds, strict=True
    ):
        sys.stdout.write(
            f"| {label} | {n:,} | {base:.2%} | {v2:.2%} | {(v2 - base) * 100:+.2f} ({low:.2f} to {high:.2f}) |\n"
        )

    drags = [row for row in rows if row["benchmark"] == "dragon_eval"]
    for label, subset in (
        ("All drags", drags),
        ("Both emitted a drag", [r for r in drags if int(r["both_strict_drags"])]),
    ):
        base, v2 = np.array([(int(r["base_hit"]), int(r["v2_hit"])) for r in subset]).T
        sys.stdout.write(
            f"{label} (n={len(subset)}): {base.sum()} → {v2.sum()}, {sum(v2 > base)} fixed, {sum(v2 < base)} lost\n"
        )


if __name__ == "__main__":
    summarize(load_pairs())
