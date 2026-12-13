"""Mine grouped Glimmer-CUA v2 rollouts for Halo offline GRPO."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from pathlib import Path
from statistics import fmean, pvariance
from tempfile import TemporaryDirectory
from time import perf_counter

from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as DatasetImage

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.glimmer_cua import schema  # noqa: E402
from competition.glimmer_cua.build_dataset import artifact_lock, read_jsonl  # noqa: E402
from competition.glimmer_cua.eval_cua import CHAT_TEMPLATE, GlimmerInference, action_messages, get_image  # noqa: E402

CANDIDATES = "grpo_v2_candidates.jsonl"
ROLLOUT_MANIFEST = "grpo_v2_candidates_manifest.json"
VAL_RESERVE = "grpo_val_reserved_ids.json"
DRAG_QUOTAS = {"slide_resize": 350, "text_highlight": 350, "sheet": 250, "slider": 250}
CLICK_QUOTA = 1200
SMALL_TARGET = 0.004
GROUP_SIZE = 6
TRAIN_GROUPS = 1200
MIN_TRAIN_GROUPS = 400
VAL_GROUPS = 80
STRATA = ("click", *DRAG_QUOTAS)
FULL_PROMPTS = CLICK_QUOTA + sum(DRAG_QUOTAS.values())
MIN_REWARD_SPREAD = 0.05
ROLLOUT_COMMIT_INTERVAL = 100
REWARD_VERSION = "v2-strict-drag-penalty-spread-0.05"
SAMPLING = {"max_new_tokens": 32, "do_sample": True, "temperature": 0.90, "top_p": 0.95}
SIGMA = 0.025


@dataclass
class RolloutGroup:
    row: dict
    stratum: str
    strict_hits: int

    @property
    def spread(self) -> float:
        rewards = self.row["rewards"]
        return round(max(rewards) - min(rewards), 4)

    @property
    def priority(self) -> tuple[int, float]:
        tier = 2 if 0 < self.strict_hits < GROUP_SIZE else int(self.strict_hits == GROUP_SIZE)
        return tier, pvariance(self.row["rewards"])


@dataclass
class RolloutAttempt:
    group: RolloutGroup | None
    attempts: int


def _stratum(row: dict) -> str:
    return row["domain"] if row["task_type"] == "drag" else "click"


def sample_prompts(pool: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    buckets = {name: [] for name in STRATA}
    seen = set()
    for row in pool:
        image = row["image_path"]
        if image in seen:
            raise ValueError(f"Duplicate GRPO image {image}. Rebuild the v2 GRPO pool with distinct screenshots.")
        seen.add(image)
        if row["task_type"] in ("click", "drag"):
            stratum = _stratum(row)
            if stratum in buckets:
                buckets[stratum].append(row)

    clicks = buckets["click"]
    if len(clicks) < CLICK_QUOTA:
        raise ValueError(f"The v2 pool provides {len(clicks)} desktop clicks. Supply at least {CLICK_QUOTA}.")
    small = [row for row in clicks if row["area_frac"] < SMALL_TARGET]
    normal = [row for row in clicks if row["area_frac"] >= SMALL_TARGET]
    small_count = min(len(small), max(3 * CLICK_QUOTA // 4, CLICK_QUOTA - len(normal)))
    clicks = rng.sample(small, small_count) + rng.sample(normal, CLICK_QUOTA - small_count)
    rng.shuffle(clicks)
    sampled = {"click": clicks}
    for domain, quota in DRAG_QUOTAS.items():
        if len(buckets[domain]) < quota:
            raise ValueError(f"DragOn {domain} provides {len(buckets[domain])} rows. Supply at least {quota}.")
        sampled[domain] = rng.sample(buckets[domain], quota)

    per_stratum = VAL_GROUPS // len(STRATA)
    validation = [row for rows in sampled.values() for row in rows[:per_stratum]]
    mining = [row for rows in sampled.values() for row in rows[per_stratum:]]
    rng.shuffle(validation)
    rng.shuffle(mining)
    return validation, mining


def pool_row_id(row: dict) -> str:
    # v2 click rows have no source ID and DragOn IDs are scoped to their source.
    return row["md5"]


def reserved_prompts(pool: list[dict], rng: random.Random, *, reserve: Path) -> tuple[list[dict], list[dict]]:
    """Persist the original seeded validation split before either job uses the pool."""
    validation, mining = sample_prompts(pool, rng)
    ids = sorted(pool_row_id(row) for row in validation)
    pool_ids = {pool_row_id(row) for row in pool}
    if len(ids) != VAL_GROUPS or len(pool_ids) != len(pool):
        raise ValueError("The GRPO pool must contain unique screenshot IDs and a balanced 80-row reserve.")
    if reserve.is_file():
        if json.loads(reserve.read_text(encoding="utf-8")) != ids:
            raise ValueError(f"{reserve} does not match the seeded validation split for this GRPO pool.")
    else:
        with TemporaryDirectory(prefix=".grpo-reserve-", dir=reserve.parent) as work:
            staged = Path(work) / reserve.name
            staged.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
            staged.replace(reserve)
    return validation, mining


def sharp_reward(action: dict, row: dict) -> tuple[bool, float]:
    def endpoint(x: float, y: float, bbox: list[float]) -> tuple[bool, float]:
        hit = schema.point_in_bbox(x, y, bbox)
        closeness = math.exp(-schema.dist_to_bbox_norm(x, y, bbox) / SIGMA)
        return hit, closeness

    task = row["task_type"]
    if action["action"] != task:
        return False, 0.0 if task == "drag" else -0.25
    if task == "click":
        x, y = action["coords"]
        bbox = row["bbox"]
        hit, closeness = endpoint(x, y, bbox)
        reward = 0.70 * closeness
        if hit:
            cx, cy = schema.bbox_center(bbox)
            half_width = max(1.0, bbox[2] - bbox[0]) / 2
            half_height = max(1.0, bbox[3] - bbox[1]) / 2
            relative_distance = math.hypot((x - cx) / half_width, (y - cy) / half_height)
            center_bonus = max(0.0, 1.0 - 0.5 * relative_distance)
            reward = 0.90 + 0.10 * center_bonus
        return hit and action["strict"], round(reward - (0.0 if action["strict"] else 0.15), 4)

    x1, y1, x2, y2 = action["coords"]
    start, end = row["start_bbox"], row["end_bbox"]

    def drag_reward(first: list[float], second: list[float]) -> tuple[float, bool]:
        start_hit, start_closeness = endpoint(x1, y1, first)
        end_hit, end_closeness = endpoint(x2, y2, second)
        both_hit = start_hit and end_hit
        reward = (
            0.35 * both_hit + 0.15 * start_hit + 0.35 * end_hit + 0.15 * (0.3 * start_closeness + 0.7 * end_closeness)
        )
        return reward, both_hit

    reward, hit = drag_reward(start, end)
    if not row["ordered"]:
        reward, hit = max((reward, hit), drag_reward(end, start))
    return hit and action["strict"], round(min(1.0, reward) * (1.0 if action["strict"] else 0.5), 4)


def mine_groups(groups: list[RolloutGroup]) -> tuple[list[RolloutGroup], list[RolloutGroup]]:
    ranked = sorted(
        (group for group in groups if group.spread >= MIN_REWARD_SPREAD), key=lambda g: g.priority, reverse=True
    )
    hits = [group for group in ranked if group.strict_hits]
    drag_hits = sum(group.stratum != "click" for group in hits)
    # If H drags have a hit, at most floor(15*H/85) misses fit the 15% cap.
    drag_miss_limit = drag_hits * 15 // 85
    eligible = hits.copy()
    for group in ranked[len(hits) :]:
        if group.stratum == "click":
            eligible.append(group)
        elif drag_miss_limit:
            eligible.append(group)
            drag_miss_limit -= 1
    return eligible[:TRAIN_GROUPS], eligible


def _save_dataset(output: Path, splits: dict[str, list[RolloutGroup]]) -> None:
    dataset = DatasetDict(
        {
            name: Dataset.from_list([group.row for group in groups]).cast_column("images", Sequence(DatasetImage()))
            for name, groups in splits.items()
        }
    )
    with TemporaryDirectory(prefix=".offline-grpo-", dir=output.parent) as temp:
        stage, previous = Path(temp) / "dataset", Path(temp) / "previous"
        dataset.save_to_disk(str(stage))
        if output.exists():
            output.rename(previous)
        try:
            stage.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _rollout_manifest(checkpoint: Path, pool: Path, seed: int) -> dict:
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        if not names or any(name != Path(name).name for name in names):
            raise ValueError(f"Invalid weight map in {index}. Finish the Stage 1 merge before rollouts.")
        weight_files = [index, *(checkpoint / shard for shard in names)]
    else:
        weight_files = [checkpoint / "model.safetensors"]
    if (checkpoint / "adapter_config.json").exists() or any(
        not path.is_file() or path.stat().st_size <= 0 for path in weight_files
    ):
        raise ValueError(f"Supply a complete, merged SFT checkpoint at {checkpoint}.")
    return {
        "checkpoint_files": {
            path.name: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in weight_files
        },
        "checkpoint_index_sha256": _sha256(index) if index.is_file() else None,
        "pool_sha256": _sha256(pool),
        "reward_version": REWARD_VERSION,
        "sampling": SAMPLING | {"seed": seed, "group_size": GROUP_SIZE, "add_special_tokens": False},
        "chat_template_sha256": _sha256(CHAT_TEMPLATE),
        "processor_assets_sha256": {
            path.name: _sha256(path)
            for pattern in ("*tokenizer*.json", "*processor*.json", "config.json")
            for path in checkpoint.glob(pattern)
        },
    }


def _replace_with_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with TemporaryDirectory(prefix=".grpo-cache-", dir=path.parent) as temp:
        stage = Path(temp) / path.name
        with stage.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        stage.replace(path)


def _load_candidates(cache_dir: Path, manifest: dict, *, skip_rollouts: bool) -> dict[str, RolloutAttempt]:
    manifest_path = cache_dir / ROLLOUT_MANIFEST
    candidates_path = cache_dir / CANDIDATES
    if (
        manifest_path.is_file()
        and json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
        and candidates_path.is_file()
    ):
        return {
            item["image_path"]: RolloutAttempt(
                RolloutGroup(**item["group"]) if item["group"] is not None else None, item["attempts"]
            )
            for item in read_jsonl(candidates_path)
        }
    if skip_rollouts:
        raise ValueError("No rollout cache matches the merged SFT weights, pool and reward version. Rerun rollouts.")
    _replace_with_jsonl(candidates_path, [])
    _replace_with_jsonl(manifest_path, [manifest])
    return {}


def _commit_candidates(path: Path, candidates: dict[str, RolloutAttempt]) -> None:
    records = ({"image_path": path, **asdict(attempt)} for path, attempt in candidates.items())
    _replace_with_jsonl(path, records)


def _sample_group(inference: GlimmerInference, row: dict) -> RolloutGroup | None:
    task = row["task_type"]
    prompt = action_messages(row["instruction"], task, structured_system=True)
    image = get_image(row)
    responses = []
    for _ in range(3):
        samples = inference.generate_tokens(
            [prompt], [image], num_return_sequences=GROUP_SIZE - len(responses), **SAMPLING
        )
        for completion in samples:
            if not completion.finished:
                continue
            text = inference.decode_completion(completion.token_ids)
            if text.strip() and inference.tokenizer.encode(text, add_special_tokens=False) == completion.token_ids:
                responses.append(text)
        if len(responses) == GROUP_SIZE:
            break
    else:
        return None

    hits, rewards = zip(
        *(
            sharp_reward(schema.parse_action(schema.extract_user_channel(text)[1], expected_task=task), row)
            for text in responses
        ),
        strict=True,
    )
    return RolloutGroup(
        {
            "prompt": prompt,
            "completions": [
                [{"role": "assistant", "content": [{"type": "text", "text": text}]}] for text in responses
            ],
            "rewards": list(rewards),
            "images": [row["image_path"]],
        },
        _stratum(row),
        sum(hits),
    )


def _run_rollouts(
    checkpoint: Path,
    cache_path: Path,
    seed: int,
    plan: list[dict],
    validation: list[dict],
    mining: list[dict],
    candidates: dict[str, RolloutAttempt],
) -> None:
    seeds = {row["image_path"]: seed + index for index, row in enumerate(plan)}
    pending = [
        row for row in validation if (attempt := candidates.get(row["image_path"])) is None or attempt.group is None
    ]
    pending.extend(row for row in mining if row["image_path"] not in candidates)
    if not pending:
        return
    inference = GlimmerInference(checkpoint)
    dirty = False
    try:
        for index, row in enumerate(pending, start=1):
            path = row["image_path"]
            previous = candidates.get(path)
            attempts = previous.attempts if previous is not None else 0
            inference.torch.manual_seed(seeds[path] + attempts * FULL_PROMPTS)
            candidates[path] = RolloutAttempt(_sample_group(inference, row), attempts + 1)
            dirty = True
            if index % ROLLOUT_COMMIT_INTERVAL == 0 or index == len(pending):
                _commit_candidates(cache_path, candidates)
                dirty = False
                sys.stdout.write(f"Saved {index}/{len(pending)} new GRPO rollout prompts to {cache_path}\n")
                sys.stdout.flush()
    finally:
        if dirty:
            _commit_candidates(cache_path, candidates)


def _counts(strata: Iterable[str]) -> dict:
    counts = Counter(strata)
    return {
        "total": counts.total(),
        "click": counts["click"],
        "drag": sum(counts[domain] for domain in DRAG_QUOTAS),
        "drag_by_domain": {domain: counts[domain] for domain in DRAG_QUOTAS},
    }


def build_offline_dataset(
    checkpoint: Path,
    pool: Path,
    output: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    skip_rollouts: bool = False,
    pilot_prompts: int = 0,
) -> dict:
    start = perf_counter()
    checkpoint, pool, output, cache_dir = (path.resolve() for path in (checkpoint, pool, output, cache_dir))
    if pilot_prompts < 0 or pilot_prompts > FULL_PROMPTS:
        raise ValueError(f"--pilot-prompts must be between 0 and {FULL_PROMPTS}.")
    if output.is_relative_to(checkpoint) or any(path.is_relative_to(output) for path in (checkpoint, pool, cache_dir)):
        raise ValueError("--output-dir must be separate from the checkpoint, pool and rollout cache.")
    with ExitStack() as locks:
        for directory in sorted({pool.parent, cache_dir, output.parent}):
            locks.enter_context(artifact_lock(directory))
        if output.exists() and not (output / "dataset_dict.json").is_file():
            raise FileExistsError(f"{output} is occupied. Choose a dedicated directory for the offline DatasetDict.")
        manifest = _rollout_manifest(checkpoint, pool, seed)
        pool_rows = read_jsonl(pool)
        for row in pool_rows:
            row["image_path"] = str((pool.parent / row["image_path"]).resolve())
        rng = random.Random(seed)
        validation, mining = reserved_prompts(pool_rows, rng, reserve=cache_dir / VAL_RESERVE)
        plan = validation + mining
        if pilot_prompts:
            n_validation = min(VAL_GROUPS, pilot_prompts // 2)
            validation, mining = validation[:n_validation], mining[: pilot_prompts - n_validation]
        selected = validation + mining
        candidates = _load_candidates(cache_dir, manifest, skip_rollouts=skip_rollouts)
        if skip_rollouts and any(row["image_path"] not in candidates for row in selected):
            raise ValueError("The matching rollout cache is incomplete. Rerun without --skip-rollouts to resume it.")
        if not skip_rollouts:
            _run_rollouts(checkpoint, cache_dir / CANDIDATES, seed, plan, validation, mining, candidates)

        def valid_groups(rows: list[dict]) -> list[RolloutGroup]:
            return [group for row in rows if (group := candidates[row["image_path"]].group) is not None]

        train, eligible = mine_groups(valid_groups(mining))
        test = valid_groups(validation)
        rng.shuffle(train)
        ready = not pilot_prompts and len(train) >= MIN_TRAIN_GROUPS and len(test) == VAL_GROUPS
        stats = {
            "sampled": _counts(_stratum(row) for row in selected),
            "rejected_completion_groups": _counts(
                _stratum(row) for row in selected if candidates[row["image_path"]].group is None
            ),
            "eligible": _counts(group.stratum for group in eligible),
            "splits": {
                "train": _counts(group.stratum for group in train)
                | {"drag_all_strict_miss": sum(group.stratum != "click" and not group.strict_hits for group in train)},
                "test": _counts(group.stratum for group in test),
            },
            "small_clicks": sum(row["area_frac"] < SMALL_TARGET for row in selected if row["task_type"] == "click"),
            "validation_below_min_spread": sum(group.spread < MIN_REWARD_SPREAD for group in test),
            "status": "ready" if ready else ("pilot" if pilot_prompts else "insufficient_clean_groups"),
            "elapsed_s": round(perf_counter() - start, 1),
        }
        sys.stdout.write(f"GRPO rollout yield {json.dumps(stats)}\n")
        sys.stdout.flush()
        if ready:
            # Keep reserved prompts in validation and give near-tied groups zero rank signal.
            test = [
                group
                if group.spread >= MIN_REWARD_SPREAD
                else replace(group, row=group.row | {"rewards": [fmean(group.row["rewards"])] * GROUP_SIZE})
                for group in test
            ]
            _save_dataset(output, {"train": train, "test": test})
        elif not pilot_prompts:
            raise RuntimeError(
                f"Saved rollouts to {cache_dir / CANDIDATES}. GRPO needs at least {MIN_TRAIN_GROUPS} training groups "
                f"and {VAL_GROUPS} validation groups to start."
            )
        return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-merged-dir", "--sft_merged_dir", type=Path, required=True)
    parser.add_argument("--pool-jsonl", "--pool_jsonl", type=Path, required=True)
    parser.add_argument(
        "--output-dir", "--output_dir", type=Path, required=True, help="Destination of the HF DatasetDict."
    )
    parser.add_argument(
        "--cache-dir", type=Path, help="Rollout cache and reserve directory (defaults to the pool's parent)."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-rollouts", action="store_true", help="Export a matching completed rollout cache without generation."
    )
    parser.add_argument(
        "--pilot-prompts", type=int, default=0, help="Sample a limited subset without exporting a training dataset."
    )
    args = parser.parse_args()
    build_offline_dataset(
        args.sft_merged_dir,
        args.pool_jsonl,
        args.output_dir,
        args.cache_dir or args.pool_jsonl.parent,
        seed=args.seed,
        skip_rollouts=args.skip_rollouts,
        pilot_prompts=args.pilot_prompts,
    )


if __name__ == "__main__":
    main()
