#!/usr/bin/env python3
"""Evaluate a Muse-Glimmer-30B proposer on the sealed GUI benchmarks.

The public Halo container can score public Hugging Face checkpoints and datasets on:
  - ScreenSpot-Pro (single-pass + optional 2-pass Zoom-and-Refine)
  - Hcompany/DragOn (desktop drag trajectories, honoring ordered=True/False)
  - Hcompany/WebClick (web click grounding)
  - OS-Copilot/ScreenSpot-v2 (desktop/web/mobile click grounding)
  - 20-item general text reasoning anti-regression guard.

Example (reproduces Base vs Glimmer-CUA-30B on the exact same data & seed):
  python competition/glimmer_cua/eval_cua.py \
      --model-path meta-models/Muse-Glimmer-30B \
      --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
      --eval-source /path/to/eval_jsonl_directory_or_hf_repo \
      --seed 42
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from importlib import import_module
from itertools import dropwhile
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.glimmer_cua import preview_utils  # noqa: E402
from competition.glimmer_cua.schema import (  # noqa: E402
    SYSTEM_UNIFIED_DIRECT,
    extract_user_channel,
    make_user_text,
    parse_action,
    score_click,
    score_drag,
)

DEFAULT_EVAL_SOURCE = "arihantbansal/glimmer-cua-eval-v2"
BENCHMARKS = ("screenspot_pro", "dragon_eval", "webclick", "screenspot_v2")
ZOOM = "screenspot_pro_zoom"
PREVIEW = "dragon_eval_preview"
TEXT_GUARD = "general_text_guard_20"
CHAT_TEMPLATE = REPO_ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
GENERATION_SUFFIX = " to=user<|message|>"
BOS_ID = 200000

GENERAL_PROBES = [
    ("Compute 17 * 24 + 13. Reply with just the number.", "421"),
    ("What is the 8th Fibonacci number (with F1=1, F2=1)? Reply with just the number.", "21"),
    ("If a train travels 180 km in 2.5 hours, what is its average speed in km/h? Reply with just the number.", "72"),
    ("What is 2^10 - 24? Reply with just the number.", "1000"),
    ("Solve for x: 3x + 7 = 34. Reply with just the number.", "9"),
    ("How many prime numbers are strictly between 10 and 30? Reply with just the number.", "6"),
    ("What is 15% of 240? Reply with just the number.", "36"),
    ("Reverse the string 'algorithm'. Reply with just the reversed word.", "mhtirogla"),
    ("What is the capital of Japan? Reply with one word.", "Tokyo"),
    ("What HTTP status code means 'Not Found'? Reply with just the number.", "404"),
    ("In Python, what does len({1, 2, 2, 3, 3, 3}) evaluate to? Reply with just the number.", "3"),
    (
        "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Reply Yes or No.",
        "Yes",
    ),
    ("What is the greatest common divisor of 48 and 18? Reply with just the number.", "6"),
    ("Convert binary 10110 to decimal. Reply with just the number.", "22"),
    ("How many bits are in 4 bytes? Reply with just the number.", "32"),
    ("What is the derivative of x^3 at x = 2? Reply with just the number.", "12"),
    ("If today is Wednesday, what day of the week is 10 days from now? Reply with one word.", "Saturday"),
    ("What is the sum of interior angles of a pentagon in degrees? Reply with just the number.", "540"),
    ("In SQL, which keyword removes duplicate rows from a SELECT result? Reply with one word.", "DISTINCT"),
    ("What is sqrt(169) + sqrt(144)? Reply with just the number.", "25"),
]


def resolve_cached_image(directory: Path, image_path: str) -> Path:
    path = Path(image_path)
    if not path.is_absolute():
        return directory / path
    if path.is_relative_to(directory) or path.is_file():
        return path
    if "images" in path.parts:
        relocated = directory.joinpath(*path.parts[path.parts.index("images") :])
        if relocated.is_file():
            return relocated
    return path


def load_eval_rows(
    eval_source: str,
    benchmarks: list[str],
    max_per_bench: int,
    *,
    token: bool | None = None,
    revision: str | None = None,
) -> dict[str, list[dict]]:
    """Load sealed eval items from either a local directory of JSONLs or a public HuggingFace dataset."""
    if not benchmarks:
        raise ValueError("--benchmarks must name at least one benchmark.")

    src_path = Path(eval_source)
    by_b: dict[str, list[dict]] = defaultdict(list)
    if src_path.is_dir():
        if revision is not None:
            raise ValueError("--eval-revision applies only to Hub datasets. Omit it for local JSONL directories.")
        for bench in benchmarks:
            jsonl = src_path / f"{bench}.jsonl"
            if not jsonl.is_file():
                raise ValueError(f"Missing benchmark {bench!r}. Add {jsonl} or remove it from --benchmarks.")
            rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            image_dir = jsonl.parent.resolve()
            for row in rows:
                if row.get("image_path"):
                    row["image_path"] = str(resolve_cached_image(image_dir, row["image_path"]))
            by_b[bench] = rows
    else:
        datasets = import_module("datasets")
        options: dict[str, bool | str] = {} if token is None else {"token": token}
        if revision is not None:
            options["revision"] = revision
        dataset = datasets.load_dataset(eval_source, split="test", **options)
        if hasattr(dataset, "cast_column"):
            dataset = dataset.cast_column("image", datasets.Image(decode=False))
        for row in dataset:
            bench = row["benchmark"]
            if bench in benchmarks:
                by_b[bench].append(dict(row))

    empty_benches = [bench for bench in benchmarks if not by_b[bench]]
    if empty_benches:
        raise ValueError(
            f"Missing or empty benchmarks in {eval_source!r}: {', '.join(empty_benches)}. "
            "Provide rows for every requested benchmark or update --benchmarks."
        )
    limit = max_per_bench if max_per_bench > 0 else None
    return {bench: by_b[bench][:limit] for bench in benchmarks}


def get_image(row: dict) -> Image.Image:
    image_module = import_module("PIL.Image")
    data = row.get("image")
    if isinstance(data, image_module.Image):
        return data.convert("RGB")
    if isinstance(data, dict):
        source = io.BytesIO(data["bytes"]) if data["bytes"] is not None else data["path"]
    else:
        source = row["image_path"]
    with image_module.open(source) as image:
        return image.convert("RGB")


def _load_exclude_ids(path: Path) -> set[str | int]:
    ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or any(type(item_id) not in (str, int) for item_id in ids):
        raise ValueError("--exclude_ids_json must contain a JSON list of string or integer item IDs.")
    return set(ids)


def _general_answer_matches(answer: str, gold: str) -> bool:
    tokens = re.findall(r"[+-]?(?:\.(?=\d))?[^\W_]+(?:[.,/][^\W_]+)*", answer.casefold())
    return bool(tokens) and tokens[-1] == gold.casefold()


def _zoom_crop_bounds(coords: list[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    side = 450.0
    x0, y0 = (max(0.0, min(1000.0 - side, coord - side / 2)) for coord in coords)
    return (
        int(x0 / 1000 * width),
        int(y0 / 1000 * height),
        int((x0 + side) / 1000 * width),
        int((y0 + side) / 1000 * height),
    )


def _map_zoom_click(coords: list[float], bounds: tuple[int, int, int, int], size: tuple[int, int]) -> list[float]:
    px0, py0, px1, py1 = bounds
    width, height = size
    rx, ry = (max(0.0, min(1000.0, coord)) / 1000.0 for coord in coords)
    return [(px0 + rx * (px1 - px0)) / width * 1000.0, (py0 + ry * (py1 - py0)) / height * 1000.0]


def _summarize_predictions(bench: str, preds: list[dict]) -> dict:
    n = len(preds)
    hits = sum(p["hit"] for p in preds)
    strict_hits = sum(p["strict_hit"] for p in preds)
    summary = {
        "n": n,
        "hits": hits,
        "strict_hits": strict_hits,
        "hit_rate": round(hits / n, 4) if n else None,
        "strict_hit_rate": round(strict_hits / n, 4) if n else None,
        "mean_dist": round(sum(p["dist"] for p in preds) / n, 4) if n else None,
        "strict_format_rate": round(sum(p["parsed"]["strict"] for p in preds) / n, 4) if n else None,
    }
    by_group = defaultdict(list)
    for p in preds:
        by_group[p["group"]].append(p)
    summary["by_group"] = {
        key: round(sum(p["hit"] for p in rows) / len(rows), 4) for key, rows in sorted(by_group.items())
    }
    summary["by_domain"] = {
        key: {
            "n": len(rows),
            "strict_hit_rate": round(sum(p["strict_hit"] for p in rows) / len(rows), 4),
            "lenient_hit_rate": summary["by_group"][key],
        }
        for key, rows in sorted(by_group.items())
    }
    summary["lenient_hit_rate"] = summary["hit_rate"]
    if bench in ("dragon_eval", PREVIEW):
        summary["start_hit_rate"] = round(sum(p["start_hit"] for p in preds) / n, 4) if n else None
        summary["end_hit_rate"] = round(sum(p["end_hit"] for p in preds) / n, 4) if n else None
    if bench == PREVIEW:
        summary["decisions"] = dict(Counter(p["decision"] for p in preds))
    return summary


def _macro_hit_rate(
    benchmarks: Sequence[str], summaries: dict[str, dict], count: Literal["hits", "strict_hits"]
) -> float | None:
    grounding = [summaries[bench] for bench in benchmarks if bench != TEXT_GUARD]
    if not grounding or any(summary["n"] == 0 for summary in grounding):
        return None
    return sum(summary[count] / summary["n"] for summary in grounding) / len(grounding)


def _report_macro(
    benchmarks: Sequence[str], summaries: dict[str, dict], *, prefix: str = ""
) -> dict[str, float | None]:
    strict = _macro_hit_rate(benchmarks, summaries, "strict_hits")
    lenient = _macro_hit_rate(benchmarks, summaries, "hits")
    rates = {
        "strict_macro_hit_rate": strict,
        "lenient_macro_hit_rate": lenient,
        "macro_hit_rate": strict,
    }
    for name, rate in rates.items():
        formatted = f"{rate:.4f}" if rate is not None else "n/a"
        sys.stdout.write(f"{prefix}{name.upper()}={formatted}\n")
    result = {name: round(rate, 4) if rate is not None else None for name, rate in rates.items()}
    return result | {
        "macro_strict_hit_rate": result["strict_macro_hit_rate"],
        "macro_lenient_hit_rate": result["lenient_macro_hit_rate"],
    }


def verify_prompt_bos(input_ids, pad_token_id: int) -> None:
    for row in input_ids.tolist():
        tokens = list(dropwhile(lambda token: token == pad_token_id, row))
        if tokens[:2] == [BOS_ID, BOS_ID]:
            raise ValueError("Muse-Glimmer prompt starts with two BOS tokens. Tokenize with add_special_tokens=False.")
        if not tokens or tokens[0] != BOS_ID or tokens.count(BOS_ID) != 1:
            raise ValueError("Expected one leading Muse-Glimmer BOS. Check the template and tokenization settings.")


def action_messages(instruction: str, task: str, *, structured_system: bool = False) -> list[dict]:
    system = SYSTEM_UNIFIED_DIRECT
    return [
        {"role": "system", "content": [{"type": "text", "text": system}] if structured_system else system},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": make_user_text(instruction, task)}],
        },
    ]


class Completion(NamedTuple):
    token_ids: list[int]
    finished: bool


class GlimmerInference:
    def __init__(self, checkpoint: str | Path, *, revision: str | None = None, preview_adapter: Path | None = None):
        self.torch = import_module("torch")
        transformers = import_module("transformers")
        options = {"token": False, **({"revision": revision} if revision else {})}
        if preview_adapter is not None:
            if not Path(checkpoint).is_dir():
                checkpoint = Path(import_module("huggingface_hub").snapshot_download(str(checkpoint), **options))
                options = {"token": False}
            if preview_adapter == Path("preview_adapter") and not preview_adapter.is_dir():
                preview_adapter = Path(checkpoint) / preview_adapter
            if not preview_adapter.is_dir():
                raise ValueError(f"Restore the Pass-2 adapter at {preview_adapter}.")

        self.processor = transformers.AutoProcessor.from_pretrained(checkpoint, **options)
        self.processor.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        eot = self.tokenizer.convert_tokens_to_ids("<|eot|>")
        self.eos_ids = sorted(
            {token for token in (eot, self.tokenizer.eos_token_id) if isinstance(token, int) and token >= 0}
        )
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=self.torch.bfloat16, device_map={"": 0}, **options
        )
        self.model.eval()
        self.has_preview = preview_adapter is not None
        if preview_adapter is not None:
            self.model = preview_utils.load_preview_adapter(
                self.model, preview_adapter, preview_utils.checkpoint_digest(Path(checkpoint))
            )

    def generate_tokens(
        self,
        messages: list[list[dict]],
        images: list[Image.Image] | None = None,
        *,
        max_new_tokens: int,
        use_preview: bool = False,
        **sampling,
    ) -> Iterator[Completion]:
        prompts = [
            self.processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) + GENERATION_SUFFIX
            for prompt in messages
        ]
        options = {"padding": True, "return_tensors": "pt", "add_special_tokens": False}
        inputs = (
            self.tokenizer(prompts, **options)
            if images is None
            else self.processor(text=prompts, images=images, **options)
        )
        verify_prompt_bos(inputs["input_ids"], self.tokenizer.pad_token_id)
        prompt_length = inputs["input_ids"].shape[-1]
        inputs = inputs.to(self.model.device)
        adapter = self.model.disable_adapter() if self.has_preview and not use_preview else nullcontext()
        with adapter, self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.eos_ids,
                pad_token_id=self.tokenizer.pad_token_id,
                **sampling,
            )
        stops = set(self.eos_ids)
        for sequence in output[:, prompt_length:].tolist():
            end = next((i for i, token in enumerate(sequence) if token in stops), len(sequence))
            yield Completion(sequence[:end], end < len(sequence))

    def decode_completion(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def complete(
        self, messages: list[list[dict]], images: list[Image.Image] | None = None, *, use_preview: bool = False
    ) -> list[str]:
        return [
            self.decode_completion(completion.token_ids)
            for completion in self.generate_tokens(
                messages, images, max_new_tokens=32 if images is None else 48, do_sample=False, use_preview=use_preview
            )
        ]


def _score_row(row: dict, action: dict) -> dict:
    score = (
        score_drag(action, row["start_bbox"], row["end_bbox"], ordered=row["ordered"])
        if row["task_type"] == "drag"
        else score_click(action, row["bbox"])
    )
    return {
        "id": row.get("id"),
        "group": row.get("group") or row.get("domain") or row.get("bucket", ""),
        "parsed": action,
        **score,
    }


def _predict(
    inference: GlimmerInference,
    rows: list[dict],
    batch_size: int,
    *,
    case: str,
    first_pass: list[dict] | None = None,
) -> list[dict]:
    predictions = [{} for _ in rows] if first_pass is None else first_pass.copy()
    start = 0
    while start < len(rows):
        stop = min(start + batch_size, len(rows))
        messages, images, jobs = [], [], []
        for index in range(start, stop):
            row = rows[index]
            task = row["task_type"]
            proposal = first_pass[index]["parsed"] if first_pass is not None else None
            if case == ZOOM and proposal["action"] != "click":
                continue
            image = get_image(row)
            size, bounds = image.size, None
            if case == ZOOM:
                bounds = _zoom_crop_bounds(proposal["coords"], size)
                if bounds[0] == bounds[2] or bounds[1] == bounds[3]:
                    continue
                image = image.crop(bounds)
            if case == PREVIEW:
                coords = proposal["coords"] if proposal["action"] == "drag" else None
                image, _ = preview_utils.render_preview(image, "drag", coords)
                prompt = preview_utils.preview_prompt(row["instruction"], "drag", cropped=False)
            else:
                prompt = action_messages(row["instruction"], task)
            messages.append(prompt)
            images.append(image)
            jobs.append((index, bounds, size, proposal))

        try:
            output = inference.complete(messages, images, use_preview=case == PREVIEW) if jobs else []
        except inference.torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
        else:
            for (index, bounds, size, proposal), raw in zip(jobs, output, strict=True):
                row = rows[index]
                if case == PREVIEW:
                    decision, action = preview_utils.resolve_preview_action(raw, "drag", proposal, size=size)
                    action = action or {"action": "invalid", "coords": [], "strict": False}
                    predictions[index] = _score_row(row, action) | {"decision": decision}
                    continue
                action = parse_action(extract_user_channel(raw)[1], expected_task=row["task_type"])
                if bounds is not None:
                    if action["action"] != "click":
                        continue
                    action["coords"] = _map_zoom_click(action["coords"], bounds, size)
                predictions[index] = _score_row(row, action)
            start = stop
            continue
        inference.torch.cuda.empty_cache()
    return predictions


def _score_text_guard(inference: GlimmerInference) -> dict:
    hits = 0
    for question, gold in GENERAL_PROBES:
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant.\n\nReasoning strength: none."},
            {"role": "user", "content": question},
        ]
        (raw,) = inference.complete([messages])
        hits += _general_answer_matches(extract_user_channel(raw)[1], gold)
    return {"n": len(GENERAL_PROBES), "acc": round(hits / len(GENERAL_PROBES), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path", "--model_id", dest="model_id", required=True, help="Public HF repo or local checkpoint."
    )
    parser.add_argument("--revision", help="Optional model Hub commit SHA.")
    parser.add_argument(
        "--eval-source",
        "--eval_source",
        default=DEFAULT_EVAL_SOURCE,
        help="Sealed JSONL directory or public HF eval dataset.",
    )
    parser.add_argument("--eval-revision", help="Optional evaluation dataset Hub commit SHA.")
    parser.add_argument("--benchmarks", default=",".join(BENCHMARKS), help="Comma-separated benchmark names.")
    parser.add_argument(
        "--max-per-bench", "--max_per_bench", type=int, default=0, help="Cap items per benchmark (0 = all)."
    )
    parser.add_argument(
        "--batch-size", "--batch_size", type=int, default=6, help="Initial inference batch size (halves on OOM)."
    )
    parser.add_argument("--zoom-pro", "--with_zoom", action="store_true", help="Score 2-pass Zoom on ScreenSpot-Pro.")
    parser.add_argument(
        "--preview-adapter",
        type=Path,
        help="Path to a local Pass-2 LoRA directory, or 'preview_adapter' to use the adapter bundled with the checkpoint.",
    )
    parser.add_argument(
        "--text-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate the 20-item general text guard.",
    )
    parser.add_argument(
        "--exclude-gate360",
        action="store_true",
        help="Keep sealed inference batches intact and omit is_gate360 rows from scores.",
    )
    parser.add_argument(
        "--exclude-ids-json",
        "--exclude_ids_json",
        type=Path,
        help="JSON list of item IDs to omit from an additional holdout report.",
    )
    parser.add_argument(
        "--add-special-tokens",
        type=str.casefold,
        choices=("false",),
        default="false",
        help="Glimmer's template supplies the single BOS.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", "--output_json", type=Path, help="Write the full JSON summary.")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1.")
    t0 = time.perf_counter()
    benches = list(dict.fromkeys(b.strip() for b in args.benchmarks.split(",") if b.strip()))
    eval_data = load_eval_rows(
        args.eval_source,
        benches,
        0 if args.exclude_gate360 else args.max_per_bench,
        token=False,
        revision=args.eval_revision,
    )
    exclude_ids = _load_exclude_ids(args.exclude_ids_json) if args.exclude_ids_json else None
    selected: dict[str, Sequence[int]] = {}
    for bench, rows in eval_data.items():
        indices: Sequence[int] = range(len(rows))
        if args.exclude_gate360:
            if any(type(row.get("is_gate360")) is not bool for row in rows):
                raise ValueError(f"Use the sealed export with boolean is_gate360 labels for every {bench!r} row.")
            indices = [i for i, row in enumerate(rows) if not row["is_gate360"]]
            if not indices:
                raise ValueError(f"--exclude-gate360 left no rows in {bench!r}.")
            if args.max_per_bench > 0:
                indices = indices[: args.max_per_bench]
                # Batch padding can affect generation, so keep the entire final batch.
                stop = (indices[-1] // args.batch_size + 1) * args.batch_size
                eval_data[bench] = rows[:stop]
        selected[bench] = indices
        if exclude_ids is not None and any(type(rows[i].get("id")) not in (str, int) for i in indices):
            raise ValueError(f"Add string or integer IDs to every {bench!r} row to use --exclude_ids_json.")

    torch = import_module("torch")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    inference = GlimmerInference(args.model_id, revision=args.revision, preview_adapter=args.preview_adapter)

    summaries = {}
    holdout_summaries = {}

    def report(bench: str, predictions: list[dict], indices: Sequence[int], started_at: float) -> None:
        preds = [predictions[i] for i in indices]
        summary = _summarize_predictions(bench, preds)
        summary["elapsed_s"] = round(time.perf_counter() - started_at, 1)
        summaries[bench] = summary
        sys.stdout.write(
            f"[{bench}] hit={summary['hit_rate']:.4f} strict={summary['strict_hit_rate']:.4f} "
            f"dist={summary['mean_dist']:.4f} (n={summary['n']})\n"
        )
        if exclude_ids is not None:
            holdout = [p for p in preds if p["id"] not in exclude_ids]
            holdout_summary = _summarize_predictions(bench, holdout)
            holdout_summaries[bench] = holdout_summary
            rate = f"{holdout_summary['hit_rate']:.4f}" if holdout else "n/a"
            sys.stdout.write(f"[{bench} holdout] hit={rate} (n={len(holdout)})\n")
        sys.stdout.flush()

    for bench, rows in eval_data.items():
        started = time.perf_counter()
        first_pass = _predict(inference, rows, args.batch_size, case=bench)
        report(bench, first_pass, selected[bench], started)
        if bench == "screenspot_pro" and args.zoom_pro:
            case = ZOOM
        elif bench == "dragon_eval" and args.preview_adapter is not None:
            case = PREVIEW
        else:
            continue
        started = time.perf_counter()
        second_pass = _predict(inference, rows, args.batch_size, case=case, first_pass=first_pass)
        report(case, second_pass, selected[bench], started)

    if args.text_guard:
        summaries[TEXT_GUARD] = _score_text_guard(inference)

    sys.stdout.write("\n")
    result = {
        "model_id": args.model_id,
        "revision": args.revision,
        "eval_source": args.eval_source,
        "eval_revision": args.eval_revision,
        "seed": args.seed,
        "add_special_tokens": False,
        "cohort": "gate360_excluded" if args.exclude_gate360 else "full",
        "n_items": sum(len(indices) for indices in selected.values()),
        **_report_macro(benches, summaries),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summaries": summaries,
    }
    enhanced = [
        ZOOM
        if bench == "screenspot_pro" and ZOOM in summaries
        else PREVIEW
        if bench == "dragon_eval" and PREVIEW in summaries
        else bench
        for bench in benches
    ]
    if enhanced != benches:
        strict = _macro_hit_rate(enhanced, summaries, "strict_hits")
        lenient = _macro_hit_rate(enhanced, summaries, "hits")
        result["enhanced_macro"] = {
            "benchmarks": enhanced,
            "strict_hit_rate": round(strict, 4) if strict is not None else None,
            "lenient_hit_rate": round(lenient, 4) if lenient is not None else None,
        }
    if exclude_ids is not None:
        result["holdout"] = {
            **_report_macro(benches, holdout_summaries, prefix="HOLDOUT_"),
            "summaries": holdout_summaries,
        }
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
