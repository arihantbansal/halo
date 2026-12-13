"""Build and audit the Glimmer-CUA v2 training datasets."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import math
import random
import re
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import batched, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetDict, Sequence, Value, load_dataset, load_from_disk
from datasets import Image as DatasetImage
from huggingface_hub import hf_hub_download
from PIL import Image
from pyarrow import ipc, parquet

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.glimmer_cua import schema  # noqa: E402
from competition.glimmer_cua.eval_cua import DEFAULT_EVAL_SOURCE, resolve_cached_image  # noqa: E402

RAW = "sft_v2_raw.jsonl"
AUDIT = "v2_zero_overlap_audit.json"
SFT_DICT = "sft_v2_dict"
GRPO = "grpo_pool_v2.jsonl"
ABSTENTION = "abstention_holdout_100.jsonl"
SPLIT_TOTALS = {"sft_train": 20350, "sft_val": 700, "grpo_pool": 5500, "abstention": 100}

COLLECTION_VERSION = 2
IMAGE_BATCH_SIZE = 16
EVAL_MAX_HAMMING = 4
EVAL_ITEMS = {
    "screenspot_pro": 1581,
    "dragon_eval": 1000,
    "webclick": 1639,
    "screenspot_v2": 1272,
}
EVAL_UNIQUE_IMAGES = 3731
CLICK_QUOTAS = {"sft_train": 6000, "sft_val": 300, "grpo_pool": 2500}
DRAG_QUOTAS = {
    "slide_resize": (3000, 100, 900),
    "text_highlight": (3000, 100, 900),
    "sheet": (2000, 100, 600),
    "slider": (2000, 100, 600),
}
CLICK_CROPS = 2400
DRAG_CROPS = {"slide_resize": 300, "text_highlight": 300, "sheet": 300}
ABSTENTION_TRAIN = 450
ABSTENTION_PER_CELL = 25
CLICK_HOLDOUT_RESERVE = 200
REPLAY_ROWS = 600
SMALL_BOX = 0.004
CLICK_REPOS = {
    "easyr1": (
        "mlfoundations-cua-dev/easyr1-103k-4MP-jedi-ui-vision-gta1-data-bbox-filtered-0p05",
        "train/data-{:05d}-of-00063.arrow",
        63,
    ),
    "agentnet": (
        "mlfoundations-cua-dev/agentnet-clicks",
        "data/train-{:05d}-of-00162.parquet",
        162,
    ),
}
DRAGON_REPO = "Hcompany/DragOn"
REPLAY_REPO = "HuggingFaceH4/ultrachat_200k"
TRAIN_SOURCE_REVISIONS = {
    CLICK_REPOS["easyr1"][0]: "836cfb070e50b64bc253e4eee27724df1ec0b48a",
    CLICK_REPOS["agentnet"][0]: "97d22ca7ee3cdbf19230f3502bfa67939d858e5b",
    DRAGON_REPO: "3451c1fc3543c18fc3361a32bfe1f12cc69b64b5",
    REPLAY_REPO: "8049631c405ae6576f93f445c6b8166f76f5505a",
}
SOURCES = (*CLICK_REPOS, *(f"dragon_{domain}" for domain in DRAG_QUOTAS))
NOISY_SOURCE = re.compile(
    r"seeclick|uground|pixmo|cell_|edge|corner|doc_images|hard_negative|ui[-_]?vision|screenspot|webclick|dragon",
    re.IGNORECASE,
)
TAG_FIELD = re.compile(r"source|subset|dataset|domain|task|split|tag|^image_path$", re.IGNORECASE)
CHANNEL_MARKER = re.compile(r"<\|[\w-]+\|>")


def write_status(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


@contextmanager
def artifact_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".glimmer-cua.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another Glimmer-CUA process is writing {directory}. Wait for it or use another directory."
            ) from exc
        yield


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def rgb_on_white(image):
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image if image.mode == "RGB" else image.convert("RGB")


def fingerprint(rgb) -> tuple[str, int]:
    md5 = hashlib.md5(rgb.resize((64, 64)).tobytes(), usedforsecurity=False).hexdigest()
    gray = rgb.convert("L").resize((9, 8)).tobytes()
    dhash = 0
    for row in range(0, 72, 9):
        for col in range(row, row + 8):
            dhash = (dhash << 1) | (gray[col] > gray[col + 1])
    return md5, dhash


class EvalBlocklist:
    def __init__(self, hashes: dict[bytes, tuple[str, int]]):
        self.eval_sha256 = set(hashes)
        self.eval_md5_set = {md5 for md5, _ in hashes.values()}
        self.eval_dhashes = np.array([dhash for _, dhash in hashes.values()], dtype=np.uint64)

    def is_eval_overlap(self, md5: str, dhash64: int) -> bool:
        if md5 in self.eval_md5_set:
            return True
        distances = np.bitwise_count(self.eval_dhashes ^ np.uint64(dhash64))
        return bool(np.any(distances <= EVAL_MAX_HAMMING))


def hash_file(path: Path) -> tuple[bytes, tuple[str, int]]:
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        return hashlib.sha256(data).digest(), fingerprint(rgb_on_white(image))


def cache_eval_images(root: Path, source: str) -> None:
    """Materialize the sealed test split using its original image bytes."""
    dataset = load_dataset(source, split="test", token=False)
    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sealed-", dir=root.parent) as temp:
        staged = Path(temp) / "eval"
        images = staged / "images"
        images.mkdir(parents=True)
        rows = {bench: [] for bench in EVAL_ITEMS}
        for row in dataset:
            image = row.pop("image")
            data = image["bytes"]
            if not data:
                raise ValueError("The sealed evaluation dataset must embed every screenshot.")
            relative = Path("images") / hashlib.sha256(data).hexdigest()
            image_path = staged / relative
            if not image_path.exists():
                image_path.write_bytes(data)
            rows[row["benchmark"]].append(row | {"image_path": relative.as_posix()})
        for bench, items in rows.items():
            write_jsonl(staged / f"{bench}.jsonl", items)
        load_eval_blocklist(staged)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"{root} is not empty. Use an empty directory for the sealed cache.")
        staged.replace(root)


def load_eval_blocklist(eval_dir: Path) -> EvalBlocklist:
    eval_dir = eval_dir.resolve()
    paths = set()
    for benchmark, expected in EVAL_ITEMS.items():
        manifest = eval_dir / f"{benchmark}.jsonl"
        rows = read_jsonl(manifest)
        if len(rows) != expected:
            raise ValueError(f"{manifest} has {len(rows)} rows. Restore all {expected} sealed rows before building.")
        for row in rows:
            path = resolve_cached_image(eval_dir, row["image_path"]).resolve()
            if not path.is_relative_to(eval_dir):
                raise ValueError(f"Sealed image {path} is outside {eval_dir}. Restore the cached eval manifest.")
            paths.add(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        unique = dict(pool.map(hash_file, sorted(paths)))
    if len(unique) != EVAL_UNIQUE_IMAGES:
        raise ValueError(f"Found {len(unique)} unique eval files. Restore the sealed set of {EVAL_UNIQUE_IMAGES}.")
    return EvalBlocklist(unique)


@dataclass(frozen=True)
class ImageIdentity:
    original: tuple[str, int]
    jpeg: tuple[str, int]

    def keys(self) -> tuple[tuple[str, str | int], ...]:
        return tuple(key for md5, dhash in (self.original, self.jpeg) for key in (("md5", md5), ("dhash", dhash)))


@dataclass(frozen=True)
class PreparedImage:
    identity: ImageIdentity
    jpeg: bytes
    size: tuple[int, int]


class ImageStore:
    """Check and store image candidates using a registry shared across sources and splits."""

    def __init__(self, root: Path, blocklist: EvalBlocklist):
        self.root = root
        self.blocklist = blocklist
        self.owners: dict[tuple[str, str | int], str] = {}
        self.rejected: Counter[tuple[str, str, str]] = Counter()
        self.lock = Lock()

    def reject(self, source: str, reason: str, variant: str = "full") -> None:
        with self.lock:
            self.rejected[source, variant, reason] += 1

    def prepare(self, rgb, source: str, variant: str) -> PreparedImage | None:
        original = fingerprint(rgb)
        if self.blocklist.is_eval_overlap(*original):
            self.reject(source, "eval_pre_jpeg", variant)
            return None
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=92)
        with Image.open(out) as jpeg:
            saved = fingerprint(jpeg)
        if self.blocklist.is_eval_overlap(*saved):
            self.reject(source, "eval_post_jpeg", variant)
            return None

        return PreparedImage(ImageIdentity(original, saved), out.getvalue(), rgb.size)

    def put(self, prepared: PreparedImage, source: str, variant: str = "full") -> dict | None:
        original, saved = prepared.identity.original, prepared.identity.jpeg
        stem = original[0] + "-" + saved[0]
        relative = str(Path(stem[:2]) / f"{stem}.jpg")
        keys = prepared.identity.keys()
        if any(key in self.owners for key in keys):
            self.reject(source, "duplicate_image", variant)
            # Reuse identical click candidates to prefer a small annotation on the same image.
            return {"image_path": relative} if variant == "click" and self.owners.get(keys[0]) == relative else None
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(prepared.jpeg)
        self.owners.update(dict.fromkeys(keys, relative))
        return {
            "image_path": relative,
            "width": prepared.size[0],
            "height": prepared.size[1],
            "md5": original[0],
            "dhash64": f"{original[1]:016x}",
            "jpeg_md5": saved[0],
            "jpeg_dhash64": f"{saved[1]:016x}",
        }


def checked_box(raw, width: float, height: float) -> list[float] | None:
    """Validate xyxy in the source coordinate space before mapping to [0, 1000]."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = map(float, raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return None
    return [
        x0 / width * 1000,
        y0 / height * 1000,
        x1 / width * 1000,
        y1 / height * 1000,
    ]


def area_fraction(box: list[float]) -> float:
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0) / 1_000_000


def clean_instruction(value) -> str:
    if not isinstance(value, str) or CHANNEL_MARKER.search(value.replace("<|image|>", "")):
        return ""
    return " ".join(value.replace("<image>", "").replace("<|image|>", "").split())


def tag_text(row: dict) -> str:
    tags = " ".join(str(value) for key, value in row.items() if value is not None and TAG_FIELD.search(key))
    return tags.replace("-", "_")


def shard_rows(path: str, source: str):
    wanted = {
        "images",
        "prompt",
        "action_text",
        "bbox",
        "normalized_bbox",
        "image_width",
        "image_height",
    }
    if source == "easyr1":
        with pa.memory_map(path) as data:
            reader = ipc.open_stream(data)
            columns = [name for name in reader.schema.names if name in wanted or TAG_FIELD.search(name)]
            for batch in reader:
                yield from batch.select(columns).to_pylist()
    else:
        with parquet.ParquetFile(path) as file:
            columns = [name for name in file.schema_arrow.names if name in wanted or TAG_FIELD.search(name)]
            for batch in file.iter_batches(columns=columns, batch_size=32):
                yield from batch.to_pylist()


def prepare_click(row: dict, source: str, store: ImageStore) -> tuple[PreparedImage, dict] | None:
    if source == "easyr1" and NOISY_SOURCE.search(tag_text(row)):
        store.reject(source, "source_filter", "click")
        return None
    instruction = clean_instruction(row.get("action_text") or row.get("prompt"))
    images = row.get("images") or []
    if len(images) != 1 or not isinstance(images[0], dict) or not images[0].get("bytes"):
        store.reject(source, "missing_image", "click")
        return None
    try:
        with Image.open(io.BytesIO(images[0]["bytes"])) as image:
            width, height = image.size
            if width < 800 or height < 450:
                store.reject(source, "low_resolution", "click")
                return None
            if row.get("image_width") not in (None, width) or row.get("image_height") not in (None, height):
                store.reject(source, "image_dimension_mismatch", "click")
                return None
            # EasyR1 stores normalized xyxy alongside the original pixel annotations.
            # AgentNet bbox is in pixels on the delivered screenshot.
            normalized = row.get("normalized_bbox") if source == "easyr1" else None
            bbox = (
                checked_box(normalized, 1, 1)
                if normalized is not None
                else checked_box(row.get("bbox"), width, height)
            )
            if bbox is None or area_fraction(bbox) > 0.05 or not center_in_box(bbox):
                store.reject(source, "invalid_bbox", "click")
                return None
            if not 6 <= len(instruction) <= 260:
                store.reject(source, "invalid_instruction", "click")
                return None
            prepared = store.prepare(rgb_on_white(image), source, "click")
    except (Image.DecompressionBombError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        store.reject(source, "unreadable_image", "click")
        return None
    if prepared is None:
        return None
    return prepared, {
        "task_type": "click",
        "source": source,
        "subset": str(row.get("dataset") or row.get("image_path") or "").split("/")[0],
        "instruction": instruction,
        "bbox": bbox,
        "area_frac": area_fraction(bbox),
    }


def scan_click_shard(
    path: str,
    source: str,
    store: ImageStore,
    pool: ThreadPoolExecutor,
    candidates: dict[str, dict],
    small_count: int,
    total_goal: int,
    small_goal: int,
) -> int:
    prepare = partial(prepare_click, source=source, store=store)
    # Python 3.12 executor.map eagerly queues the input, which holds full image bytes.
    for batch in batched(shard_rows(path, source), IMAGE_BATCH_SIZE):
        for item in pool.map(prepare, batch):
            if item is None:
                continue
            prepared, row = item
            stored = store.put(prepared, source, "click")
            if stored is None:
                continue
            image_path = stored["image_path"]
            prior = candidates.get(image_path)
            is_small = row["area_frac"] < SMALL_BOX
            if prior is None or (is_small and prior["area_frac"] >= SMALL_BOX):
                candidates[image_path] = {**(prior or stored), **row}
                small_count += is_small
            if len(candidates) >= total_goal and small_count >= small_goal:
                return small_count
    return small_count


def collect_clicks(store: ImageStore, download, rng: random.Random) -> dict[str, list[dict]]:
    candidates: dict[str, dict] = {}
    required_total = sum(CLICK_QUOTAS.values())
    minimum_small = sum(math.ceil(quota * 0.45) for quota in CLICK_QUOTAS.values())
    preferred_small = minimum_small + math.ceil(CLICK_QUOTAS["sft_train"] * 0.15)
    total_goal = required_total + 1500
    selected_ids: dict[str, set[int]] = {source: set() for source in CLICK_REPOS}
    small_count = scanned = 0
    with (
        ThreadPoolExecutor(max_workers=8) as images,
        ThreadPoolExecutor(max_workers=8) as downloads,
    ):
        for density in (10, 18, 36, 72):
            by_source = []
            for source, (repo, pattern, total) in CLICK_REPOS.items():
                count = min(total, density)
                selected = selected_ids[source]
                remaining = sorted({i * total // count for i in range(count)} - selected)
                needed = count - len(selected)
                indexes = [remaining[i * len(remaining) // needed] for i in range(needed)]
                selected.update(indexes)
                by_source.append([(source, repo, pattern.format(i)) for i in indexes])
            files = [file for pair in zip_longest(*by_source) for file in pair if file]
            if not files:
                continue
            write_status(f"[click] Downloading {len(files)} evenly spaced shards in parallel")
            pending = [downloads.submit(download, repo, name) for _, repo, name in files]
            for (source, _, _), path in zip(files, pending, strict=True):
                small_count = scan_click_shard(
                    path.result(),
                    source,
                    store,
                    images,
                    candidates,
                    small_count,
                    total_goal,
                    preferred_small,
                )
                scanned += 1
                ready = len(candidates) >= total_goal and small_count >= preferred_small
                if scanned % 4 == 0 or ready:
                    write_status(
                        f"[click] {scanned} shards scanned: "
                        f"{len(candidates)} distinct images, {small_count} small boxes"
                    )
                if ready:
                    for future in pending:
                        future.cancel()
                    break
            if len(candidates) >= total_goal and small_count >= preferred_small:
                break

    small = [row for row in candidates.values() if row["area_frac"] < SMALL_BOX]
    large = [row for row in candidates.values() if row["area_frac"] >= SMALL_BOX]
    if len(candidates) < required_total + CLICK_HOLDOUT_RESERVE or len(small) < minimum_small:
        raise RuntimeError(
            f"Click pool has {len(candidates)} images and {len(small)} small boxes. "
            f"Need at least {required_total + CLICK_HOLDOUT_RESERVE} images "
            f"and {minimum_small} small boxes."
        )
    rng.shuffle(small)
    rng.shuffle(large)
    splits = {}
    # Reserve the small-box minimum first and spend the surplus on training.
    extra = min(len(small) - minimum_small, preferred_small - minimum_small)
    for split, quota in CLICK_QUOTAS.items():
        small_quota = math.ceil(quota * 0.45) + (extra if split == "sft_train" else 0)
        splits[split], small = small[:small_quota], small[small_quota:]
    remainder = large + small
    rng.shuffle(remainder)
    for split, quota in CLICK_QUOTAS.items():
        needed = quota - len(splits[split])
        splits[split].extend(remainder[:needed])
        del remainder[:needed]
    splits["abstention"] = remainder[:CLICK_HOLDOUT_RESERVE]
    return splits


def prepare_drag(
    job: tuple[str, bytes, bytes], domain: str, store: ImageStore
) -> tuple[str, PreparedImage, list[tuple[str, list[float], list[float], bool]]] | None:
    source = f"dragon_{domain}"
    image_id, task_bytes, image_bytes = job
    try:
        annotations = json.loads(task_bytes)
    except (UnicodeError, ValueError):
        annotations = None
    if not isinstance(annotations, list):
        store.reject(source, "invalid_annotations")
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            valid = []
            for task in annotations:
                if not isinstance(task, dict) or task.get("domain", domain) != domain:
                    continue
                instruction = clean_instruction(task.get("intent"))
                start = checked_box(task.get("start_bbox"), *image.size)
                end = checked_box(task.get("end_bbox"), *image.size)
                if (
                    instruction
                    and start
                    and end
                    and center_in_box(start)
                    and center_in_box(end)
                    and box_center(start) != box_center(end)
                ):
                    valid.append((instruction, start, end, bool(task.get("ordered", True))))
            if not valid:
                store.reject(source, "invalid_annotations")
                return None
            prepared = store.prepare(rgb_on_white(image), source, "full")
    except (Image.DecompressionBombError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        store.reject(source, "unreadable_image")
        return None
    return (image_id, prepared, valid) if prepared else None


def drag_rows(
    path: str,
    domain: str,
    store: ImageStore,
    rng: random.Random,
    quota: int,
    pool: ThreadPoolExecutor,
) -> list[dict]:
    source = f"dragon_{domain}"
    rows = []
    with tarfile.open(path, mode="r:") as archive:
        images = {}
        tasks = {}
        for member in archive:
            parts = Path(member.name).parts
            if len(parts) < 2 or not member.isfile() or parts[-1].startswith("._"):
                continue
            stem = Path(parts[-1]).stem
            if parts[-2] == "images" and Path(parts[-1]).suffix.lower() in (
                ".jpg",
                ".jpeg",
                ".png",
            ):
                images[stem] = member
            elif parts[-2] == "tasks" and parts[-1].endswith(".json"):
                tasks[stem] = member
        ids = sorted(images.keys() & tasks.keys())
        rng.shuffle(ids)

        def jobs():
            for image_id in ids:
                with (
                    archive.extractfile(tasks[image_id]) as task_file,
                    archive.extractfile(images[image_id]) as image_file,
                ):
                    yield image_id, task_file.read(), image_file.read()

        prepare = partial(prepare_drag, domain=domain, store=store)
        for batch in batched(jobs(), IMAGE_BATCH_SIZE):
            for item in pool.map(prepare, batch):
                if item is None:
                    continue
                image_id, prepared, valid = item
                stored = store.put(prepared, source)
                if stored is None:
                    continue
                instruction, start, end, ordered = rng.choice(valid)
                rows.append(
                    {
                        **stored,
                        "task_type": "drag",
                        "source": source,
                        "domain": domain,
                        "image_id": image_id,
                        "instruction": instruction,
                        "start_bbox": start,
                        "end_bbox": end,
                        "ordered": ordered,
                        "annotation_text": "\n".join(sorted({item[0] for item in valid})),
                    }
                )
                if len(rows) == quota:
                    break
            if len(rows) == quota:
                break
    if len(rows) != quota:
        raise RuntimeError(f"DragOn {domain} produced {len(rows)} clean screenshots. Need {quota}.")
    write_status(f"[drag] {domain}: {len(rows)} distinct images sampled from {len(ids)} paired members")
    return rows


def collect_drags(store: ImageStore, download, seed: int) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {
        **{split: [] for split in CLICK_QUOTAS},
        "abstention": [],
    }
    with (
        ThreadPoolExecutor(max_workers=4) as downloads,
        ThreadPoolExecutor(max_workers=8) as images,
    ):
        paths = {domain: downloads.submit(download, DRAGON_REPO, f"train/{domain}.tar") for domain in DRAG_QUOTAS}
        for domain, path in paths.items():
            write_status(f"[drag] Processing {domain}")
            holdout = 2 * ABSTENTION_PER_CELL if domain in ABSTENTION_KEYWORDS else 0
            rows = drag_rows(
                path.result(),
                domain,
                store,
                random.Random(f"{seed}:{domain}"),
                sum(DRAG_QUOTAS[domain]) + holdout,
                images,
            )
            offset = 0
            for split, quota in zip(CLICK_QUOTAS, DRAG_QUOTAS[domain], strict=True):
                splits[split].extend(rows[offset : offset + quota])
                offset += quota
            splits["abstention"].extend(rows[offset:])
    return splits


def box_center(bbox: list[float]) -> tuple[int, int]:
    x0, y0, x1, y1 = bbox
    return round((x0 + x1) / 2), round((y0 + y1) / 2)


def center_in_box(bbox: list[float]) -> bool:
    x, y = box_center(bbox)
    x0, y0, x1, y1 = bbox
    return x0 <= x <= x1 and y0 <= y <= y1


def pixel_bbox(bbox: list[float], size: tuple[int, int]) -> list[float]:
    width, height = size
    return [coord * axis / 1000 for coord, axis in zip(bbox, (width, height) * 2, strict=True)]


def crop_window(boxes: list[list[float]], size: tuple[int, int], kind: str, rng: random.Random):
    width, height = size
    left = min(box[0] for box in boxes) * width / 1000
    top = min(box[1] for box in boxes) * height / 1000
    right = max(box[2] for box in boxes) * width / 1000
    bottom = max(box[3] for box in boxes) * height / 1000
    low, high = (0.40, 0.55) if kind == "click" else (0.55, 0.75)
    for scale in [*(rng.uniform(low, high) for _ in range(11)), high]:
        crop_w = max(math.ceil(low * width), min(math.floor(high * width), round(width * scale)))
        crop_h = max(
            math.ceil(low * height),
            min(math.floor(high * height), round(height * scale)),
        )
        margin_x, margin_y = (0, 0) if kind == "click" else (math.ceil(crop_w * 0.08), math.ceil(crop_h * 0.08))
        min_x = max(0, math.ceil(right + margin_x - crop_w))
        max_x = min(width - crop_w, math.floor(left - margin_x))
        min_y = max(0, math.ceil(bottom + margin_y - crop_h))
        max_y = min(height - crop_h, math.floor(top - margin_y))
        if min_x > max_x or min_y > max_y:
            continue
        x0, y0 = rng.randint(min_x, max_x), rng.randint(min_y, max_y)
        center_dx = abs((left + right) / 2 - x0 - crop_w / 2) / crop_w
        center_dy = abs((top + bottom) / 2 - y0 - crop_h / 2) / crop_h
        if kind == "drag" or max(center_dx, center_dy) >= 0.06:
            return x0, y0, x0 + crop_w, y0 + crop_h
    return None


def crop_bbox(bbox: list[float], size: tuple[int, int], bounds: tuple[int, int, int, int]) -> list[float]:
    x0, y0, x1, y1 = bounds
    left, top, right, bottom = pixel_bbox(bbox, size)
    remapped = [left - x0, top - y0, right - x0, bottom - y0]
    checked = checked_box(remapped, x1 - x0, y1 - y0)
    if checked is None:
        raise ValueError(f"Box {bbox} is outside its crop {bounds} on image size {size}.")
    return checked


def prepare_crop(row: dict, bounds, store: ImageStore, variant: str) -> PreparedImage | None:
    with Image.open(store.root / row["image_path"]) as image:
        return store.prepare(image.crop(bounds), row["source"], variant)


def add_crops(
    candidates: list[dict],
    store: ImageStore,
    rng: random.Random,
    kind: str,
    quota: int,
    pool: ThreadPoolExecutor,
) -> list[dict]:
    rng.shuffle(candidates)
    small_needed = 0
    if kind == "click":
        small_needed = max(
            0,
            math.ceil(0.45 * (len(candidates) + quota)) - sum(row["area_frac"] < SMALL_BOX for row in candidates),
        )
    crops = []
    fields = ("bbox",) if kind == "click" else ("start_bbox", "end_bbox")
    variant = f"{kind}_crop"

    def prepare(row: dict, seed: int):
        size = row["width"], row["height"]
        bounds = crop_window([row[field] for field in fields], size, kind, random.Random(seed))
        if bounds is None:
            return None
        boxes = {field: crop_bbox(row[field], size, bounds) for field in fields}
        if not all(center_in_box(box) for box in boxes.values()):
            return None
        if kind == "drag" and box_center(boxes["start_bbox"]) == box_center(boxes["end_bbox"]):
            return None
        prepared = prepare_crop(row, bounds, store, variant)
        return (prepared, boxes, bounds) if prepared else None

    for batch in batched(candidates, IMAGE_BATCH_SIZE):
        jobs = pool.map(prepare, batch, [rng.getrandbits(64) for _ in batch])
        for row, item in zip(batch, jobs, strict=True):
            if item is None:
                continue
            prepared, boxes, bounds = item
            small = kind == "click" and area_fraction(boxes["bbox"]) < SMALL_BOX
            if not small and quota - len(crops) <= small_needed:
                continue
            stored = store.put(prepared, row["source"], variant)
            if stored:
                crop = {
                    **row,
                    **stored,
                    **boxes,
                    "crop_bounds_px": bounds,
                    "parent_image_path": row["image_path"],
                }
                if kind == "click":
                    crop["area_frac"] = area_fraction(crop["bbox"])
                    small_needed = max(0, small_needed - int(small))
                crops.append(crop)
            if len(crops) == quota:
                return crops
    raise RuntimeError(
        f"Produced {len(crops)} {kind} crops. Need {quota} with the required geometry and small-box mix."
    )


# These task-specific terms distinguish a cell range from a slider control.
ABSTENTION_KEYWORDS = {
    "sheet": re.compile(
        r"\b(?:cells?|cell range|spreadsheet)\b|\b[A-Z]{1,3}\d+\s*(?::|to)\s*[A-Z]{1,3}\d+\b",
        re.IGNORECASE,
    ),
    "slider": re.compile(r"\b(?:slider|range thumb|thumb control)\b", re.IGNORECASE),
}


def abstention_rows(recipients: list[dict], donors: list[dict], count: int, rng: random.Random) -> list[dict]:
    by_domain = {
        domain: [row for row in donors if row.get("domain") == domain and keywords.search(row["instruction"])]
        for domain, keywords in ABSTENTION_KEYWORDS.items()
    }
    rows = []
    used_instructions = Counter()
    rng.shuffle(recipients)
    for recipient in recipients:
        domain = recipient.get("domain")
        if domain not in by_domain:
            continue
        other = "sheet" if domain == "slider" else "slider"
        keywords = ABSTENTION_KEYWORDS[other]
        if keywords.search(recipient["annotation_text"]) or not by_domain[other]:
            continue
        choices = rng.sample(by_domain[other], min(16, len(by_domain[other])))
        donor = min(choices, key=lambda row: used_instructions[row["instruction"]])
        used_instructions[donor["instruction"]] += 1
        rows.append(
            {
                **{key: value for key, value in recipient.items() if key not in {"start_bbox", "end_bbox", "ordered"}},
                "task_type": "not_found",
                "prompt_task_type": "drag",
                "instruction": donor["instruction"],
                "instruction_domain": other,
                "instruction_image_path": donor["image_path"],
                "nonmatching_keyword": keywords.search(donor["instruction"]).group(0),
                "answer": "not_found()",
            }
        )
        if len(rows) == count:
            return rows
    raise RuntimeError(f"Found {len(rows)} verified cross-domain negatives. Need {count}.")


def click_holdout(rows: list[dict], store: ImageStore, rng: random.Random) -> list[dict]:
    # Both labels use the same crop size. Absent prompts retain the original instruction.
    candidates = rows.copy()
    rng.shuffle(candidates)
    used = set()
    result = []
    for present in (False, True):
        count = 0
        for row in candidates:
            parent = row["image_path"]
            if parent in used:
                continue
            size = width, height = row["width"], row["height"]
            left, top, right, bottom = pixel_bbox(row["bbox"], size)
            crop_w, crop_h = round(width * 0.60), round(height * 0.60)
            corners = [(x, y, x + crop_w, y + crop_h) for x in (0, width - crop_w) for y in (0, height - crop_h)]
            rng.shuffle(corners)
            for bounds in corners:
                x0, y0, x1, y1 = bounds
                if present:
                    if not (x0 <= left < right <= x1 and y0 <= top < bottom <= y1):
                        continue
                    bbox = crop_bbox(row["bbox"], size, bounds)
                    if not center_in_box(bbox):
                        continue
                elif not (
                    right + width * 0.02 <= x0
                    or x1 + width * 0.02 <= left
                    or bottom + height * 0.02 <= y0
                    or y1 + height * 0.02 <= top
                ):
                    continue
                prepared = prepare_crop(row, bounds, store, "click_holdout")
                stored = store.put(prepared, row["source"], "click_holdout") if prepared else None
                if stored is None:
                    continue
                example = {
                    **row,
                    **stored,
                    "present": present,
                    "crop_bounds_px": bounds,
                    "parent_image_path": parent,
                }
                if present:
                    example.update(bbox=bbox, area_frac=area_fraction(bbox))
                else:
                    del example["bbox"], example["area_frac"]
                    example.update(
                        task_type="not_found",
                        prompt_task_type="click",
                        answer="not_found()",
                    )
                result.append({**example, "answer": action_text(example)})
                used.add(parent)
                count += 1
                break
            if count == ABSTENTION_PER_CELL:
                break
        if count != ABSTENTION_PER_CELL:
            raise RuntimeError(f"Found {count} click holdout rows with present={present}. Need {ABSTENTION_PER_CELL}.")
    return result


def abstention_holdout(clicks: list[dict], drags: list[dict], store: ImageStore, rng: random.Random) -> list[dict]:
    # Equal domain mix in each label keeps an app name from predicting the answer.
    result = click_holdout(clicks, store, rng)
    per_domain, remainder = divmod(ABSTENTION_PER_CELL, len(ABSTENTION_KEYWORDS))
    for index, domain in enumerate(ABSTENTION_KEYWORDS):
        quota = per_domain + (index < remainder)
        candidates = [row for row in drags if row["domain"] == domain]
        absent = abstention_rows(candidates.copy(), drags, quota, rng)
        used = {row["image_path"] for row in absent}
        present = [row for row in candidates if row["image_path"] not in used][:quota]
        if len(present) != quota:
            raise RuntimeError(f"Need more {domain} images for the abstention holdout.")
        result.extend({**row, "present": True, "answer": action_text(row)} for row in present)
        result.extend({**row, "present": False} for row in absent)
    rng.shuffle(result)
    return result


def replay_rows() -> list[dict]:
    rows = []
    seen = set()
    dataset = load_dataset(
        REPLAY_REPO,
        revision=TRAIN_SOURCE_REVISIONS[REPLAY_REPO],
        split="train_sft",
        streaming=True,
        token=False,
    )
    for row in dataset:
        messages = row.get("messages") or []
        if len(messages) < 2 or [message["role"] for message in messages[:2]] != [
            "user",
            "assistant",
        ]:
            continue
        user, answer = (message["content"].strip() for message in messages[:2])
        if (
            20 <= len(user) <= 1200
            and 20 <= len(answer) <= 1600
            and not CHANNEL_MARKER.search(user + answer)
            and user not in seen
        ):
            seen.add(user)
            rows.append(
                {
                    "task_type": "replay",
                    "source": "ultrachat_replay",
                    "instruction": user,
                    "answer": answer,
                }
            )
        if len(rows) == REPLAY_ROWS:
            return rows
    raise RuntimeError(f"Found {len(rows)} usable UltraChat rows. Need {REPLAY_ROWS}.")


def action_text(row: dict) -> str:
    if row["task_type"] == "click":
        x, y = box_center(row["bbox"])
        return f"click({x}, {y})"
    if row["task_type"] == "drag":
        x0, y0 = box_center(row["start_bbox"])
        x1, y1 = box_center(row["end_bbox"])
        return f"drag({x0}, {y0}, {x1}, {y1})"
    return row["answer"]


def render_row(row: dict, mode: str) -> dict:
    task = row["task_type"]
    image_path = row.get("image_path")
    system = (
        schema.SYSTEM_UNIFIED_DIRECT if image_path else "You are a helpful AI assistant.\n\nReasoning strength: none."
    )
    instruction = row["instruction"]
    if task == "not_found":
        task = row["prompt_task_type"]
    user = schema.make_user_text(instruction, task) if image_path else instruction
    reasoning = None
    if row["task_type"] == "drag" and mode == "plan":
        system = schema.SYSTEM_UNIFIED_LOW_COT
        x0, y0 = box_center(row["start_bbox"])
        x1, y1 = box_center(row["end_bbox"])
        reasoning = f"Start at ({x0}, {y0}). Move {x1 - x0:+d} horizontally and {y1 - y0:+d} vertically."
    # The Glimmer template adds its to=user marker and renders reasoning_content on to=self.
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {
                "role": "user",
                "content": ([{"type": "image"}] if image_path else []) + [{"type": "text", "text": user}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": action_text(row)}],
                "reasoning_content": reasoning,
            },
        ],
        "images": [image_path] if image_path else [],
    }


def verify_splits(splits: dict[str, list[dict]]) -> None:
    counts = {name: len(rows) for name, rows in splits.items()}
    if counts != SPLIT_TOTALS:
        raise ValueError(f"Built split counts {counts}, expected {SPLIT_TOTALS}.")
    owners = {}
    for split, rows in splits.items():
        images = set()
        for row in rows:
            if not row.get("image_path"):
                continue
            if split != "sft_train" and row["image_path"] in images:
                raise RuntimeError(f"Image {row['image_path']} appears twice in {split}.")
            images.add(row["image_path"])
            for field, kind in (
                ("md5", "md5"),
                ("jpeg_md5", "md5"),
                ("dhash64", "dhash"),
                ("jpeg_dhash64", "dhash"),
            ):
                key = kind, row[field]
                if owners.setdefault(key, split) != split:
                    raise RuntimeError(f"Image {row['image_path']} crosses {split} and {owners[key]}.")
    full_train = {
        row["image_path"]
        for row in splits["sft_train"]
        if row["task_type"] in {"click", "drag"} and "parent_image_path" not in row
    }
    fitting_images = {row["image_path"] for split in CLICK_QUOTAS for row in splits[split] if "image_path" in row}
    holdout = splits["abstention"]
    if Counter((row.get("prompt_task_type", row["task_type"]), row["present"]) for row in holdout) != {
        (task, present): ABSTENTION_PER_CELL for task in ("click", "drag") for present in (True, False)
    } or any(
        row.get("parent_image_path") in fitting_images or row.get("instruction_image_path") in fitting_images
        for row in holdout
    ):
        raise RuntimeError("The abstention holdout must contain 25 rows per cell with disjoint source screenshots.")
    for row in splits["sft_train"]:
        if "parent_image_path" in row and row["parent_image_path"] not in full_train:
            raise RuntimeError(f"Crop {row['image_path']} has a parent outside SFT train.")
        if row["task_type"] == "not_found" and (
            row["image_path"] not in full_train or row["instruction_image_path"] not in full_train
        ):
            raise RuntimeError("An abstention training row uses a screenshot or donor outside SFT train.")


def audit_exported_images(directory: Path, blocklist: EvalBlocklist, split_totals: dict[str, int]) -> dict:
    manifests = {
        RAW: {"sft_train", "sft_val"},
        GRPO: {"grpo_pool"},
        ABSTENTION: {"abstention"},
    }
    counts = Counter()
    images: dict[Path, list[tuple[str, ImageIdentity]]] = {}
    for manifest, splits in manifests.items():
        for row in read_jsonl(directory / manifest):
            split = row["split"]
            if split not in splits:
                raise RuntimeError(f"Unexpected split {split} in {manifest}. Rebuild the v2 dataset.")
            counts[split] += 1
            if row["task_type"] == "replay" and split == "sft_train" and "image_path" not in row:
                continue
            path = Path(row["image_path"])
            identity = ImageIdentity(
                (row["md5"], int(row["dhash64"], 16)),
                (row["jpeg_md5"], int(row["jpeg_dhash64"], 16)),
            )
            images.setdefault(path, []).append((split, identity))
    if counts != split_totals:
        raise RuntimeError(f"Exported split counts {dict(counts)} differ from {split_totals}.")
    if not images:
        raise RuntimeError("No screenshots were exported for the overlap audit.")

    write_status(f"[audit] Rehashing {len(images)} exported screenshots")
    eval_overlaps = set()
    cross_split_matches = set()
    owners: dict[tuple[str, str | int | bytes], str] = {}
    holdout_digests = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch in batched(images, 256):
            eval_queries = []
            query_paths = []
            for path, (digest, actual) in zip(batch, pool.map(hash_file, batch), strict=True):
                for split, identity in images[path]:
                    if actual != identity.jpeg:
                        raise RuntimeError(f"Exported screenshot {path} differs from its manifest fingerprint.")
                    if split == "abstention":
                        if digest in holdout_digests:
                            raise RuntimeError(f"Screenshot {path} appears twice in the abstention holdout.")
                        holdout_digests.add(digest)
                    for key in (*identity.keys(), ("sha256", digest)):
                        if owners.setdefault(key, split) != split:
                            cross_split_matches.add(path)
                    for md5, dhash in (identity.original, actual):
                        if digest in blocklist.eval_sha256 or md5 in blocklist.eval_md5_set:
                            eval_overlaps.add(path)
                        eval_queries.append(dhash)
                        query_paths.append(path)
            queries = np.asarray(eval_queries, dtype=np.uint64)
            distances = np.bitwise_count(queries[:, None] ^ blocklist.eval_dhashes)
            matches = np.flatnonzero((distances <= EVAL_MAX_HAMMING).any(axis=1))
            eval_overlaps.update(query_paths[i] for i in matches)
    if eval_overlaps or cross_split_matches:
        examples = sorted(eval_overlaps | cross_split_matches)[:3]
        raise RuntimeError(
            f"Exported images have {len(eval_overlaps)} sealed eval overlaps "
            f"and {len(cross_split_matches)} cross-split matches. Examples {examples}."
        )
    return {
        "accepted_eval_overlaps": len(eval_overlaps),
        "cross_split_md5_or_dhash_matches": len(cross_split_matches),
        "audited_export_images": len(images),
    }


def collect(output: Path, work: Path, blocklist: EvalBlocklist, seed: int) -> dict:
    started = time.monotonic()
    rng = random.Random(seed)
    store = ImageStore(work / "images", blocklist)

    def download(repo: str, filename: str) -> str:
        return hf_hub_download(repo, filename, revision=TRAIN_SOURCE_REVISIONS[repo], repo_type="dataset", token=False)

    clicks = collect_clicks(store, download, rng)
    drags = collect_drags(store, download, seed)
    base_train = clicks["sft_train"] + drags["sft_train"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        crops = add_crops(clicks["sft_train"].copy(), store, rng, "click", CLICK_CROPS, pool)
        for domain, quota in DRAG_CROPS.items():
            parents = [row for row in drags["sft_train"] if row["domain"] == domain]
            crops.extend(add_crops(parents, store, rng, "drag", quota, pool))
            write_status(f"[crop] {domain}: {quota} SFT drag crops")
    abstention = abstention_rows(drags["sft_train"].copy(), drags["sft_train"], ABSTENTION_TRAIN, rng)
    splits = {
        "sft_train": base_train + crops + abstention + replay_rows(),
        "sft_val": clicks["sft_val"] + drags["sft_val"],
        "grpo_pool": clicks["grpo_pool"] + drags["grpo_pool"],
        "abstention": abstention_holdout(clicks["abstention"], drags["abstention"], store, rng),
    }
    verify_splits(splits)
    overlap = {
        source: {
            phase: sum(
                value
                for (candidate, _, reason), value in store.rejected.items()
                if candidate == source and reason == phase
            )
            for phase in ("eval_pre_jpeg", "eval_post_jpeg")
        }
        for source in SOURCES
    }
    audit = {
        "collection_version": COLLECTION_VERSION,
        "seed": seed,
        "source_revisions": TRAIN_SOURCE_REVISIONS,
        "eval_counts": EVAL_ITEMS,
        "unique_eval_images": len(blocklist.eval_dhashes),
        "unique_eval_thumb_md5": len(blocklist.eval_md5_set),
        "unique_eval_dhashes": len(set(blocklist.eval_dhashes)),
        "eval_max_hamming": EVAL_MAX_HAMMING,
        "dropped_eval_overlap": sum(sum(phases.values()) for phases in overlap.values()),
        "dropped_eval_overlap_by_source": {source: sum(phases.values()) for source, phases in overlap.items()},
        "dropped_eval_overlap_by_source_and_phase": overlap,
        "rejections_by_source_and_variant": {
            source: {
                f"{variant}/{reason}": value
                for (candidate, variant, reason), value in store.rejected.items()
                if candidate == source
            }
            for source in SOURCES
        },
        "split_totals": {split: len(rows) for split, rows in splits.items()},
        "source_counts": {split: dict(Counter(row["source"] for row in rows)) for split, rows in splits.items()},
        "small_clicks": {
            split: {
                "small": sum(row["area_frac"] < SMALL_BOX for row in rows),
                "total": len(rows),
            }
            for split, rows in {
                **{split: clicks[split] for split in CLICK_QUOTAS},
                "sft_train_with_crops": clicks["sft_train"] + crops[:CLICK_CROPS],
            }.items()
        },
        "click_crops": CLICK_CROPS,
        "drag_crops": sum(DRAG_CROPS.values()),
        "drag_crops_by_domain": DRAG_CROPS,
        "abstention_train": ABSTENTION_TRAIN,
        "abstention_holdout": {
            f"{'present' if present else 'absent'}_{task}": ABSTENTION_PER_CELL
            for task in ("click", "drag")
            for present in (True, False)
        },
        "text_replay": REPLAY_ROWS,
    }

    referenced_paths = set()
    image_root = output / "images" / work.name.removeprefix(".collect-")
    for split, rows in splits.items():
        rng.shuffle(rows)
        for row in rows:
            row["split"] = split
            row.pop("annotation_text", None)
            if row["source"] in CLICK_REPOS:
                row["source_family"] = row["source"]
                row["source"] = f"{row['source']}_{row['subset'] or 'desktop'}"
            for field in ("image_path", "parent_image_path", "instruction_image_path"):
                if field in row:
                    referenced_paths.add(row[field])
                    row[field] = str(image_root / row[field])
    for path in store.root.rglob("*.jpg"):
        if str(path.relative_to(store.root)) not in referenced_paths:
            path.unlink()
    image_root.parent.mkdir(exist_ok=True)
    store.root.replace(image_root)

    try:
        write_jsonl(work / RAW, splits["sft_train"] + splits["sft_val"])
        write_jsonl(work / GRPO, splits["grpo_pool"])
        write_jsonl(work / ABSTENTION, splits["abstention"])
        audit.update(audit_exported_images(work, blocklist, audit["split_totals"]))
        audit["collection_elapsed_s"] = round(time.monotonic() - started, 2)
        (work / AUDIT).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    except Exception:
        store.root.parent.mkdir(exist_ok=True)
        image_root.replace(store.root)
        raise
    for name in (RAW, GRPO, ABSTENTION, AUDIT):
        (work / name).replace(output / name)
    return audit


def render_dataset(output: Path, rows: list[dict], mode: str) -> None:
    dataset = DatasetDict(
        {
            hf_split: Dataset.from_list(
                [render_row(row, mode) for row in rows if row["split"] == raw_split]
            ).cast_column("images", Sequence(DatasetImage()))
            for raw_split, hf_split in (("sft_train", "train"), ("sft_val", "test"))
        }
    )
    with TemporaryDirectory(prefix=".render-", dir=output) as temp:
        stage = Path(temp) / SFT_DICT
        # Save the standard HF layout without embedding the same JPEGs on every prompt render.
        storage = DatasetDict(
            {
                split: data.cast_column("images", [{"bytes": Value("binary"), "path": Value("string")}])
                for split, data in dataset.items()
            }
        )
        storage.save_to_disk(str(stage), num_shards=dict.fromkeys(storage, 1))
        for split, data in dataset.items():
            folder = stage / split
            with pa.ipc.new_stream(folder / "data-00000-of-00001.arrow", data.data.schema) as writer:
                writer.write_table(data.data.table)
            data.info.write_to_directory(str(folder))
        loaded = load_from_disk(str(stage))
        for split, data in dataset.items():
            if len(loaded[split]) != len(data) or loaded[split].features != data.features:
                raise RuntimeError(f"Reloading the rendered {split} split failed. Keep the current dataset and retry.")
        for hf_split, raw_split in (("train", "sft_train"), ("test", "sft_val")):
            expected = [
                [{"bytes": None, "path": row["image_path"]}] if "image_path" in row else []
                for row in rows
                if row["split"] == raw_split
            ]
            if loaded[hf_split].data.column("images").to_pylist() != expected:
                raise RuntimeError(f"The rendered {hf_split} image list differs from the audited manifest.")

        destination = output / SFT_DICT
        backup = Path(temp) / "previous"
        if destination.exists():
            destination.replace(backup)
        try:
            stage.replace(destination)
        except OSError:
            if backup.exists():
                backup.replace(destination)
            raise


def build_dataset(output: Path, eval_dir: Path, *, seed: int = 42, drag_prompt_mode: str = "direct") -> dict:
    output = output.resolve()
    with artifact_lock(output):
        blocklist = load_eval_blocklist(eval_dir)
        sys.stdout.write(f"[eval] Loaded all {len(blocklist.eval_dhashes)} sealed image hashes\n")
        audit_path = output / AUDIT
        audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
        if (
            audit.get("collection_version") == COLLECTION_VERSION
            and audit.get("seed") == seed
            and audit.get("split_totals") == SPLIT_TOTALS
        ):
            audit.update(audit_exported_images(output, blocklist, SPLIT_TOTALS))
        else:
            with TemporaryDirectory(prefix=".collect-", dir=output) as temp:
                audit = collect(output, Path(temp), blocklist, seed)

        started = time.monotonic()
        render_dataset(output, read_jsonl(output / RAW), drag_prompt_mode)
        audit.update(drag_prompt_mode=drag_prompt_mode, render_elapsed_s=round(time.monotonic() - started, 2))
        with TemporaryDirectory(prefix=".audit-", dir=output) as temp:
            staged = Path(temp) / AUDIT
            staged.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
            staged.replace(audit_path)
        sys.stdout.write(f"[build] Complete {audit['split_totals']} ({drag_prompt_mode})\n")
        return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-cache-dir", type=Path, required=True)
    parser.add_argument(
        "--eval-source", default=DEFAULT_EVAL_SOURCE, help="Public HF dataset used to fill an empty eval cache."
    )
    parser.add_argument("--seed", type=int, default=42, help="Use 20261208 for the published training collection.")
    parser.add_argument("--drag-prompt-mode", choices=("direct", "plan"), default="direct")
    args = parser.parse_args()
    if not args.eval_cache_dir.exists() or not any(args.eval_cache_dir.iterdir()):
        cache_eval_images(args.eval_cache_dir, args.eval_source)
    build_dataset(args.output_dir, args.eval_cache_dir, seed=args.seed, drag_prompt_mode=args.drag_prompt_mode)


if __name__ == "__main__":
    main()
