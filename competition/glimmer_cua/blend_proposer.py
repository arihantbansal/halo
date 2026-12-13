"""Blend standalone Hugging Face safetensors checkpoints into a BF16 proposer."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WEIGHT_INDEX = "model.safetensors.index.json"
SHARD_BYTES = 4 * 1024**3
ASSET_NAMES = {
    "config.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "vocab.txt",
    "spiece.model",
    "sentencepiece.bpe.model",
    "LICENSE",
    "NOTICE",
    "USAGE_POLICY.md",
}
ASSET_PREFIXES = (
    "tokenizer",
    "processor",
    "preprocessor",
    "image_processor",
    "feature_extractor",
    "video_preprocessor",
    "chat_template",
    "special_tokens",
    "added_tokens",
)


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    index: dict[str, str] | None
    shards: tuple[str, ...]


def load_checkpoint(path: Path) -> Checkpoint:
    if not (path / "config.json").is_file() or (path / "adapter_config.json").exists():
        raise ValueError(f"Supply a standalone Hugging Face checkpoint with config.json at {path}.")
    index = None
    index_path = path / WEIGHT_INDEX
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
        if (
            not isinstance(index, dict)
            or not index
            or any(
                not key
                or not isinstance(shard, str)
                or Path(shard).name != shard
                or not shard.endswith(".safetensors")
                for key, shard in index.items()
            )
        ):
            raise ValueError(f"Invalid HF weight map in {index_path}.")
        shards = tuple(sorted(set(index.values())))
    else:
        shards = ("model.safetensors",)
    if any(not (path / shard).is_file() or (path / shard).stat().st_size == 0 for shard in shards):
        raise ValueError(f"Missing or empty model safetensors at {path}. Restore the complete checkpoint.")
    unexpected = {file.name for file in path.glob("model*.safetensors")} - set(shards)
    if unexpected:
        raise ValueError(f"Unexpected weight shards at {path}: {sorted(unexpected)}.")
    return Checkpoint(path, index, shards)


def checkpoint_assets(path: Path) -> list[Path]:
    assets = [
        file
        for file in path.iterdir()
        if file.is_file() and (file.name in ASSET_NAMES or file.name.startswith(ASSET_PREFIXES))
    ]
    return sorted(assets + list((path / "chat_templates").glob("*.jinja")))


def checkpoint_hashes(checkpoint: Checkpoint) -> dict[str, str]:
    files = checkpoint_assets(checkpoint.path)
    files.extend(checkpoint.path / shard for shard in checkpoint.shards)
    if checkpoint.index is not None:
        files.append(checkpoint.path / WEIGHT_INDEX)
    hashes = {}
    for path in files:
        with path.open("rb") as stream:
            hashes[path.relative_to(checkpoint.path).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return hashes


def verify_key_parity(states: Mapping[str, Mapping]) -> None:
    first, *others = states
    keys = set(states[first])
    for other in others:
        missing = sorted(keys - states[other].keys())
        extra = sorted(states[other].keys() - keys)
        if missing or extra:
            raise ValueError(
                f"State-dict key mismatch for {other} vs {first}. "
                f"Missing {len(missing)} {missing[:5]}, extra {len(extra)} {extra[:5]}."
            )


def _blend_tensor(key: str, tensors: dict[str, torch.Tensor], weights: Mapping[str, float]) -> torch.Tensor:
    first, *others = tensors.values()
    floating = first.is_floating_point()
    if any(tensor.shape != first.shape or tensor.is_floating_point() != floating for tensor in others):
        raise ValueError(f"Checkpoint tensor shape or type mismatch for {key}.")
    if not floating:
        if any(tensor.dtype != first.dtype or not torch.equal(tensor, first) for tensor in others):
            raise ValueError(f"Non-floating checkpoint tensor differs for {key}.")
        return first.clone()

    accumulator = torch.zeros(first.shape, dtype=torch.float32)
    for name, tensor in tensors.items():
        accumulator.add_(tensor.to(dtype=torch.float32), alpha=weights[name])
    return accumulator.to(dtype=torch.bfloat16)


def _write_shards(
    stage: Path, sources: dict[str, Checkpoint], weights: Mapping[str, float], assets_from: str, shard_bytes: int
) -> None:
    with ExitStack() as stack, torch.inference_mode():
        states, readers = {}, {}
        for name, checkpoint in sources.items():
            actual = {}
            for shard in checkpoint.shards:
                reader = stack.enter_context(safe_open(checkpoint.path / shard, framework="pt"))
                readers[name, shard] = reader
                shard_keys = reader.keys()
                for key in shard_keys:
                    if key in actual:
                        raise ValueError(f"Duplicate tensor {key} at {checkpoint.path}.")
                    actual[key] = shard
            if not actual or (checkpoint.index is not None and actual != checkpoint.index):
                raise ValueError(f"Shard keys differ from the HF weight map at {checkpoint.path}.")
            states[name] = actual
        verify_key_parity(states)

        parts = []
        pending, pending_bytes, total_bytes = {}, 0, 0

        def flush() -> None:
            path = stage / f"part-{len(parts):05d}.safetensors"
            save_file(pending, path, metadata={"format": "pt"})
            parts.append((path, tuple(pending)))
            pending.clear()

        for key in states[assets_from]:
            tensors = {name: readers[name, mapping[key]].get_tensor(key) for name, mapping in states.items()}
            tensor = _blend_tensor(key, tensors, weights)
            if pending and pending_bytes + tensor.nbytes > shard_bytes:
                flush()
                pending_bytes = 0
            pending[key] = tensor
            pending_bytes += tensor.nbytes
            total_bytes += tensor.nbytes
        flush()

    weight_map = {}
    for index, (path, keys) in enumerate(parts, start=1):
        name = f"model-{index:05d}-of-{len(parts):05d}.safetensors"
        path.rename(stage / name)
        weight_map.update(dict.fromkeys(keys, name))
    (stage / WEIGHT_INDEX).write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )


def write_blend(
    paths: Mapping[str, Path], weights: Mapping[str, float], output: Path, *, shard_bytes: int = SHARD_BYTES
) -> dict:
    """Publish the validated blend and its source and output SHA-256 digests."""
    if (
        len(paths) < 2
        or paths.keys() != weights.keys()
        or any(not math.isfinite(weight) or weight <= 0 for weight in weights.values())
        or not math.isclose(math.fsum(weights.values()), 1.0)
    ):
        raise ValueError("Supply one positive weight per checkpoint, with weights summing to 1.")
    if shard_bytes < 1:
        raise ValueError("Shard size must be positive.")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new blend output directory.")
    assets_from = "base" if "base" in paths else next(iter(paths))
    # Fix accumulation order so reordering CLI arguments cannot change rounding.
    source_order = [assets_from, *sorted(paths.keys() - {assets_from})]
    sources = {name: load_checkpoint(paths[name].resolve()) for name in source_order}
    if any(output.is_relative_to(checkpoint.path) for checkpoint in sources.values()):
        raise ValueError("Choose an output directory outside the input checkpoints.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".blend-", dir=output.parent) as work:
        stage = Path(work) / "checkpoint"
        stage.mkdir()
        _write_shards(stage, sources, weights, assets_from, shard_bytes)
        source = sources[assets_from].path
        for asset in checkpoint_assets(source):
            destination = stage / asset.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, destination)

        checkpoint = load_checkpoint(stage)
        output_hashes = checkpoint_hashes(checkpoint)
        spec = {
            "config_sha256": output_hashes["config.json"],
            "index_sha256": output_hashes[WEIGHT_INDEX],
            "shard_sha256": {name: output_hashes[name] for name in checkpoint.shards},
            "processor_and_generation_sha256": {
                path.relative_to(stage).as_posix(): output_hashes[path.relative_to(stage).as_posix()]
                for path in checkpoint_assets(stage)
                if path.name not in {"config.json", "LICENSE", "NOTICE", "USAGE_POLICY.md"}
            },
        }
        manifest = {
            "accumulation_dtype": "float32",
            "output_dtype": "bfloat16",
            "assets_from": assets_from,
            "weights": {name: weights[name] for name in sources},
            "sources": {
                name: {"path": str(checkpoint.path), "files_sha256": checkpoint_hashes(checkpoint)}
                for name, checkpoint in sources.items()
            },
            "files_sha256": output_hashes,
            "checkpoint_digest": sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            **spec,
        }
        (stage / "proposer_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return manifest


def parse_assignments(values: list[str]) -> dict[str, str]:
    assignments = {}
    for entry in values:
        name, _, value = entry.partition("=")
        if not name or not value or name in assignments:
            raise ValueError(f"Expected a unique name=value assignment, got {entry!r}.")
        assignments[name] = value
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, nargs="+", metavar="NAME=PATH")
    parser.add_argument("--weights", required=True, nargs="+", metavar="NAME=WEIGHT")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = {name: Path(path) for name, path in parse_assignments(args.sources).items()}
    weights = {name: float(weight) for name, weight in parse_assignments(args.weights).items()}
    manifest = write_blend(paths, weights, args.output)
    sys.stdout.write(f"Saved {args.output} ({manifest['checkpoint_digest']})\n")


if __name__ == "__main__":
    main()
