"""The prompt, pixels, and responses shared by every Action-Preview pass."""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Sequence
from hashlib import file_digest, sha256
from importlib import import_module
from pathlib import Path
from typing import Literal, TypedDict

from PIL import Image, ImageDraw

from .schema import extract_user_channel

Task = Literal["click", "drag"]
Bounds = tuple[int, int, int, int]
CYAN, MAGENTA = "#00eaff", "#ff39c8"
PROVENANCE_FILE = "preview_provenance.json"

SYSTEM_ACTION_PREVIEW = (
    "You are Glimmer-CUA, a precise GUI grounding model. Verify the user's instruction against the image. "
    "The image may have no proposal marker. "
    "For a click, the center of the hollow cyan ring is the proposed click. For a drag, the cyan circle S "
    "is the start and the magenta diamond E is the end.\n"
    "Reply with ONLY one action on a single line:\n"
    "- keep() if a visible proposal matches the instruction.\n"
    "- click(x, y) or drag(x1, y1, x2, y2) to locate the requested target. Use integer coordinates from 0 to 1000 "
    "relative to the displayed image, with (0, 0) at its top-left and (1000, 1000) at its bottom-right.\n"
    "- outside_crop() if the target is absent from a local click crop.\n"
    "- not_found() if the target or a required drag endpoint is absent from the full screen.\n\n"
    "Reasoning strength: none."
)
COORDINATE_CALLS = {
    task: re.compile(rf"{task}\([ \t]*[0-9]{{1,4}}(?:[ \t]*,[ \t]*[0-9]{{1,4}}){{{count - 1}}}[ \t]*\)")
    for task, count in (("click", 2), ("drag", 4))
}


class PreviewAction(TypedDict):
    action: Literal["click", "drag", "keep", "outside_crop", "not_found", "invalid"]
    coords: list[float]
    strict: bool


def make_preview_user_text(instruction: str, task_type: Task, cropped: bool) -> str:
    view = "Inspect this local crop." if cropped else "Inspect the full screen."
    return f"Task ({task_type}): {instruction.strip()}\n{view}"


def preview_prompt(instruction: str, task_type: Task, cropped: bool) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_ACTION_PREVIEW}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": make_preview_user_text(instruction, task_type, cropped)},
            ],
        },
    ]


def parse_preview_action(
    text: str, expected_task: Task, *, cropped: bool | None = None, marked: bool = True
) -> PreviewAction:
    """Enforce the display scope when known and accept only one user-channel action."""
    _, text = extract_user_channel(text)
    if marked and text == "keep()":
        return {"action": "keep", "coords": [], "strict": True}
    if cropped is not True and text == "not_found()":
        return {"action": "not_found", "coords": [], "strict": True}
    if expected_task == "click" and cropped is not False and text == "outside_crop()":
        return {"action": "outside_crop", "coords": [], "strict": True}
    if COORDINATE_CALLS[expected_task].fullmatch(text):
        coords = [float(token) for token in text[len(expected_task) + 1 : -1].split(",")]
        if all(0 <= value <= 1000 for value in coords):
            return {"action": expected_task, "coords": coords, "strict": True}
    return {"action": "invalid", "coords": [], "strict": False}


ReviewDecision = Literal["keep", "correct", "not_found", "outside_crop", "unresolved_no_action", "wrong_kind_blocked"]


def resolve_preview_action(
    text: str,
    task: Task,
    proposal: PreviewAction | None,
    *,
    bounds: Bounds | None = None,
    size: tuple[int, int],
) -> tuple[ReviewDecision, PreviewAction | None]:
    marked = proposal is not None and proposal["action"] == task
    parsed = parse_preview_action(text, task, cropped=bounds is not None, marked=marked)
    match parsed["action"]:
        case "keep":
            return "keep", proposal
        case "outside_crop":
            return "outside_crop", None
        case "not_found":
            return "not_found", parsed
        case "click" | "drag":
            if bounds is not None:
                parsed["coords"] = list(crop_to_full(*parsed["coords"], bounds, *size))
            return "correct", parsed
    other = "drag" if task == "click" else "click"
    if parse_preview_action(text, other, cropped=False, marked=False)["action"] == other:
        return "wrong_kind_blocked", None
    return "unresolved_no_action", None


def compute_click_crop(cx: float, cy: float, width: int, height: int, half_frac: float = 0.225) -> Bounds:
    """Return half-open PIL bounds, shifting the crop inward at screen edges."""
    if min(width, height) < 2 or not 0 < half_frac <= 0.5:
        raise ValueError("Click crops require a screenshot at least 2 × 2 and 0 < half_frac <= 0.5.")
    span = half_frac * 2000

    def axis(center: float, size: int) -> tuple[int, int]:
        start = max(0.0, min(1000 - span, center - span / 2))
        lo = min(size - 2, int(start * size / 1000))
        return lo, max(lo + 2, int((start + span) * size / 1000))

    x0, x1 = axis(cx, width)
    y0, y1 = axis(cy, height)
    return x0, y0, x1, y1


def crop_to_full(rx: float, ry: float, bounds: Bounds, width: int, height: int) -> tuple[float, float]:
    """Map normalized pixel centers, with 1000 denoting the last visible pixel."""
    x0, y0, x1, y1 = bounds
    return ((1000 * x0 + rx * (x1 - x0 - 1)) / (width - 1), (1000 * y0 + ry * (y1 - y0 - 1)) / (height - 1))


def full_to_crop(fx: float, fy: float, bounds: Bounds, width: int, height: int) -> tuple[float, float]:
    """Invert crop_to_full, retaining out-of-crop values for visibility checks."""
    x0, y0, x1, y1 = bounds
    return ((fx * (width - 1) - 1000 * x0) / (x1 - x0 - 1), (fy * (height - 1) - 1000 * y0) / (y1 - y0 - 1))


def click_crop_extent(bounds: Bounds, width: int, height: int) -> tuple[float, float, float, float]:
    """Return the visible extent, including the half-pixel edge around each pixel center."""
    x0, y0, x1, y1 = bounds
    return (
        max(0.0, 1000 * (x0 - 0.5) / (width - 1)),
        max(0.0, 1000 * (y0 - 0.5) / (height - 1)),
        min(1000.0, 1000 * (x1 - 0.5) / (width - 1)),
        min(1000.0, 1000 * (y1 - 0.5) / (height - 1)),
    )


def normalized_pixel(value: float, size: int) -> int:
    return min(size - 1, max(0, round(value * (size - 1) / 1000)))


def _click_ring(image: Image.Image, x: int, y: int) -> Image.Image:
    marked = image.convert("RGB")
    ImageDraw.Draw(marked).ellipse((x - 10, y - 10, x + 10, y + 10), outline=CYAN, width=2)
    return marked


def draw_click_preview(
    image: Image.Image, cx: float, cy: float, *, half_frac: float = 0.225
) -> tuple[Image.Image, Bounds]:
    bounds = compute_click_crop(cx, cy, *image.size, half_frac=half_frac)
    return _click_ring(
        image.crop(bounds),
        normalized_pixel(cx, image.width) - bounds[0],
        normalized_pixel(cy, image.height) - bounds[1],
    ), bounds


def draw_drag_preview(image: Image.Image, x1: float, y1: float, x2: float, y2: float) -> Image.Image:
    """Keep endpoint pixels visible, even when the two markers overlap."""
    start = sx, sy = normalized_pixel(x1, image.width), normalized_pixel(y1, image.height)
    end = ex, ey = normalized_pixel(x2, image.width), normalized_pixel(y2, image.height)
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    if (length := math.dist(start, end)) > 22:
        ux, uy = (ex - sx) / length, (ey - sy) / length
        draw.line((sx + 10 * ux, sy + 10 * uy, ex - 12 * ux, ey - 12 * uy), fill=CYAN, width=2)
    draw.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), outline=CYAN, width=2)
    diamond = [(ex, ey - 10), (ex + 10, ey), (ex, ey + 10), (ex - 10, ey)]
    draw.line([*diamond, diamond[0]], fill=MAGENTA, width=2)
    # Integer strokes keep the glyphs independent of installed fonts.
    glyph_s = ((4, 0), (0, 0), (0, 3), (4, 3), (4, 6), (0, 6))
    glyph_e = ((4, 0), (0, 0), (0, 6), (4, 6))
    direction = -1 if sx <= ex else 1
    for (x, y), glyph, color, offset in (
        (start, glyph_s, CYAN, direction),
        (end, glyph_e, MAGENTA, -direction),
    ):
        label_x = max(0, min(image.width - 8, x + 15 * offset))
        label_y = y - 17 if abs(label_x - x) < 12 else y - 5
        if label_y < 0:
            label_y = y + 10
        label_y = max(0, min(image.height - 7, label_y))
        draw.line([(label_x + dx, label_y + dy) for dx, dy in glyph], fill=color)
        if color == MAGENTA:
            draw.line((label_x, label_y + 3, label_x + 3, label_y + 3), fill=color)
    for x, y in (start, end):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(0, 0, 0, 0))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def render_preview(
    image: Image.Image, task: Task, coords: Sequence[float] | None, *, full_screen: bool = False
) -> tuple[Image.Image, Bounds | None]:
    if coords is None:
        return image.convert("RGB"), None
    if task == "drag":
        return draw_drag_preview(image, *coords), None
    if full_screen:
        return _click_ring(
            image, normalized_pixel(coords[0], image.width), normalized_pixel(coords[1], image.height)
        ), None
    return draw_click_preview(image, *coords)


def preview_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1, icc_profile=None, exif=None)
    return buffer.getvalue()


def checkpoint_digest(checkpoint: Path) -> str:
    """Fingerprint the model weights and configuration used by the proposer."""
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        names = {"model.safetensors"}
    if not names or (checkpoint / "adapter_config.json").exists():
        raise ValueError(f"{checkpoint} must be a complete, standalone proposer checkpoint.")
    files = [checkpoint / name for name in sorted(names)]
    files.extend(path for path in sorted(checkpoint.iterdir()) if path.suffix in {".json", ".jinja", ".model", ".txt"})
    if any(not path.is_file() or path.stat().st_size == 0 for path in [*files, checkpoint / "config.json"]):
        raise ValueError(f"{checkpoint} is missing proposer weights or configuration.")
    hashes = {}
    for path in files:
        with path.open("rb") as stream:
            hashes[str(path.relative_to(checkpoint))] = file_digest(stream, "sha256").hexdigest()
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def load_preview_adapter(model, adapter: Path, base_digest: str):
    provenance = json.loads((adapter / PROVENANCE_FILE).read_text(encoding="utf-8"))
    if provenance.get("base_checkpoint_digest") != base_digest:
        raise ValueError(f"{adapter} was trained on a different proposer checkpoint.")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (
        config.get("peft_type") != "LORA"
        or config.get("bias") != "none"
        or config.get("init_lora_weights", True) not in (True, False, "gaussian")
    ):
        raise ValueError("Pass-2 preview requires a bias-free LoRA adapter to preserve the proposer.")
    return import_module("peft").PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
