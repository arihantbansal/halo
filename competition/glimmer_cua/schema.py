"""Unified prompt templates, coordinate normalizers, action parsers, and spatial rewards for Glimmer-CUA-30B."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

SYSTEM_UNIFIED_DIRECT = (
    "You are Glimmer-CUA, a precise GUI grounding model. "
    "Given a screenshot and an instruction, locate the exact target in normalized coordinates "
    "from 0 to 1000 where (0, 0) is the top-left corner and (1000, 1000) is the bottom-right corner.\n"
    "Reply with ONLY one action on a single line:\n"
    "- For a click instruction: click(x, y)\n"
    "- For a drag instruction: drag(x1, y1, x2, y2)\n"
    "- If the target is not present on the screenshot: not_found()\n"
    "Use integers from 0 to 1000. Do not include any explanation.\n\n"
    "Reasoning strength: none."
)

SYSTEM_UNIFIED_LOW_COT = (
    "You are Glimmer-CUA, a precise GUI grounding model. "
    "Given a screenshot and an instruction, briefly locate the target region, then output the exact "
    "action in normalized coordinates from 0 to 1000 where (0, 0) is top-left and (1000, 1000) is bottom-right.\n"
    "In your final response to the user, reply with ONLY one action on a single line:\n"
    "- For a click instruction: click(x, y)\n"
    "- For a drag instruction: drag(x1, y1, x2, y2)\n"
    "- If the target is not present on the screenshot: not_found()\n"
    "Use integers from 0 to 1000.\n\n"
    "Reasoning strength: low."
)


def make_user_text(instruction: str, task_type: str) -> str:
    if task_type == "drag":
        return f"Task (drag): {instruction.strip()}\nOutput: drag(x1, y1, x2, y2)"
    return f"Task (click): {instruction.strip()}\nOutput: click(x, y)"


def normalize_xyxy(
    bbox: list[float],
    width: float,
    height: float,
    units: Literal["auto", "normalized", "pixels"] = "auto",
) -> list[float]:
    """Convert pixel or [0, 1] input boxes to clipped, ordered [0, 1000] coordinates."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if units == "auto":
        units = (
            "normalized" if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.001 and width > 2 and height > 2 else "pixels"
        )
    if units == "pixels":
        x1, y1, x2, y2 = x1 / width, y1 / height, x2 / width, y2 / height
    elif units != "normalized":
        raise ValueError(f"Unknown bbox units {units!r}. Use auto, normalized, or pixels.")
    nx1, ny1, nx2, ny2 = [max(0.0, min(1.0, value)) * 1000.0 for value in (x1, y1, x2, y2)]
    lo_x, hi_x = sorted((nx1, nx2))
    lo_y, hi_y = sorted((ny1, ny2))
    return [lo_x, lo_y, hi_x, hi_y]


def xywh_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [x, y, x + w, y + h]


def bbox_area_frac(norm_xyxy: list[float]) -> float:
    """Area fraction in [0, 1] from [0, 1000] normalized bbox."""
    x1, y1, x2, y2 = norm_xyxy
    return max(0.0, (x2 - x1) * (y2 - y1)) / 1_000_000.0


def bbox_center(norm_xyxy: list[float]) -> tuple[int, int]:
    x1, y1, x2, y2 = norm_xyxy
    cx = int(round((x1 + x2) * 0.5))
    cy = int(round((y1 + y2) * 0.5))
    return max(0, min(1000, cx)), max(0, min(1000, cy))


def extract_user_channel(raw_text: str) -> tuple[str, str]:
    """Split Muse Glimmer output into (thought, user_text)."""
    text = raw_text.split("<|eot|>", 1)[0]
    if "to=user<|message|>" in text:
        before, user_part = text.split("to=user<|message|>", 1)
        thought = (
            before.replace("to=self<|message|>", "").replace("<|eom|>", "").replace("<|start|>assistant", "").strip()
        )
        return thought, user_part.strip()
    return "", text.strip()


_COORD_KEYS = {"click": ("x", "y"), "drag": ("x1", "y1", "x2", "y2")}
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_COORD_LIST = rf"{_NUMBER}(?:\s*,\s*{_NUMBER}){{1,3}}"
_COORD_RE = re.compile(
    rf"\b(?P<action>click|drag)\s*\(\s*(?P<call>{_COORD_LIST})\s*\)"
    rf"|(?<!\w)\(\s*(?P<tuple>{_COORD_LIST})\s*\)"
    rf"|\[\s*(?P<array>{_COORD_LIST})\s*\]",
    re.I,
)
_NOT_FOUND_RE = re.compile(r"\bnot_found\s*\(\s*\)", re.I)


def _coords_in_range(coords: list[float], count: int) -> bool:
    return len(coords) == count and all(0.0 <= coord <= 1000.0 for coord in coords)


def _parse_coords(tokens: list[str]) -> list[float]:
    coords = [float(token) for token in tokens]
    if (
        all(not token.lstrip("+-").isdigit() for token in tokens)
        and all(0.0 <= coord <= 1.0 for coord in coords)
        and any(0.0 < coord < 1.0 for coord in coords)
    ):
        return [coord * 1000.0 for coord in coords]
    return coords


def _find_coordinate_tokens(text: str, action: str, matches: list[re.Match[str]]) -> list[list[str]]:
    keys = _COORD_KEYS[action]
    candidates = []
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[start.start() :])
        except ValueError:
            continue
        if obj.get("action", action) != action:
            continue
        values = obj.get("coords", [obj.get(key) for key in keys])
        if isinstance(values, list) and len(values) == len(keys) and all(type(v) in (int, float) for v in values):
            candidates.append([str(v) for v in values])

    for match in matches:
        values = match["tuple"] or match["array"]
        if values is not None:
            tokens = [token.strip() for token in values.split(",")]
            if len(tokens) == len(keys):
                candidates.append(tokens)
    return candidates


def parse_action(user_text: str, expected_task: str | None = None) -> dict[str, Any]:
    """Parse an action and mark whole-line integer calls in the prompt's format as strict."""
    clean = user_text.strip()
    if clean == "not_found()":
        return {"action": "not_found", "coords": [], "strict": True}

    matches = list(_COORD_RE.finditer(clean))
    for match in matches:
        if match["action"] is None:
            continue
        action = match["action"].lower()
        tokens = [token.strip() for token in match["call"].split(",")]
        coords = _parse_coords(tokens)
        if _coords_in_range(coords, len(_COORD_KEYS[action])):
            strict = (
                match.span() == (0, len(clean))
                and clean.startswith(f"{action}(")
                and len(clean.splitlines()) == 1
                and all(token.isdigit() for token in tokens)
            )
            return {"action": action, "coords": coords, "strict": strict}

    actions = _COORD_KEYS if expected_task is None else (expected_task,)
    for action in actions:
        if action not in _COORD_KEYS:
            continue
        for tokens in _find_coordinate_tokens(clean, action, matches):
            coords = _parse_coords(tokens)
            if _coords_in_range(coords, len(_COORD_KEYS[action])):
                return {"action": action, "coords": coords, "strict": False}

    if _NOT_FOUND_RE.search(clean) or clean.strip("`").strip().lower() == "not_found":
        return {"action": "not_found", "coords": [], "strict": False}

    return {"action": "invalid", "coords": [], "strict": False}


def point_in_bbox(px: float, py: float, bbox: list[float]) -> bool:
    x1, y1, x2, y2 = bbox
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def dist_to_bbox_norm(px: float, py: float, bbox: list[float]) -> float:
    """Euclidean distance from point to bbox in [0, 1] screen units (0 if inside)."""
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2) / 1000.0
    dy = max(y1 - py, 0.0, py - y2) / 1000.0
    return math.hypot(dx, dy)


def score_click(pred: dict[str, Any], gold_bbox: list[float], sigma: float = 0.08) -> dict[str, Any]:
    if pred["action"] != "click" or not _coords_in_range(pred["coords"], 2):
        return {"hit": False, "strict_hit": False, "dist": 1.0, "reward": -0.2}
    px, py = pred["coords"]
    hit = point_in_bbox(px, py, gold_bbox)
    dist = dist_to_bbox_norm(px, py, gold_bbox)
    if hit:
        reward = 1.0 if pred["strict"] else 0.85
    else:
        base = 0.35 * math.exp(-dist / sigma)
        reward = base if pred["strict"] else max(-0.1, base - 0.1)
    return {"hit": hit, "strict_hit": bool(hit and pred["strict"]), "dist": dist, "reward": round(reward, 4)}


def score_drag(
    pred: dict[str, Any],
    start_bbox: list[float],
    end_bbox: list[float],
    *,
    ordered: bool = True,
    sigma: float = 0.08,
) -> dict[str, Any]:
    if pred["action"] != "drag" or not _coords_in_range(pred["coords"], 4):
        return {
            "hit": False,
            "strict_hit": False,
            "start_hit": False,
            "end_hit": False,
            "dist": 1.0,
            "reward": -0.2,
        }
    x1, y1, x2, y2 = pred["coords"]

    def _eval_pair(sb: list[float], eb: list[float]) -> tuple[bool, bool, float, float]:
        sh = point_in_bbox(x1, y1, sb)
        eh = point_in_bbox(x2, y2, eb)
        d1 = dist_to_bbox_norm(x1, y1, sb)
        d2 = dist_to_bbox_norm(x2, y2, eb)
        r1 = 0.5 if sh else 0.175 * math.exp(-d1 / sigma)
        r2 = 0.5 if eh else 0.175 * math.exp(-d2 / sigma)
        return sh, eh, 0.5 * (d1 + d2), r1 + r2

    sh, eh, dist, rew = _eval_pair(start_bbox, end_bbox)
    if not ordered:
        sh2, eh2, dist2, rew2 = _eval_pair(end_bbox, start_bbox)
        if rew2 > rew or (rew2 == rew and dist2 < dist):
            sh, eh, dist, rew = sh2, eh2, dist2, rew2

    both = bool(sh and eh)
    if not pred["strict"]:
        rew = max(-0.1, rew - 0.15)
    return {
        "hit": both,
        "strict_hit": bool(both and pred["strict"]),
        "start_hit": sh,
        "end_hit": eh,
        "dist": dist,
        "reward": round(rew, 4),
    }
