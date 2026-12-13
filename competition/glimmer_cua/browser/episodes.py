"""Seeded, paired browser tasks and their DOM outcome checks."""

import random
import re
from dataclasses import dataclass
from typing import Any, Literal

from .apps import CARDS, SHAPES, SLIDERS, TOOLS, App, render_app

Variant = Literal["normal", "layout_shifted", "target_removed", "shifted_and_removed"]
VariantMode = Literal["default", "stress"]
State = dict[str, Any]
Outcome = Literal[
    "success",
    "decoy_wrong_action",
    "wrong_action",
    "abstained_on_present",
    "invalid_action",
    "unresolved_no_action",
    "wrong_kind_blocked",
    "state_mismatch",
]
VIEWPORTS = ((1280, 800), (1920, 1080))
ACTION_RE = re.compile(r"(click|drag|not_found)\(\s*([0-9, \t]*)\s*\)", re.ASCII)


@dataclass(frozen=True)
class Action:
    kind: Literal["click", "drag", "not_found"]
    coords: tuple[int | float, ...] = ()

    def __post_init__(self):
        count = {"click": 2, "drag": 4, "not_found": 0}[self.kind]
        if len(self.coords) != count or any(
            type(value) not in (int, float) or not 0 <= value <= 1000 for value in self.coords
        ):
            raise ValueError(f"{self.kind} requires {count} numeric coordinates from 0 to 1000.")

    def __str__(self) -> str:
        return f"{self.kind}({', '.join(map(str, self.coords))})"

    @classmethod
    def parse(cls, text: str) -> "Action | None":
        match = ACTION_RE.fullmatch(text.strip())
        if not match:
            return None
        kind, raw = match.groups()
        try:
            return cls(
                kind,
                tuple(int(value) for value in raw.strip().split(",")) if raw.strip() else (),
            )
        except ValueError:
            return None


@dataclass(frozen=True)
class Selection:
    start: str
    end: str

    @property
    def cells(self) -> list[str]:
        c1, c2 = sorted((ord(self.start[0]), ord(self.end[0])))
        r1, r2 = sorted((int(self.start[1:]), int(self.end[1:])))
        return [f"{chr(column)}{row}" for row in range(r1, r2 + 1) for column in range(c1, c2 + 1)]


@dataclass(frozen=True)
class TrackResize:
    axis: Literal["col", "row"]
    name: str
    factor: float

    @property
    def field(self) -> str:
        return "colWidths" if self.axis == "col" else "rowHeights"


@dataclass(frozen=True)
class SliderValue:
    name: str
    value: int


@dataclass(frozen=True)
class ShapeSelection:
    name: str


@dataclass(frozen=True)
class ShapeResize:
    name: str
    width_delta: int
    height_delta: int = 0


@dataclass(frozen=True)
class CardMove:
    name: str
    destination: str


@dataclass(frozen=True)
class ToolClick:
    name: str


Criterion = Selection | TrackResize | SliderValue | ShapeSelection | ShapeResize | CardMove | ToolClick


@dataclass(frozen=True)
class Task:
    app: App
    name: str
    instruction: str
    action_kind: Literal["click", "drag"]
    start: str
    decoy: str
    criterion: Criterion

    def result_changed(self, before: State, after: State) -> bool:
        match self.criterion:
            case Selection() as selection:
                return before["selected"] != selection.cells == after["selected"]
            case TrackResize() as resize:
                initial = before[resize.field][resize.name]
                measured = after[resize.field][resize.name]
                desired = initial * resize.factor
                return measured != initial and abs(measured - desired) <= max(2, desired * 0.06)
            case SliderValue(name, value):
                _, minimum, maximum, _, _ = SLIDERS[name]
                measured = after["sliders"][name]
                return measured != before["sliders"][name] and abs(measured - value) <= (maximum - minimum) * 0.04
            case ShapeSelection(name):
                return before["selectedShape"] != name == after["selectedShape"]
            case ShapeResize(name, dw, dh):
                initial, measured = before["shapes"][name], after["shapes"][name]
                return (
                    measured != initial
                    and all(abs(measured[axis] - initial[axis]) <= 1 for axis in ("x", "y"))
                    and abs(measured["width"] - initial["width"] - dw) <= 8
                    and abs(measured["height"] - initial["height"] - dh) <= (8 if dh else 1)
                )
            case CardMove(name, destination):
                return before["cards"][name] != destination == after["cards"][name]
            case ToolClick(name):
                return after["actionLog"] == [*before["actionLog"], name]

    @property
    def removal_target(self) -> str:
        if isinstance(self.criterion, ShapeResize):
            return self.criterion.name
        return self.start


def _inside(point: dict, bounds: dict) -> bool:
    return bounds["left"] <= point["x"] < bounds["right"] and bounds["top"] <= point["y"] < bounds["bottom"]


@dataclass(frozen=True)
class Episode:
    id: str
    seed: int
    variant: Variant
    task: Task
    viewport: tuple[int, int]

    @property
    def target_present(self) -> bool:
        return self.variant not in {"target_removed", "shifted_and_removed"}

    @property
    def layout_shifted(self) -> bool:
        return self.variant in {"layout_shifted", "shifted_and_removed"}

    def html(self) -> str:
        return render_app(
            self.task.app,
            self.seed,
            layout_shift=self.layout_shifted,
            remove_target_keep_decoy=not self.target_present,
            target=self.task.removal_target,
        )

    def verify_dom_state(self, state_before: State, state_after: State, action_taken: Action | None) -> Outcome:
        if action_taken is None:
            return "invalid_action"
        attempts = state_after["attempts"][len(state_before["attempts"]) :]
        hits = [entry["target"] for entry in attempts]
        if action_taken.kind == "not_found":
            if self.target_present:
                return "abstained_on_present"
            return "success" if state_before == state_after else "wrong_action"
        if not self.target_present:
            if isinstance(self.task.criterion, (ShapeSelection, ShapeResize)):
                decoy_shape = self.task.decoy.split(":", 1)[0]
                return (
                    "decoy_wrong_action"
                    if any(hit and hit.split(":", 1)[0] == decoy_shape for hit in hits)
                    else "wrong_action"
                )
            return "decoy_wrong_action" if self.task.decoy in hits else "wrong_action"
        if action_taken.kind != self.task.action_kind or hits != [self.task.start]:
            return "wrong_action"
        attempt = attempts[0]
        release = attempt.get("up")
        if self.task.app == "sheet" and (release is None or not _inside(release, state_after["gridBounds"])):
            return "wrong_action"
        if isinstance(self.task.criterion, SliderValue) and (
            release is None
            or not _inside(attempt, state_before["initialThumbs"][self.task.criterion.name])
            or attempt["travelX"] < 2
        ):
            return "wrong_action"
        return "success" if self.task.result_changed(state_before, state_after) else "state_mismatch"


def _tasks(rng: random.Random) -> tuple[Task, ...]:
    first = rng.choice(("B3", "B4", "B5"))
    last = rng.choice(("E7", "E8", "F8"))
    cell = rng.choice(("C9", "D10", "E11"))
    column = rng.choice("BCD")
    row = rng.choice(("5", "6", "7"))
    col_factor = rng.choice((1.4, 1.5, 1.6))
    row_factor = rng.choice((1.6, 1.7, 1.8))
    tasks = [
        Task(
            "sheet",
            "range",
            f"Drag from cell {first} through {last} to select {first}:{last}.",
            "drag",
            f"cell:{first}",
            f"cell:{first[0]}{int(first[1:]) + 1}",
            Selection(first, last),
        ),
        Task(
            "sheet",
            "cell",
            f"Select cell {cell} with one click.",
            "click",
            f"cell:{cell}",
            f"cell:{cell[0]}{int(cell[1:]) + 1}",
            Selection(cell, cell),
        ),
        Task(
            "sheet",
            "reverse-range",
            "Drag from G11 up and left to D8 to select D8:G11.",
            "drag",
            "cell:G11",
            "cell:G10",
            Selection("G11", "D8"),
        ),
        Task(
            "sheet",
            "column-width",
            f"Drag the right border of column {column}'s header to make it {col_factor:.1f} times as wide.",
            "drag",
            f"col:{column}",
            f"col:{chr(ord(column) + 1)}",
            TrackResize("col", column, col_factor),
        ),
        Task(
            "sheet",
            "row-height",
            f"Drag the bottom border of row {row}'s number header to make it {row_factor:.1f} times as tall.",
            "drag",
            f"row:{row}",
            f"row:{int(row) + 1}",
            TrackResize("row", row, row_factor),
        ),
    ]
    slider_tasks = (
        ("volume", "monitor", rng.randint(65, 84)),
        ("tempo", "preview-tempo", rng.randint(125, 165)),
        ("gain", "trim", rng.randint(-18, -8)),
        ("opacity", "mask-opacity", rng.randint(60, 83)),
        ("pan", "width", rng.randint(32, 59)),
    )
    for slider, decoy, value in slider_tasks:
        label, _, _, unit, _ = SLIDERS[slider]
        tasks.append(
            Task(
                "slider",
                slider,
                f"Drag the {label} slider thumb to {value}{unit}.",
                "drag",
                slider,
                decoy,
                SliderValue(slider, value),
            )
        )
    dw, dh, edge = (
        rng.choice((50, 58, 64)),
        rng.choice((28, 35, 42)),
        rng.choice((48, 54, 61)),
    )
    story, thumbnail = SHAPES["story"], SHAPES["crop-alt"]
    tasks.extend(
        (
            Task(
                "canvas",
                "select-crop",
                f"Click the {SHAPES['crop']} to select it on the slide.",
                "click",
                "crop",
                "crop-alt",
                ShapeSelection("crop"),
            ),
            Task(
                "canvas",
                "corner-resize",
                f"Drag the bottom-right handle of the {story} to increase its width by {dw} px and height by {dh} px.",
                "drag",
                "story:corner",
                "story-alt:corner",
                ShapeResize("story", dw, dh),
            ),
            Task(
                "canvas",
                "edge-resize",
                f"Drag the right-edge midpoint handle of the {thumbnail} to increase only its width by {edge} px.",
                "drag",
                "crop-alt:edge",
                "crop:edge",
                ShapeResize("crop-alt", edge),
            ),
        )
    )
    for card, decoy, destination in (
        ("export-spec", "export-audit", "Review"),
        ("release-notes", "release-draft", "Done"),
    ):
        label = CARDS[card][0]
        tasks.append(
            Task(
                "canvas",
                card,
                f"Drag the {label} card to the {destination} column of the production board.",
                "drag",
                card,
                decoy,
                CardMove(card, destination),
            )
        )
    for tool, decoy in (
        ("save", "save-copy"),
        ("run", "run-file"),
        ("split", "split-terminal"),
        ("export", "export-log"),
        ("delete", "delete-branch"),
    ):
        label = TOOLS[tool][0]
        tasks.append(
            Task(
                "toolbar",
                tool,
                f"Click the {label} command in the workspace toolbar.",
                "click",
                tool,
                decoy,
                ToolClick(tool),
            )
        )
    return tuple(tasks)


def generate_episodes(seed: int = 927_614, variant_mode: VariantMode = "default") -> tuple[Episode, ...]:
    """Pair all variants of a task at the same seed and viewport."""
    variants: tuple[Variant, ...] = ("normal", "layout_shifted", "target_removed")
    if variant_mode == "stress":
        variants += ("shifted_and_removed",)
    elif variant_mode != "default":
        raise ValueError("Choose --variant-mode default or stress.")
    rng = random.Random(seed)
    episodes = []
    for index, task in enumerate(_tasks(rng)):
        app_seed = rng.getrandbits(32)
        viewport = VIEWPORTS[index % len(VIEWPORTS)]
        for variant in variants:
            episodes.append(
                Episode(
                    f"{task.app}-{task.name}-{variant}",
                    app_seed,
                    variant,
                    task,
                    viewport,
                )
            )
    return tuple(episodes)
