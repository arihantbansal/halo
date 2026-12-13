"""Grading checks using the grading-relevant fields of the recorded Chromium states."""

from unittest import TestCase

from competition.glimmer_cua.browser.episodes import Action, generate_episodes


class BrowserGradingTest(TestCase):
    def test_selection_requires_exact_cells(self):
        episode = next(e for e in generate_episodes() if e.id == "sheet-range-layout_shifted")
        before = {"selected": [], "attempts": []}
        exact = ["B4", "C4", "D4", "E4", "B5", "C5", "D5", "E5", "B6", "C6", "D6", "E6", "B7", "C7", "D7", "E7"]
        for action, x, y, selected, expected in (
            ("drag(180, 330, 430, 470)", 550, 376, exact + ["B8", "C8", "D8", "E8"], "state_mismatch"),
            ("drag(178, 340, 399, 444)", 510, 355, exact, "success"),
        ):
            after = {
                "gridBounds": {"left": 13, "top": 149, "right": 869, "bottom": 619},
                "attempts": [{"target": "cell:B4", "up": {"x": x, "y": y}}],
                "selected": selected,
            }
            self.assertEqual(episode.verify_dom_state(before, after, Action.parse(action)), expected)

    def test_preview_overshoots_column_width(self):
        episodes = generate_episodes(133742, "stress")
        episode = next(e for e in episodes if e.id == "sheet-column-width-normal")
        before = {"colWidths": {"D": 100}, "attempts": []}
        after = {
            "gridBounds": {"left": 179, "top": 136, "right": 1093, "bottom": 594},
            "attempts": [{"target": "col:D", "up": {"x": 699, "y": 149}}],
            "colWidths": {"D": 154},
        }
        action = Action.parse("drag(336, 138, 364, 138)")
        self.assertEqual(episode.verify_dom_state(before, after, action), "state_mismatch")
