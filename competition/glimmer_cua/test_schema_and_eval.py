import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from PIL import Image, ImageColor

from competition.glimmer_cua import build_dataset, eval_cua
from competition.glimmer_cua import generate_grpo_rollouts as grpo
from competition.glimmer_cua.preview_utils import (
    CYAN,
    compute_click_crop,
    crop_to_full,
    full_to_crop,
    normalized_pixel,
    parse_preview_action,
    render_preview,
    resolve_preview_action,
)
from competition.glimmer_cua.schema import normalize_xyxy, parse_action, score_click, score_drag


class SchemaTests(unittest.TestCase):
    def test_preview_edge_marker_and_crop_use_the_last_pixel_center(self):
        size = (201, 101)
        image = Image.new("RGB", size, "black")
        for point in (0, 1000):
            with self.subTest(point=point):
                rendered, bounds = render_preview(image, "click", (point, point))
                x = normalized_pixel(point, size[0]) - bounds[0]
                y = normalized_pixel(point, size[1]) - bounds[1]
                self.assertEqual(x, 0 if point == 0 else rendered.width - 1)
                self.assertEqual(y, 0 if point == 0 else rendered.height - 1)
                self.assertEqual(rendered.getpixel((x, y)), (0, 0, 0))
                self.assertEqual(rendered.getpixel((x + (10 if point == 0 else -10), y)), ImageColor.getrgb(CYAN))
                self.assertEqual(crop_to_full(point, point, bounds, *size), (point, point))
                self.assertEqual(full_to_crop(point, point, bounds, *size), (point, point))
        self.assertEqual(compute_click_crop(0, 1000, 2, 2), (0, 0, 2, 2))

    def test_review_fails_closed_across_crop_and_full_screen(self):
        size = (201, 101)
        proposal = parse_preview_action("click(0, 1000)", "click")
        bounds = compute_click_crop(*proposal["coords"], *size)
        self.assertEqual(
            resolve_preview_action("outside_crop()", "click", proposal, bounds=bounds, size=size),
            ("outside_crop", None),
        )
        self.assertEqual(
            resolve_preview_action("not_found()", "click", proposal, size=size),
            ("not_found", {"action": "not_found", "coords": [], "strict": True}),
        )
        self.assertEqual(
            resolve_preview_action("outside_crop()", "click", proposal, size=size),
            ("unresolved_no_action", None),
        )
        self.assertEqual(
            resolve_preview_action("keep()", "click", None, size=size),
            ("unresolved_no_action", None),
        )

    def test_normalized_boxes_clip_offscreen_without_using_image_dimensions(self):
        self.assertEqual(
            normalize_xyxy([1.223, -0.1, 0.7, 0.6], 0, 0, units="normalized"),
            [700.0, 0.0, 1000.0, 600.0],
        )

    def test_pixel_boxes_always_scale_to_screen_even_for_subpixel_bounds(self):
        self.assertEqual(normalize_xyxy([0, 0, 1, 1], 200, 100, units="pixels"), [0, 0, 5, 10])
        self.assertEqual(normalize_xyxy([-10, 20, 250, 120], 200, 100, units="pixels"), [0, 200, 1000, 1000])

    def test_auto_retains_both_legacy_paths(self):
        self.assertEqual(normalize_xyxy([0, 0, 1, 1], 200, 100), [0, 0, 1000, 1000])
        self.assertEqual(normalize_xyxy([10, 20, 50, 80], 200, 100), [50, 200, 250, 800])
        self.assertEqual(normalize_xyxy([0, 0, 1, 1], 2, 2), [0, 0, 500, 500])

    def test_integer_calls_use_the_original_coordinate_scale(self):
        for text, action, coords in (
            ("\nclick(1, 1)\t", "click", [1, 1]),
            ("drag(0, 1, 1, 0)", "drag", [0, 1, 1, 0]),
            ("click(0, 1000)", "click", [0, 1000]),
            ("not_found()", "not_found", []),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_action(text), {"action": action, "coords": coords, "strict": True})

    def test_only_fractional_unit_coordinates_use_the_larger_scale(self):
        for text, coords in (
            ("click(0.25, 1.0)", [250, 1000]),
            ("drag(0.0, .1, .9, 1.0)", [0, 100, 900, 1000]),
            ("click(1.0, 0.0)", [1, 0]),
            ("click(1, 0.25)", [1, 0.25]),
            ("click(100.0, 200.0)", [100, 200]),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_action(text)["coords"], coords)
                self.assertFalse(parse_action(text)["strict"])

    def test_strict_requires_a_single_complete_canonical_call(self):
        for text in (
            "click(1, 1)\nExplanation",
            "drag(1, 2, 3, 4) then stop.",
            "not_found()\nThe target is missing.",
            "click(1,\n2)",
            "`click(1, 1)`",
            "CLICK(1, 1)",
            "click (1, 1)",
            "click(+1, 1)",
        ):
            with self.subTest(text=text):
                self.assertFalse(parse_action(text)["strict"])

    def test_invalid_coordinates_are_never_parsed_as_actions(self):
        for text in (
            "click(-3.2, 1200)",
            "click(-1, 1)",
            "click(1, 1001)",
            "click(1, NaN)",
            "click(1, inf)",
            "drag(0, 1e999, 3, 4)",
            "click(1, 2, 3)",
            "drag (1, 2)",
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_action(text), {"action": "invalid", "coords": [], "strict": False})

    def test_lenient_uses_explicit_coordinates_before_abstention(self):
        for text, action, coords in (
            ("Avoid not_found and use click(42, 17).", "click", [42, 17]),
            ("Instead of not_found(), use drag(1, 2, 3, 4).", "drag", [1, 2, 3, 4]),
            ("Of 5 candidates, use (42, 17).", "click", [42, 17]),
            ('Use {"y": 17, "x": 42}.', "click", [42, 17]),
            ('Use {"action": "drag", "coords": [1, 2, 3, 4]}.', "drag", [1, 2, 3, 4]),
            ("I cannot see the target. not_found()", "not_found", []),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_action(text), {"action": action, "coords": coords, "strict": False})

    def test_lenient_rejects_unstructured_numbers_and_bare_prose_mentions(self):
        for text in (
            "There are 42 items and 17 pages.",
            "There were 2, 3 or 4 options at step 5.",
            "The string not_found occurs 7 times.",
            "doubleclick(1, 2)",
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_action(text, expected_task="click")["action"], "invalid")
        self.assertEqual(parse_action("(1, 2)", expected_task="drag")["action"], "invalid")

    def test_crop_replacement_scores_in_full_screen_space(self):
        width, height = 101, 73
        bounds = compute_click_crop(500, 500, width, height)
        local = parse_preview_action("click(1000, 0)", "click", cropped=True)
        bbox = [710, 275, 725, 280]
        self.assertFalse(score_click(local, bbox)["hit"])
        full = local | {"coords": list(crop_to_full(*local["coords"], bounds, width, height))}
        self.assertTrue(score_click(full, bbox)["strict_hit"])
        self.assertEqual(parse_action("outside_crop()", expected_task="click")["action"], "invalid")

    def test_scores_reject_nonfinite_and_out_of_range_predictions(self):
        box = [0, 0, 1000, 1000]
        for coord in (float("nan"), float("inf"), float("-inf"), -1, 1001):
            with self.subTest(coord=coord):
                click = {"action": "click", "coords": [coord, 1], "strict": True}
                drag = {"action": "drag", "coords": [0, 1, 1000, coord], "strict": True}
                miss = {"hit": False, "strict_hit": False, "dist": 1.0, "reward": -0.2}
                self.assertEqual(score_click(click, box), miss)
                self.assertEqual(score_drag(drag, box, box), miss | {"start_hit": False, "end_hit": False})

    def test_score_click_and_drag_keep_existing_hit_and_reward_fields(self):
        start, end = [0, 0, 2, 2], [998, 998, 1000, 1000]
        strict_click = score_click(parse_action("click(1, 1)"), start)
        self.assertEqual(strict_click, {"hit": True, "strict_hit": True, "dist": 0.0, "reward": 1.0})
        self.assertEqual(
            score_click(parse_action("Use (1, 1)."), start), strict_click | {"strict_hit": False, "reward": 0.85}
        )
        reverse_drag = parse_action("drag(1000, 1000, 0, 1)")
        self.assertFalse(score_drag(reverse_drag, start, end)["hit"])
        self.assertEqual(
            score_drag(reverse_drag, start, end, ordered=False), strict_click | {"start_hit": True, "end_hit": True}
        )


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _write_benchmark(self, name, *rows):
        (self.source / f"{name}.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")

    def test_cli_example_uses_the_supported_flag(self):
        self.assertIn("--eval-source", eval_cua.__doc__)
        self.assertNotIn("--eval_dir", eval_cua.__doc__)

    def test_cli_rejects_nonpositive_batch_sizes_before_loading_benchmarks(self):
        for size in ("0", "-2"):
            args = ["eval_cua.py", "--model_id", "unused", "--batch_size", size]
            with (
                self.subTest(size=size),
                patch.object(sys, "argv", args),
                self.assertRaisesRegex(ValueError, "--batch_size must be at least 1"),
            ):
                eval_cua.main()

    def test_local_loading_fails_for_missing_empty_or_unspecified_benchmarks(self):
        self._write_benchmark("webclick", {"id": "a"})
        with self.assertRaisesRegex(ValueError, "Missing benchmark 'screenspot_pro'"):
            eval_cua.load_eval_rows(str(self.source), ["webclick", "screenspot_pro"], 0)
        self._write_benchmark("screenspot_pro")
        with self.assertRaisesRegex(ValueError, "empty benchmarks.*screenspot_pro"):
            eval_cua.load_eval_rows(str(self.source), ["webclick", "screenspot_pro"], 0)
        with self.assertRaisesRegex(ValueError, "at least one benchmark"):
            eval_cua.load_eval_rows(str(self.source), [], 0)
        args = ["eval_cua.py", "--model_id", "unused", "--eval_source", str(self.source)]
        with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "Missing benchmark"):
            eval_cua.main()

    def test_local_eval_rejects_unverifiable_hub_revision(self):
        with self.assertRaisesRegex(ValueError, "--eval-revision"):
            eval_cua.load_eval_rows(str(self.source), ["webclick"], 0, revision="sealed")

    def test_hub_loading_fails_on_partial_benchmark_data(self):
        load_dataset = Mock(return_value=[{"benchmark": "webclick", "id": "a"}])
        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=load_dataset)}):
            with self.assertRaisesRegex(ValueError, "empty benchmarks.*screenspot_pro"):
                eval_cua.load_eval_rows("org/eval", ["webclick", "screenspot_pro"], 0)
            self.assertEqual(eval_cua.load_eval_rows("org/eval", ["webclick"], 1)["webclick"][0]["id"], "a")
        load_dataset.assert_called_with("org/eval", split="test")

    def test_local_image_paths_resolve_from_the_jsonl_and_absolute_paths_stay_intact(self):
        images = self.source / "images"
        images.mkdir()
        image_path = images / "first.png"
        Image.new("L", (9, 7)).save(image_path)
        self._write_benchmark("webclick", {"image_path": "images/first.png"}, {"image_path": str(image_path)})
        rows = eval_cua.load_eval_rows(str(self.source), ["webclick"], 0)["webclick"]
        self.assertEqual(rows[0]["image_path"], str(image_path.resolve()))
        self.assertEqual(rows[1]["image_path"], str(image_path))
        for row in rows:
            image = eval_cua.get_image(row)
            self.assertEqual((image.mode, image.size), ("RGB", (9, 7)))
        self.assertEqual(len(eval_cua.load_eval_rows(str(self.source), ["webclick"], 1)["webclick"]), 1)

    def test_text_guard_matches_the_exact_final_answer(self):
        self.assertEqual(len(eval_cua.GENERAL_PROBES), 20)
        for _, gold in eval_cua.GENERAL_PROBES:
            with self.subTest(gold=gold):
                self.assertTrue(eval_cua._general_answer_matches(f"The answer is **_{gold.lower()}_**.", gold))
        for answer, gold in (
            ("90", "9"),
            ("13", "3"),
            ("Tokyoto", "Tokyo"),
            ("9 or 90", "9"),
            ("-9", "9"),
            (".9", "9"),
            ("", "9"),
        ):
            with self.subTest(answer=answer, gold=gold):
                self.assertFalse(eval_cua._general_answer_matches(answer, gold))

    def test_zoom_back_projection_uses_floored_edges_and_clamps_to_crop(self):
        size = (101, 73)
        bounds = eval_cua._zoom_crop_bounds([500, 500], size)
        self.assertEqual(bounds, (27, 20, 73, 52))
        self.assertEqual(eval_cua._map_zoom_click([500, 500], bounds, size), [50 / 101 * 1000, 36 / 73 * 1000])
        self.assertEqual(eval_cua._map_zoom_click([-25, 1025], bounds, size), [27 / 101 * 1000, 52 / 73 * 1000])
        self.assertEqual(eval_cua._zoom_crop_bounds([1000, 1000], size), (55, 40, 101, 73))

    def test_muse_glimmer_bos_check_rejects_a_left_padded_double_bos(self):
        single = Mock(tolist=Mock(return_value=[[0, 200000, 201000]]))
        double = Mock(tolist=Mock(return_value=[[0, 200000, 200000]]))
        eval_cua.verify_prompt_bos(single, 0)
        with self.assertRaisesRegex(ValueError, "two BOS"):
            eval_cua.verify_prompt_bos(double, 0)

    def test_exclusion_argument_rejects_malformed_ids_and_missing_row_ids(self):
        exclusions = self.source / "exclude.json"
        exclusions.write_text('["good", true]', encoding="utf-8")
        args = [
            "eval_cua.py",
            "--model_id",
            "unused",
            "--eval_source",
            str(self.source),
            "--benchmarks",
            "webclick",
            "--exclude_ids_json",
            str(exclusions),
        ]
        self._write_benchmark("webclick", {})
        with patch.object(sys, "argv", args):
            with self.assertRaisesRegex(ValueError, "JSON list of string or integer item IDs"):
                eval_cua.main()
            exclusions.write_text('["good"]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "IDs to every 'webclick' row"):
                eval_cua.main()

    def _run_cli_with_predictions(
        self, outputs, exclusions=None, *, benchmarks="screenspot_pro,webclick", source=None, extra_args=()
    ):
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        torch.inference_mode.side_effect = nullcontext
        processor, model = MagicMock(), MagicMock()
        processor.tokenizer.pad_token_id = 0
        processor.tokenizer.eos_token_id = 1
        processor.tokenizer.decode.side_effect = lambda tokens, **_: tokens[0]
        processor.apply_chat_template.return_value = "<|begin_of_text|><|start|>assistant"
        tokenized_rows = []

        def tokenize(prompts=None, *, text=None, add_special_tokens=True, **_):
            rows = [
                ([] if add_special_tokens is False else [200000]) + [200000, 201000]
                for prompt in (text if text is not None else prompts)
                if prompt.startswith("<|begin_of_text|>")
            ]
            tokenized_rows.extend(rows)
            inputs = {"input_ids": Mock(shape=(len(rows), len(rows[0])), tolist=Mock(return_value=rows))}
            batch = MagicMock()
            batch.__getitem__.side_effect = inputs.__getitem__
            batch.to.return_value = inputs
            return batch

        processor.side_effect = processor.tokenizer.side_effect = tokenize
        batches = []
        for texts in outputs:
            batch = MagicMock()
            batch.__getitem__.side_effect = lambda key, texts=texts: Mock(
                tolist=Mock(return_value=[[t] for t in texts] if isinstance(key[0], slice) else [texts[0]])
            )
            batches.append(batch)
        model.generate.side_effect = batches
        transformers = SimpleNamespace(
            AutoModelForImageTextToText=SimpleNamespace(from_pretrained=Mock(return_value=model)),
            AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=processor)),
        )
        result_path = self.source / "result.json"
        args = [
            "eval_cua.py",
            "--model_id",
            "stub",
            "--eval_source",
            source or str(self.source),
            "--benchmarks",
            benchmarks,
            "--output_json",
            str(result_path),
            "--with_zoom",
            *extra_args,
        ]
        if exclusions is not None:
            exclusions_path = self.source / "exclude.json"
            exclusions_path.write_text(json.dumps(exclusions), encoding="utf-8")
            args.extend(["--exclude_ids_json", str(exclusions_path)])
        stdout = io.StringIO()
        with (
            patch.dict(sys.modules, {"torch": torch, "transformers": transformers}),
            patch.object(sys, "argv", args),
            redirect_stdout(stdout),
        ):
            self.assertEqual(eval_cua.main(), 0)
        self.assertEqual(model.generate.call_count, len(outputs))
        self.assertTrue(tokenized_rows and all(row[:2] == [200000, 201000] for row in tokenized_rows))
        return json.loads(result_path.read_text(encoding="utf-8")), stdout.getvalue(), processor

    def test_cli_reports_full_and_holdout_scores_using_the_same_predictions(self):
        Image.new("RGB", (101, 73)).save(self.source / "test.png")
        row = {"image_path": "test.png", "bbox": [494, 492, 496, 494], "task_type": "click", "instruction": "Click OK"}
        self._write_benchmark("screenspot_pro", row | {"id": "gate"}, row | {"id": "holdout"})
        self._write_benchmark("webclick", row | {"id": 123, "bbox": [400, 400, 600, 600]})
        outputs = [
            ["click(495, 493)", "click(500, 500)"],
            ["not_found()", "click(500, 500)"],
            ["click(500, 500)"],
        ]
        outputs.extend([gold if gold != "9" else "90"] for _, gold in eval_cua.GENERAL_PROBES)

        result, stdout, processor = self._run_cli_with_predictions(outputs, exclusions=["gate"])
        self.assertEqual([im.size for im in processor.call_args_list[1].kwargs["images"]], [(45, 33), (46, 32)])
        self.assertEqual(result["summaries"]["screenspot_pro"]["hit_rate"], 0.5)
        self.assertEqual(result["summaries"]["screenspot_pro_zoom"]["hit_rate"], 1.0)
        self.assertEqual(result["summaries"]["general_text_guard_20"], {"n": 20, "acc": 0.95})
        self.assertEqual(result["macro_hit_rate"], 0.75)
        self.assertEqual(result["holdout"]["macro_hit_rate"], 0.5)
        holdout = result["holdout"]["summaries"]
        self.assertEqual((holdout["screenspot_pro"]["n"], holdout["screenspot_pro"]["hit_rate"]), (1, 0.0))
        self.assertEqual((holdout["screenspot_pro_zoom"]["n"], holdout["screenspot_pro_zoom"]["hit_rate"]), (1, 1.0))
        self.assertIn("MACRO_HIT_RATE=0.7500", stdout)
        self.assertIn("HOLDOUT_MACRO_HIT_RATE=0.5000", stdout)

        result, stdout, _ = self._run_cli_with_predictions(outputs, exclusions=[123])
        self.assertEqual(result["macro_hit_rate"], 0.75)
        self.assertIsNone(result["holdout"]["macro_hit_rate"])
        self.assertIsNone(result["holdout"]["summaries"]["webclick"]["hit_rate"])
        self.assertIn("[webclick holdout] hit=n/a (n=0)", stdout)

        result, _, _ = self._run_cli_with_predictions(outputs)
        self.assertNotIn("holdout", result)

    def test_exclude_gate360_preserves_batches_and_scores_only_holdout_rows(self):
        Image.new("RGB", (100, 100)).save(self.source / "test.png")
        row = {"image_path": "test.png", "bbox": [400, 400, 600, 600], "task_type": "click", "instruction": "OK"}
        self._write_benchmark(
            "screenspot_pro",
            row | {"id": "gate", "is_gate360": True},
            row | {"id": "first", "is_gate360": False},
            row | {"id": "second", "is_gate360": False},
        )
        args = ["--exclude-gate360", "--no-text-guard"]
        first_batch = ["click(0, 0)", "click(500, 500)"]
        second_batch = ["click(0, 0)"]
        result, _, _ = self._run_cli_with_predictions(
            [first_batch, second_batch, first_batch, second_batch],
            exclusions=["second"],
            benchmarks="screenspot_pro",
            extra_args=[*args, "--batch-size", "2"],
        )
        self.assertEqual(result["cohort"], "gate360_excluded")
        self.assertEqual(result["n_items"], 2)
        self.assertEqual(result["strict_macro_hit_rate"], 0.5)
        self.assertEqual(result["enhanced_macro"]["strict_hit_rate"], 0.5)
        self.assertNotIn(eval_cua.TEXT_GUARD, result["summaries"])
        for bench in ("screenspot_pro", eval_cua.ZOOM):
            self.assertEqual(result["summaries"][bench]["n"], 2)
            self.assertEqual(result["holdout"]["summaries"][bench]["n"], 1)
            self.assertEqual(result["holdout"]["summaries"][bench]["strict_hit_rate"], 1.0)

        batch = first_batch + second_batch
        capped, _, _ = self._run_cli_with_predictions(
            [batch, batch], benchmarks="screenspot_pro", extra_args=[*args, "--max-per-bench", "1"]
        )
        self.assertEqual(capped["n_items"], 1)
        self.assertEqual(capped["strict_macro_hit_rate"], 1.0)
        self.assertEqual(capped["enhanced_macro"]["strict_hit_rate"], 1.0)

    def test_exclude_gate360_validates_labels(self):
        args = [
            "eval_cua.py",
            "--model-path",
            "stub",
            "--eval-source",
            str(self.source),
            "--benchmarks",
            "webclick",
            "--exclude-gate360",
        ]
        for row, error in (
            ({}, "boolean is_gate360"),
            ({"is_gate360": "false"}, "boolean is_gate360"),
            ({"is_gate360": True}, "left no rows"),
        ):
            with self.subTest(row=row), patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, error):
                self._write_benchmark("webclick", row)
                eval_cua.main()

    def test_hub_eval_revision_is_independent_of_model_revision(self):
        def load_dataset(source, *, split, token, revision):
            row = {
                "benchmark": "webclick",
                "task_type": "click",
                "instruction": "OK",
                "image": Image.new("RGB", (8, 8)),
            }
            boxes = {("org/eval", "test", False, "sealed"): [400, 400, 600, 600]}
            return [row | {"bbox": boxes[source, split, token, revision]}]

        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=load_dataset)}):
            result, _, _ = self._run_cli_with_predictions(
                [["click(500, 500)"]],
                source="org/eval",
                benchmarks="webclick",
                extra_args=["--no-text-guard", "--eval-revision", "sealed", "--revision", "model"],
            )
        self.assertEqual(result["revision"], "model")
        self.assertEqual(result["eval_source"], "org/eval")
        self.assertEqual(result["eval_revision"], "sealed")
        self.assertEqual(result["strict_macro_hit_rate"], 1.0)

    def test_add_special_tokens_true_is_rejected(self):
        args = ["eval_cua.py", "--model-path", "stub", "--add-special-tokens", "true"]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            eval_cua.main()
        self.assertNotEqual(ctx.exception.code, 0)


class V2PipelineUnitTest(unittest.TestCase):
    def test_v2_zero_overlap_audit_invariants(self):
        audit_path = Path(__file__).with_name("v2_zero_overlap_audit.json")
        self.assertTrue(audit_path.is_file(), "v2_zero_overlap_audit.json must be shipped in glimmer_cua/")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit.get("seed"), 20261208)
        self.assertEqual(audit["accepted_eval_overlaps"], 0)
        self.assertEqual(audit["cross_split_md5_or_dhash_matches"], 0)
        self.assertEqual(audit["audited_export_images"], 25600)
        self.assertEqual(
            audit["split_totals"], {"sft_train": 20350, "sft_val": 700, "grpo_pool": 5500, "abstention": 100}
        )

    def test_v2_dhash_blocklist_catches_exact_and_near_duplicate_images(self):
        rng = random.Random(123)
        base = Image.new("RGB", (64, 64))
        base.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(64 * 64)])
        distinct = Image.new("RGB", (64, 64))
        distinct.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(64 * 64)])

        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp)
            images_dir = eval_dir / "images"
            images_dir.mkdir()
            sealed_img = images_dir / "sealed.png"
            base.save(sealed_img)
            for bench in ("screenspot_pro", "dragon_eval", "webclick", "screenspot_v2"):
                (eval_dir / f"{bench}.jsonl").write_text(
                    json.dumps({"id": f"{bench}_0", "image_path": str(sealed_img)}) + "\n", encoding="utf-8"
                )
            with self.assertRaisesRegex(ValueError, "Restore all 1581 sealed rows"):
                build_dataset.load_eval_blocklist(eval_dir)
            tiny_counts = dict.fromkeys(("screenspot_pro", "dragon_eval", "webclick", "screenspot_v2"), 1)
            with (
                patch.dict(build_dataset.EVAL_ITEMS, tiny_counts, clear=True),
                patch.object(build_dataset, "EVAL_UNIQUE_IMAGES", 1),
            ):
                blocklist = build_dataset.load_eval_blocklist(eval_dir)
            base_md5, base_dhash = build_dataset.fingerprint(base)
            dist_md5, dist_dhash = build_dataset.fingerprint(distinct)
            self.assertTrue(blocklist.is_eval_overlap(base_md5, base_dhash))
            # Flip 3 bits in the 64-bit dHash (Hamming <= 4 must still be blocked!)
            self.assertTrue(blocklist.is_eval_overlap("different-md5", base_dhash ^ 0b10101))
            # Flip 10 bits (Hamming > 4 with distinct MD5 should not match)
            self.assertFalse(blocklist.is_eval_overlap("different-md5", base_dhash ^ 0x3FF))
            self.assertFalse(blocklist.is_eval_overlap(dist_md5, dist_dhash))

    def test_v2_grpo_sharp_reward_and_reserved_prompts(self):
        drag_row = {
            "task_type": "drag",
            "start_bbox": [190, 490, 210, 510],
            "end_bbox": [790, 490, 810, 510],
            "ordered": True,
        }
        hit_strict, r_strict = grpo.sharp_reward(
            parse_action("drag(200, 500, 800, 500)", expected_task="drag"), drag_row
        )
        hit_malformed, r_malformed = grpo.sharp_reward(
            parse_action("Sure: drag(200, 500, 800, 500)", expected_task="drag"), drag_row
        )
        hit_miss, r_miss = grpo.sharp_reward(parse_action("drag(200, 500, 500, 500)", expected_task="drag"), drag_row)
        self.assertTrue(hit_strict)
        self.assertFalse(hit_malformed)
        self.assertFalse(hit_miss)
        self.assertEqual(r_strict, 1.0)
        self.assertLess(r_malformed, r_strict)
        self.assertLess(r_miss, r_strict)

        pool = [
            {
                "task_type": "click" if dom == "click" else "drag",
                "domain": dom,
                "area_frac": 0.002,
                "image_path": f"{dom}_{i}.jpg",
                "md5": f"{dom}_{i}",
            }
            for dom in grpo.STRATA
            for i in range(1200 if dom == "click" else 350)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            reserve = Path(tmp) / "reserve.json"
            val1, mine1 = grpo.reserved_prompts(pool, random.Random(42), reserve=reserve)
            val2, mine2 = grpo.reserved_prompts(pool, random.Random(42), reserve=reserve)
            self.assertEqual(len(val1), grpo.VAL_GROUPS)
            self.assertEqual([grpo.pool_row_id(r) for r in val1], [grpo.pool_row_id(r) for r in val2])
            self.assertFalse({grpo.pool_row_id(r) for r in val1} & {grpo.pool_row_id(r) for r in mine1})
            self.assertEqual(len(mine1), len(mine2))

    def test_strict_macro_averages_exact_counts_before_rounding_and_prints_strict_first(self):
        # Exact 4,655 holdout counts from full_v2_sealed_eval_results.json:
        # Base strict: 57.0928...% -> 0.5709; v2 strict: 70.4757...% -> 0.7048; delta = +13.3829 pp.
        # Pre-rounding per-benchmark rates would wrongly yield 0.7047 for v2!
        benches = ("screenspot_pro", "dragon_eval", "webclick", "screenspot_v2")
        v2_summaries = {
            "screenspot_pro": {
                "n": 1458,
                "strict_hits": 881,
                "hits": 882,
                "strict_hit_rate": 0.6043,
                "hit_rate": 0.6049,
            },
            "dragon_eval": {"n": 880, "strict_hits": 295, "hits": 295, "strict_hit_rate": 0.3352, "hit_rate": 0.3352},
            "webclick": {"n": 1045, "strict_hits": 961, "hits": 961, "strict_hit_rate": 0.9196, "hit_rate": 0.9196},
            "screenspot_v2": {
                "n": 1272,
                "strict_hits": 1221,
                "hits": 1221,
                "strict_hit_rate": 0.9599,
                "hit_rate": 0.9599,
            },
            eval_cua.TEXT_GUARD: {"n": 20, "strict_hits": 20, "hits": 20, "strict_hit_rate": 1.0, "hit_rate": 1.0},
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            reported = eval_cua._report_macro([*benches, eval_cua.TEXT_GUARD], v2_summaries)
        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(lines[0], "STRICT_MACRO_HIT_RATE=0.7048")
        self.assertEqual(lines[1], "LENIENT_MACRO_HIT_RATE=0.7049")
        self.assertEqual(lines[2], "MACRO_HIT_RATE=0.7048")
        self.assertEqual(reported["strict_macro_hit_rate"], 0.7048)
        self.assertEqual(reported["lenient_macro_hit_rate"], 0.7049)
        self.assertEqual(reported["macro_hit_rate"], 0.7048)


if __name__ == "__main__":
    unittest.main()
