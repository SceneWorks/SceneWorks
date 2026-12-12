"""Non-inference regression tests for regional qualification."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from regional import (
    CANDIDATES,
    fit_threshold,
    histograms,
    join_global,
    load_models,
    patch_starts,
    pixel_average_precision,
    require_isolated_workflow,
    summarize,
    threshold_metrics,
    verify_cases,
    write_json,
)
from regional_prepare import group_digest, read_edit_mask, split_for


class RegionalTests(unittest.TestCase):
    def test_native_patch_grid_includes_edges_and_small_image(self):
        self.assertEqual(patch_starts(192), [0])
        self.assertEqual(patch_starts(448), [0, 224])
        self.assertEqual(patch_starts(1024), [0, 224, 448, 672, 800])

    def test_magicbrush_mask_uses_alpha_including_antialiasing(self):
        pixels = Image.fromarray(np.array([
            [[0, 0, 0, 255], [255, 255, 255, 255]],
            [[15, 20, 25, 0], [190, 180, 170, 254]],
        ], dtype=np.uint8))

        def embedded(image):
            data = io.BytesIO()
            image.save(data, format="PNG")
            return {"bytes": data.getvalue()}

        mask = read_edit_mask(embedded(pixels))
        self.assertEqual(mask.size, pixels.size)
        self.assertEqual(list(mask.get_flattened_data()), [0, 0, 255, 255])
        with self.assertRaisesRegex(ValueError, "Expected an RGBA MagicBrush edit mask"):
            read_edit_mask(embedded(pixels.convert("RGB")))

    def test_pixel_average_precision_does_not_promote_tied_background(self):
        labels = np.array([[True, False], [False, False]])
        ties = histograms(np.zeros((2, 2), dtype=np.uint8), labels)
        match = histograms(np.array([[255, 0], [0, 0]], dtype=np.uint8), labels)
        self.assertEqual(pixel_average_precision(ties), 0.25)
        self.assertEqual(pixel_average_precision(match), 1.0)
        self.assertEqual(threshold_metrics(match, 0.7)["iou"], 1.0)

    def test_global_scores_are_bound_to_the_pixels(self):
        rows = [{"id": "example", "input_sha256": "abcd"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            manifest = {
                "schema_version": 1,
                "global_profile": "qualification",
                "scorer": {"id": "selected"},
                "low_score_threshold": 35.0,
                "scores": {"example": {"score": 12.0, "input_sha256": "abcd"}},
            }
            write_json(path, manifest)
            source = join_global(rows, path)
            self.assertEqual(source["low_score_threshold"], 35.0)
            self.assertEqual(source["global_profile"], "qualification")
            self.assertEqual(rows[0]["whole_image_score"], 12.0)
            manifest["scores"]["example"]["input_sha256"] = "unexpected"
            write_json(path, manifest)
            with self.assertRaisesRegex(ValueError, "Unverified global score"):
                join_global(rows, path)

    def test_group_rows_must_be_disjoint(self):
        cases = [
            {"id": "a", "group": "paired", "split": "calibration", "mask": {"sha256": "mask"},
             "image": {"sha256": "image-a"}},
            {"id": "b", "group": "paired", "split": "test", "mask": None,
             "image": {"sha256": "image-b"}},
        ]
        with self.assertRaisesRegex(ValueError, "Invalid edited/pristine group"):
            verify_cases(cases)
        cases[1]["split"] = cases[0]["split"]
        verify_cases(cases)
        self.assertEqual(len(group_digest("242679")), 64)
        self.assertIn(split_for("242679"), {"calibration", "test"})

    def regional_rows(self, *, low_pristine, high_pristine=0, unscored_pristine=0, false_alerts=0):
        labels = np.zeros((100, 100), dtype=np.bool_)
        labels[10:30, 10:30] = True
        pristine = np.zeros_like(labels)
        zeros = np.zeros_like(labels, dtype=np.uint8)
        localized = np.where(labels, 255, 0).astype(np.uint8)

        def row(split, mask, global_value=None, false_alert=False):
            case = {
                "split": split,
                "mask_fraction": float(mask.mean()),
                "hist": {
                    "susy": histograms(zeros, mask),
                    "authentilens": histograms(localized if mask.any() or false_alert else zeros, mask),
                },
            }
            if global_value is not None:
                case["whole_image_score"] = global_value
            return case

        rows = [row("calibration", labels), row("calibration", pristine)]
        self.assertEqual(fit_threshold(rows, "susy"), 1.0)
        rows += [row("test", labels, 20) for _ in range(20)]
        rows += [row("test", labels, 35), row("test", labels, 80)]
        rows += [row("test", pristine, 20, index < false_alerts) for index in range(low_pristine)]
        rows += [row("test", pristine, 35) for _ in range(high_pristine)]
        rows += [row("test", pristine) for _ in range(unscored_pristine)]
        return rows

    def test_calibration_budget_and_low_global_scores_are_independent(self):
        evidence = summarize(self.regional_rows(low_pristine=40, high_pristine=1), {"low_score_threshold": 35, "global_profile": "qualification"})
        self.assertEqual(evidence["small_test_low_global_count"], 20)
        self.assertEqual(evidence["pristine_test_low_global_count"], 40)
        self.assertTrue(evidence["regional_gate"]["passed_for_test_scope"])
        self.assertEqual(set(evidence["methods"]), set(CANDIDATES))

    def test_low_global_pristine_alerts_use_the_conditioned_denominator(self):
        evidence = summarize(
            self.regional_rows(low_pristine=3, high_pristine=97, false_alerts=3),
            {"low_score_threshold": 35, "global_profile": "qualification"},
        )
        methods = evidence["methods"]["authentilens"]
        all_alerts = methods["all_test"]["pristine_alerts"]
        low_alerts = methods["small_low_global_test"]["pristine_alerts"]
        self.assertEqual((all_alerts["count"], all_alerts["of"], all_alerts["rate"]), (3, 100, 0.03))
        self.assertEqual((low_alerts["count"], low_alerts["of"], low_alerts["rate"]), (3, 3, 1))
        self.assertEqual(low_alerts["wilson_95_ci"][1], 1)
        gate = evidence["regional_gate"]
        self.assertTrue(gate["complete_pristine_global_scores"])
        self.assertTrue(gate["all_pristine_false_alert_ci_upper_at_most_0_10"])
        self.assertFalse(gate["at_least_40_low_global_pristine_test_sources"])
        self.assertFalse(gate["low_global_pristine_false_alert_ci_upper_at_most_0_10"])
        self.assertFalse(gate["passed_for_test_scope"])

    def test_missing_pristine_scores_prevent_regional_qualification(self):
        evidence = summarize(
            self.regional_rows(low_pristine=40, unscored_pristine=1), {"low_score_threshold": 35, "global_profile": "qualification"}
        )
        gate = evidence["regional_gate"]
        self.assertEqual(evidence["pristine_test_global_scored_count"], 40)
        self.assertTrue(gate["at_least_40_low_global_pristine_test_sources"])
        self.assertFalse(gate["complete_pristine_global_scores"])
        self.assertFalse(gate["passed_for_test_scope"])

    def test_pilot_global_scores_retain_metrics_without_qualifying(self):
        evidence = summarize(
            self.regional_rows(low_pristine=40), {"low_score_threshold": 35, "global_profile": "pilot"}
        )
        self.assertEqual(evidence["small_test_low_global_count"], 20)
        self.assertTrue(evidence["regional_gate"]["low_global_pristine_false_alert_ci_upper_at_most_0_10"])
        self.assertFalse(evidence["regional_gate"]["qualification_global_profile"])
        self.assertFalse(evidence["regional_gate"]["passed_for_test_scope"])

    def test_checkpoint_loader_refuses_use_outside_the_workflow(self):
        with patch.dict("regional.os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "unprivileged offline Linux Actions"):
                load_models(Path("/unused"))

    def test_workflow_marker_requires_unprivileged_loopback_only_namespace(self):
        env = {"GITHUB_ACTIONS": "true", "SCENEWORKS_IMAGE_ANALYSIS_OFFLINE": "1"}
        with patch.dict("regional.os.environ", env, clear=True):
            with patch("regional.sys.platform", "linux"), patch("regional.os.geteuid", return_value=1001):
                with patch("regional.Path.read_text", return_value="header\nheader\nlo: 0\n"):
                    require_isolated_workflow()
                with patch("regional.Path.read_text", return_value="header\nheader\nlo: 0\neth0: 0\n"):
                    with self.assertRaisesRegex(RuntimeError, "must contain only loopback"):
                        require_isolated_workflow()
            with patch("regional.sys.platform", "linux"), patch("regional.os.geteuid", return_value=0):
                with self.assertRaisesRegex(RuntimeError, "unprivileged offline Linux Actions"):
                    require_isolated_workflow()


if __name__ == "__main__":
    unittest.main()
