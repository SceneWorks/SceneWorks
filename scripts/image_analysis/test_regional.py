"""Non-inference regression tests for regional qualification."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from regional import (
    CANDIDATES,
    fit_threshold,
    histograms,
    join_global,
    patch_starts,
    pixel_average_precision,
    summarize,
    threshold_metrics,
    verify_cases,
    write_json,
)
from regional_prepare import group_digest, split_for


class RegionalTests(unittest.TestCase):
    def test_native_patch_grid_includes_edges_and_small_image(self):
        self.assertEqual(patch_starts(192), [0])
        self.assertEqual(patch_starts(448), [0, 224])
        self.assertEqual(patch_starts(1024), [0, 224, 448, 672, 800])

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
                "scorer": {"id": "selected"},
                "low_score_threshold": 35.0,
                "scores": {"example": {"score": 12.0, "input_sha256": "abcd"}},
            }
            write_json(path, manifest)
            self.assertEqual(join_global(rows, path)["low_score_threshold"], 35.0)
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

    def test_calibration_budget_and_low_global_scores_are_independent(self):
        labels = np.zeros((100, 100), dtype=np.bool_)
        labels[10:30, 10:30] = True
        pristine = np.zeros_like(labels)
        zeros = np.zeros_like(labels, dtype=np.uint8)
        localized = np.where(labels, 255, 0).astype(np.uint8)

        def row(split, mask, global_value=None):
            case = {
                "split": split,
                "mask_fraction": float(mask.mean()),
                "hist": {
                    "susy": histograms(zeros, mask),
                    "authentilens": histograms(localized if mask.any() else zeros, mask),
                },
            }
            if global_value is not None:
                case["whole_image_score"] = global_value
            return case

        rows = [row("calibration", labels), row("calibration", pristine)]
        self.assertEqual(fit_threshold(rows, "susy"), 1.0)
        rows += [row("test", labels, 20) for _ in range(20)]
        rows += [row("test", labels, 35), row("test", labels, 80)]
        rows += [row("test", pristine) for _ in range(40)]
        evidence = summarize(rows, {"low_score_threshold": 35})
        self.assertEqual(evidence["small_test_low_global_count"], 20)
        self.assertTrue(evidence["regional_gate"]["passed_for_test_scope"])
        self.assertEqual(set(evidence["methods"]), set(CANDIDATES))


if __name__ == "__main__":
    unittest.main()
