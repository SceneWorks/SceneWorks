"""Metadata and decision boundary regression tests; no inference imports."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from metrics import HUMAN, VIEWS, calibrate, choose_candidate, evaluate, interpretation, validate_corpus


class Qualification(unittest.TestCase):
    def scores(self):
        rows = []
        for category, base in [*((c, 10.) for c in HUMAN), ("generated", 80.), ("sceneworks", 75.)]:
            for i in range(20):
                for split in ("calibration", "test"):
                    views = ("original",) if split == "calibration" else VIEWS
                    for view in views:
                        rows.append({"category": category, "score": base + i/100,
                                     "family": split+"-family", "group": str(i), "split": split, "view": view})
        return rows

    def test_cutoffs_are_frozen_and_acceptance_discriminates(self):
        rows = self.scores()
        bands = calibrate(rows)
        self.assertEqual(interpretation(bands["low_below"], bands), "inconclusive")
        self.assertEqual(interpretation(bands["strong_at_or_above"], bands), "strong")
        self.assertTrue(evaluate(rows, bands)["original"]["meets_point_targets"])
        # Concentrating two errors in a single category cannot be hidden by pooling.
        for row in rows:
            if row["split"] == "test" and row["category"] == "cgi" and row["group"] in {"2", "3"}:
                row["score"] = 100
        self.assertEqual(calibrate(rows), bands)
        self.assertFalse(evaluate(rows, bands)["original"]["meets_point_targets"])
        # Extreme values in a derived view must not change the original-image result.
        for row in rows:
            if row["category"] == "cgi" and row["view"] == "resize-half":
                row["score"] = 0
        self.assertTrue(evaluate(rows, bands)["resize-half"]["meets_point_targets"])

    def test_saturation_and_missing_categories(self):
        rows = self.scores()
        for row in rows:
            if row["category"] == "cgi":
                row["score"] = 100
        bands = calibrate(rows)
        self.assertGreater(bands["strong_at_or_above"], 100)
        self.assertFalse(evaluate(rows, bands)["original"]["meets_point_targets"])
        self.assertIsNone(calibrate([r for r in rows if r["category"] != "cgi"]))
        self.assertFalse(evaluate([r for r in rows if r["category"] != "sceneworks"], bands)
                         ["original"]["complete_categories"])

    def test_selection_and_recall_do_not_use_test_data(self):
        rows = self.scores()
        bands = calibrate(rows)
        for row in rows:
            if row["split"] == "test" and row["category"] in ("generated", "sceneworks"):
                row["score"] = 0
        self.assertFalse(evaluate(rows, bands)["original"]["meets_point_targets"])
        self.assertEqual(choose_candidate({"first": {"calibration_recall": 0.8},
                                           "second": {"calibration_recall": 0.8}}), "first")

    def test_source_and_family_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            for split in ("calibration", "test"):
                data = split.encode()
                (root / split).write_bytes(data)
                records.append({"id": split, "path": split, "sha256": hashlib.sha256(data).hexdigest(),
                                "group": split, "split": split, "category": "generated", "family": split})
            validate_corpus(root, records)
            for field, error in [("family", "family leaks"), ("group", "group leaks"),
                                 ("sha256", "Duplicate"), ("path", "Corpus bytes differ")]:
                value = records[1][field]
                records[1][field] = records[0][field]
                with self.assertRaisesRegex(ValueError, error):
                    validate_corpus(root, records)
                records[1][field] = value


if __name__ == "__main__":
    unittest.main()
