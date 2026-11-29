"""Exercise prospective selection and disjointness without model execution."""
import math
import unittest

from confirm import CATEGORIES, NAMES, blend, check_disjoint, fit
from metrics import HUMAN, VIEWS, evaluate


class Confirmation(unittest.TestCase):
    def test_logit_mixture_handles_saturation_and_endpoints(self):
        for x, weight in ((0., 0.), (100., 1.)):
            result = blend({NAMES[int(weight)]: x}, weight)
            self.assertTrue(0 < result < 100)
        self.assertAlmostEqual(blend(dict(zip(NAMES, (10., 90.))), .5), 50.)
        with self.assertRaisesRegex(ValueError, "Invalid component"):
            blend({NAMES[0]: math.nan}, 0.)

    def test_calibration_handles_ties_and_prefers_the_first_single_model(self):
        rows = []
        for c in CATEGORIES:
            scores = ([10.]*97 + [60., 60., 90.]) if c in HUMAN else [20.]*25 + [80.]*225
            rows += [{"category": c, "components": dict.fromkeys(NAMES, v)} for v in scores]
        best, trials = fit(rows)
        self.assertEqual(len(trials), 9)
        self.assertEqual(best["frontier_weight"], 0.)
        self.assertEqual(best["strong_counts"]["generated"], 225)
        for trial in trials:
            self.assertTrue(all(trial["strong_counts"][c] <= 2 for c in HUMAN))
        self.assertLess(best["bands"]["low_below"], best["bands"]["strong_at_or_above"])
        with self.assertRaisesRegex(ValueError, "requires all"):
            fit(rows[:-1])

    def test_pilot_and_development_leakage(self):
        row = {"id": "a", "sha256": "digest", "group": "source", "family": "model-family"}
        for k, value in row.items():
            with self.assertRaisesRegex(ValueError, k):
                check_disjoint([{k: value.upper()}], [row])

    def test_confirmation_keeps_category_and_recall_gates_without_app_smoke(self):
        scores = [{"split": "test", "view": v, "group": f"{c}-{i}", "category": c,
                   "score": 99 if c == "generated" else 1, "family": "held-out"}
                  for c in CATEGORIES for i in range(20) for v in VIEWS]
        bands = {"strong_at_or_above": 80., "low_below": 25.}
        self.assertTrue(evaluate(scores, bands, require_app_smoke=False)["original"]["meets_point_targets"])
        for r in scores:
            if r["category"] == "cgi" and r["group"] in ("cgi-0", "cgi-1"):
                r["score"] = 90.
        self.assertFalse(evaluate(scores, bands, require_app_smoke=False)["original"]["meets_point_targets"])
        self.assertFalse(evaluate([r for r in scores if r["category"] != "cgi"], bands,
                                  require_app_smoke=False)["original"]["complete_categories"])
