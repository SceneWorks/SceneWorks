"""Exercise prospective selection and disjointness without model execution."""
import math
import unittest

from confirm import CATEGORIES, NAMES, blend, check_disjoint, fit, fit_robust, prompt_strata, verify_prompt_registry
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

    def test_maximin_respects_each_cohorts_negative_budget_and_lower_positive_floor(self):
        def cohort(n, human_scores, ai_scores):
            rows = []
            for c in HUMAN:
                values = human_scores + [1.]*(n-len(human_scores)) if c == "cgi" else [1.]*n
                rows.extend({"category": c, "components": dict.fromkeys(NAMES, v)} for v in values)
            rows.extend({"category": "generated", "components": dict.fromkeys(NAMES, v)} for v in ai_scores)
            return rows
        first = cohort(100, [91., 90., 89., 30.], [60.]*5 + [95.]*95)
        second = cohort(80, [98., 97., 70.], [20.]*10 + [90.]*70)
        best, trials = fit_robust(first, second)
        self.assertEqual(len(trials), 9)
        self.assertEqual(best["frontier_weight"], 0.)
        self.assertGreater(best["bands"]["strong_at_or_above"], 70.)
        self.assertAlmostEqual(best["bands"]["low_below"], 20.)
        self.assertEqual(best["exploratory_strong_counts"]["opened_confirmation"]["cgi"], 2)
        self.assertAlmostEqual(best["worst_cohort_recall"], 70/80)

    def test_prompt_registry_preserves_unknowns_and_refuses_known_cross_source_duplicates(self):
        known = "a"*64
        new = "b"*64
        prior = [{"category": "generated", "group": "old"}]
        manifest = {"prior_prompt_sha256": {"old": known}, "images": [
            {"category": "generated", "id": "gen1", "source": {"prompt_sha256": new}},
            {"category": "generated", "id": "gen2", "source": {"prompt_identity": "unavailable"}},
        ]}
        summary = verify_prompt_registry(manifest, prior)
        self.assertEqual((summary["fresh_known_prompts"], summary["fresh_unknown_prompts"]), (1, 1))
        predictions = [{"category": "generated", "id": i, "group": i, "score": score, "view": "original"}
                       for i, score in [("gen1", 95), ("gen2", 50)]]
        stats = prompt_strata(predictions, {"strong_at_or_above": 90, "low_below": 20},
                              {"sources": {r["id"]: r for r in manifest["images"]}})["original"]
        self.assertEqual(stats["known"]["strong"]["count"], 1)
        self.assertEqual(stats["unavailable"]["inconclusive"]["count"], 1)
        for digest in (known, new, "bad"):
            manifest["images"][1]["source"] = {"prompt_sha256": digest}
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_prompt_registry(manifest, prior)
        manifest["prior_prompt_sha256"] = {}
        with self.assertRaisesRegex(ValueError, "every prior"):
            verify_prompt_registry(manifest, prior)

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
