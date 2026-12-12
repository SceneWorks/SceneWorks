"""Scoring rules frozen before test inference. No model runtime dependencies."""
import hashlib
import json
import math
import random
import re
from collections import defaultdict

HUMAN = ("camera", "illustration", "screenshot", "cgi", "edited")
AI = ("generated", "sceneworks")
VIEWS = ("original", "jpeg-q75", "resize-half", "center-crop-75")
MAX_FALSE_POSITIVE = 0.05
MIN_RECALL = 0.70


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_corpus(root, rows, *, confirmation=False):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of corpus images")
    ids, digests, groups, families = set(), set(), {}, {}
    categories = HUMAN + (("generated",) if confirmation else AI)
    splits = ("test",) if confirmation else ("calibration", "test")
    coverage = set()
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in
               ("id", "path", "sha256", "group", "category", "split")):
            raise ValueError("Missing corpus identity, split, group or category")
        split, category = row["split"], row["category"]
        if split not in splits or category not in categories:
            raise ValueError(f"Unknown split or category for {row['id']}")
        coverage.add((split, category))
        if row["id"] in ids or row["sha256"] in digests or not re.fullmatch("[a-f0-9]{64}", row["sha256"]):
            raise ValueError(f"Duplicate identity/bytes or invalid digest for {row['id']}")
        ids.add(row["id"])
        digests.add(row["sha256"])
        if groups.setdefault(row["group"], split) != split:
            raise ValueError(f"Source group leaks between splits: {row['group']}")
        if category in AI:
            family = row.get("family")
            if not family or families.setdefault(family, split) != split:
                raise ValueError(f"Missing generator family or family leaks between splits: {row['id']}")
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or escaping corpus path for {row['id']}")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Corpus bytes differ for {row['id']}")
    missing = [(split, category) for split in splits
               for category in categories if (split, category) not in coverage]
    if missing:
        raise ValueError(f"Missing corpus split/categories: {missing}")


def calibrate(rows):
    # Each source image contributes its original score exactly once.
    rows = [r for r in rows if r["split"] == "calibration" and r["view"] == "original"]
    if {r["category"] for r in rows} != set(HUMAN + AI):
        return None
    by_category = {c: sorted(r["score"] for r in rows if r["category"] == c) for c in HUMAN}
    generated = sorted(r["score"] for r in rows if r["category"] == "generated")
    # Above this order statistic, at most floor(0.05*n) observations in each
    # negative category can be labeled strong, even when several scores tie.
    negative_ceiling = max(math.nextafter(values[-(len(values) // 20) - 1], math.inf)
                 for values in by_category.values())
    # When the tails overlap, abstain over the overlap. When they separate,
    # abstain over the gap that neither calibration population supports.
    positive_floor = generated[len(generated) // 20]
    return {"strong_at_or_above": max(negative_ceiling, positive_floor),
            "low_below": min(negative_ceiling, positive_floor)}


def interpretation(score, bands):
    if score >= bands["strong_at_or_above"]:
        return "strong"
    if score < bands["low_below"]:
        return "low"
    return "inconclusive"


def rate(rows, matched):
    n = len(rows)
    if not n:
        return {"count": 0, "total": 0, "rate": None, "wilson95": None}
    hits = sum(matched)
    p = hits / n
    z = 1.959963984540054
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    margin = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    result = {"count": hits, "total": n, "rate": p,
              "wilson95": [max(0, center-margin), min(1, center+margin)]}
    grouped = defaultdict(list)
    for row, hit in zip(rows, matched, strict=True):
        grouped[row["group"]].append(hit)
    result["source_groups"] = len(grouped)
    if len(grouped) < n:
        # Resample whole prompt/source groups together, retaining image weights.
        result["cluster_bootstrap95"] = None
        if len(grouped) > 1:
            rng = random.Random(7307)
            blocks = [(sum(g), len(g)) for g in grouped.values()]
            draws = []
            for _ in range(1000):
                sample = rng.choices(blocks, k=len(blocks))
                draws.append(sum(h for h, _ in sample) / sum(size for _, size in sample))
            draws.sort()
            result["cluster_bootstrap95"] = [draws[24], draws[974]]
    return result


def breakdown(rows, bands):
    groups = {c: [r for r in rows if r["category"] == c] for c in HUMAN + AI}
    results = {}
    for key, subset in groups.items():
        labels = [interpretation(r["score"], bands) for r in subset]
        results[key] = {label: rate(subset, [v == label for v in labels])
                        for label in ("strong", "inconclusive")}
    return results


def evaluate(rows, bands, *, require_app_smoke=True):
    report = {}
    for view in VIEWS:
        test = [r for r in rows if r["split"] == "test" and r["view"] == view]
        stats = breakdown(test, bands)
        family_stats = {}
        for fam in sorted({r["family"] for r in test if r["category"] == "generated"}):
            grouped = [r for r in test if r.get("family") == fam and r["category"] == "generated"]
            labels = [interpretation(r["score"], bands) for r in grouped]
            family_stats[fam] = {label: rate(grouped, [v == label for v in labels])
                                 for label in ("strong", "inconclusive")}
        required = HUMAN + (AI if require_app_smoke else ("generated",))
        available = all(stats[c]["strong"]["total"] for c in required)
        meets = available and all(stats[c]["strong"]["rate"] <= MAX_FALSE_POSITIVE for c in HUMAN)
        meets = meets and stats["generated"]["strong"]["rate"] >= MIN_RECALL
        report[view] = {"categories": stats, "generator_families": family_stats,
                        "complete_categories": available, "meets_point_targets": bool(meets)}
    return report


def choose_candidate(calibrations):
    # Input order breaks exact ties: author-approved primary first.
    eligible = [(name, r) for name, r in calibrations.items() if r is not None]
    if not eligible:
        return None
    return max(eligible, key=lambda pair: pair[1]["calibration_recall"])[0]
