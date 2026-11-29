"""Fit a fixed two-detector mixture on prior scores; confirm on fresh images."""
import argparse
import hashlib
import json
import math
import os
import platform
import resource
import re
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter
from importlib import metadata
from pathlib import Path

from metrics import HUMAN, VIEWS, evaluate, interpretation, rate, read_json, validate_corpus, write_json
from models import ASSETS, CANDIDATES, CANDIDATE_SETS, load_detector, sha256, stage
from qualify import assert_dispatch, rgb, score_image, source_counts, views

ROOT = Path(__file__).resolve().parent
DEVELOPMENT = {
    "source_sha": "e2103f11644628f6fa9af00261220de8dde91f73",
    "run_id": "46303821501", "run_attempt": "1", "artifact_id": "15327656706",
    "artifact_sha256": "5800c808c0ca96b01200c2dc2cc33c3bdf4916c7f9b1b8571785a97a1c878505",
    "corpus_sha256": "64c1584f61ef7ff438f47cc927f9c9bc9c1a0c40a340649477abce9444006f73",
    "source_manifest_sha256": "52188d99d191f91156c7aa5b68f6b34f4e1b7b856e243f805c32c5f7c9ed3061",
}
OPENED_CONFIRMATION = {
    "source_sha": "a940b68511578bf3a11d8f295ad2b336a1393b4f",
    "run_id": "46306367102", "run_attempt": "1", "artifact_id": "15328372360",
    "artifact_sha256": "ece3ad7a29d7443681de7f264c5005d34ba0875853b8629772c6fe374e7060fb",
    "corpus_sha256": "512412ac609a55edc76782600ccbc09330581e9baa9886ab25d5712d5c852250",
    "source_manifest_sha256": "bf61362c726e7d1dd639b3595135372e5c8d35c4c5c2aea2d2af57f0eea35a75",
}
NAMES = CANDIDATE_SETS["frontier"]
GRID = tuple(i/8 for i in range(9))
EPS = 1e-12
CATEGORIES = HUMAN + ("generated",)
# Only these eight pilot images changed bytes after corpus-pilot.json's
# source hashes were checked (conventional edits). From corpus.json in
# artifact 15326505613, pilot run 46301190280 attempt 1.
PILOT_EDITED_HASHES = (
    "02922318404fb3804d112a9a9544d750cd2947b27b1678842a01f52f5f21e8cf",
    "56d2f46cde02e99a4ec6194dc3ace9193220a2602f96880f7ea28fb30e905699",
    "49bd215de3bd14a27be64755f49e70c698c9ed9321c6269f2bb59fcdb3c3c9c8",
    "619d2fb07faa536dd1967eeb7f922a1d187d5b32a957d8f5c6013e36a2cc2d7d",
    "14306ff85fec1068e8f1ce492d62f1e8ef64fb1c75f6f88121359bc4cd4dd38e",
    "32f044aa2aba135267c2745d72d6889222e093f7e8a2607932721fa1aee1de4e",
    "b430ee3b15625d59ea9169fc9921215df86db6990ded17448aa017dae9d2064c",
    "ad07188b8de14d2afbe37ff7bbb421925b980ce8b30cfba9de61ca7dfd3de837",
)


def blend(parts, frontier_weight):
    total = 0.0
    for name, weight in zip(NAMES, (1-frontier_weight, frontier_weight), strict=True):
        if weight:
            score = parts[name]
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"Invalid component score for {name}")
            p = min(1-EPS, max(EPS, score/100))
            total += weight * math.log(p/(1-p))
    return 100/(1+math.exp(-total))


def fit(rows):
    trials = []
    for weight in GRID:
        by_category = {c: [] for c in CATEGORIES}
        for row in rows:
            by_category[row["category"]].append(blend(row["components"], weight))
        if any(len(by_category[c]) != 100 for c in HUMAN) or len(by_category["generated"]) != 250:
            raise ValueError("Development requires all 100 examples per human category and 250 generated images")
        ceiling = max(math.nextafter(sorted(by_category[c])[-3], math.inf) for c in HUMAN)
        positives = sorted(by_category["generated"])
        bands = {"strong_at_or_above": ceiling, "low_below": min(ceiling, positives[len(positives)//20])}
        counts = {c: sum(v >= ceiling for v in vals) for c, vals in by_category.items()}
        trials.append({"frontier_weight": weight, "bands": bands, "strong_counts": counts})
    # max is stable: prefer one-file endpoints on equal recall, then grid order.
    best = max(trials, key=lambda t: (t["strong_counts"]["generated"], t["frontier_weight"] in (0, 1)))
    return best, trials


def fit_robust(first, second):
    """Select the maximum worst-cohort recall under each category's 3% cap."""
    trials = []
    sets = {"prior_qualification": first, "opened_confirmation": second}
    for weight in GRID:
        distributions = {}
        for cohort, rows in sets.items():
            values = {c: [] for c in CATEGORIES}
            for row in rows:
                values[row["category"]].append(blend(row["components"], weight))
            distributions[cohort] = {c: sorted(v) for c, v in values.items()}
        # Integers preserve the exact false-positive allowance at all sample sizes.
        strong = max(math.nextafter(vals[-(3*len(vals)//100)-1], math.inf)
                     for groups in distributions.values() for category, vals in groups.items() if category in HUMAN)
        low = min(strong, *(groups["generated"][len(groups["generated"])//20] for groups in distributions.values()))
        counts = {key: {c: sum(x >= strong for x in vals) for c, vals in groups.items()}
                  for key, groups in distributions.items()}
        recalls = {key: counts[key]["generated"]/len(groups["generated"]) for key, groups in distributions.items()}
        trials.append({"frontier_weight": weight, "bands": {"strong_at_or_above": strong, "low_below": low},
                       "exploratory_strong_counts": counts, "exploratory_recalls": recalls,
                       "worst_cohort_recall": min(recalls.values())})
    best = max(trials, key=lambda t: (t["worst_cohort_recall"], t["frontier_weight"] in (0, 1)))
    return best, trials


def load_opened_confirmation(archive):
    if sha256(archive) != OPENED_CONFIRMATION["artifact_sha256"]:
        raise ValueError("Wrong opened confirmation archive")
    with zipfile.ZipFile(archive) as z:
        def data(name):
            return z.read("image-analysis-report/" + name)
        dispatch, report = (json.loads(data(name)) for name in ("dispatch.json", "global-report.json"))
        frozen, raw_corpus = data("frozen-mixture.json"), data("corpus.json")
        records = json.loads(raw_corpus)
        if hashlib.sha256(frozen).hexdigest() != report["frozen_sha256"]:
            raise ValueError("Opened global report does not match its original frozen decision")
        frozen = json.loads(frozen)
        if (any(dispatch[k] != OPENED_CONFIRMATION[k] for k in ("source_sha", "run_id", "run_attempt"))
                or dispatch["candidates"] != "mixture" or dispatch["profile"] != "confirmation"
                or report["source_sha"] != OPENED_CONFIRMATION["source_sha"]
                or report["launch_target_status"] != "missed" or frozen.get("development") != DEVELOPMENT
                or frozen.get("confirmation_manifest_sha256") != OPENED_CONFIRMATION["source_manifest_sha256"]
                or report["corpus_sha256"] != OPENED_CONFIRMATION["corpus_sha256"]
                or hashlib.sha256(raw_corpus).hexdigest() != OPENED_CONFIRMATION["corpus_sha256"]):
            raise ValueError("Opened confirmation provenance mismatch")
        for name in NAMES:
            model = frozen["models"][name]
            if (model["revision"] != CANDIDATES[name]["revision"]
                    or [model["asset"], model["sha256"]] != list(ASSETS[name]["model.onnx"])):
                raise ValueError(f"Opened confirmation model mismatch: {name}")
        source = {r["id"]: r for r in records}
        joined = {}
        for r in json.loads(data("mixture-test.json"))["predictions"]:
            if r["view"] != "original":
                continue
            target = source[r["id"]]
            if (r["id"] in joined or set(r["components"]) != set(NAMES) or r["split"] != "test"
                    or any(r.get(k) != target.get(k) for k in ("category", "group", "family", "split", "sha256"))):
                raise ValueError(f"Invalid opened confirmation join: {r['id']}")
            joined[r["id"]] = {**target, "components": r["components"]}
        if set(joined) != set(source):
            raise ValueError("Opened confirmation original scores incomplete")
    return list(joined.values()), records


def load_development(archive):
    if sha256(archive) != DEVELOPMENT["artifact_sha256"]:
        raise ValueError("Wrong development score archive")
    with zipfile.ZipFile(archive) as z:
        def get(name):
            return json.loads(z.read("image-analysis-report/"+name))
        dispatch, report = get("dispatch.json"), get("global-report.json")
        if (any(dispatch[k] != DEVELOPMENT[k] for k in ("source_sha", "run_id", "run_attempt"))
                or dispatch["profile"] != "qualification" or dispatch["candidates"] != "frontier"
                or report["source_sha"] != DEVELOPMENT["source_sha"]
                or report["corpus_sha256"] != DEVELOPMENT["corpus_sha256"]
                or get("frozen-bands.json")["corpus_sha256"] != DEVELOPMENT["corpus_sha256"]
                or get("corpus-provenance.json")["manifest_sha256"] != DEVELOPMENT["source_manifest_sha256"]
                or hashlib.sha256(z.read("image-analysis-report/corpus.json")).hexdigest() != DEVELOPMENT["corpus_sha256"]):
            raise ValueError("Development provenance mismatch")
        prior = get("corpus.json")
        records = {r["id"]: {**r, "components": {}} for r in prior if r["category"] in CATEGORIES}
        for name in NAMES:
            if (report["candidates"][name]["revision"] != CANDIDATES[name]["revision"]
                    or report["model_assets"][name]["model.onnx"] != list(ASSETS[name]["model.onnx"])):
                raise ValueError(f"Development model differs from confirmation: {name}")
            for split in ("calibration", "test"):
                preds = get(f"{name}-{split}.json")
                if preds["candidate"] != name:
                    raise ValueError("Incorrect prediction identity")
                for row in preds["predictions"]:
                    if row["view"] != "original" or row["category"] == "sceneworks":
                        continue
                    target = records[row["id"]]
                    if (row["split"] != split or name in target["components"] or
                            any(row[k] != target[k] for k in ("split", "sha256", "group", "category"))):
                        raise ValueError(f"Invalid development join for {row['id']}")
                    target["components"][name] = row["score"]
        if any(set(r["components"]) != set(NAMES) for r in records.values()):
            raise ValueError("Development component prediction missing")
    return list(records.values()), prior


def check_disjoint(rows, previous):
    for field in ("id", "group", "sha256", "family"):
        old = {r[field].strip().casefold() for r in previous if r.get(field)}
        overlap = {r[field].strip().casefold() for r in rows if r.get(field)} & old
        if overlap:
            raise ValueError(f"Confirmation {field} overlaps development or pilot: {sorted(overlap)[:3]}")


def verify_prompt_registry(manifest, previous):
    registry = manifest["prior_prompt_sha256"]
    prior_groups = {r["group"] for r in previous if r.get("category") == "generated"}
    if set(registry) != prior_groups:
        raise ValueError("Known and unavailable prompt identities must cover every prior generated group")
    known = {digest for digest in registry.values() if digest is not None}
    if any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in known):
        raise ValueError("Invalid prior normalized prompt SHA-256")
    fresh, unavailable = set(), 0
    for r in manifest["images"]:
        if r["category"] != "generated":
            continue
        source = r["source"]
        digest = source.get("prompt_sha256")
        if digest is None and source.get("prompt_identity") == "unavailable":
            unavailable += 1
        elif (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
              or digest in known or digest in fresh):
            raise ValueError(f"Missing or repeated normalized prompt digest for {r['id']}")
        else:
            fresh.add(digest)
    return {"normalization": "lowercase ASCII alphanumeric tokens joined with a space",
            "prior_known_groups": sum(d is not None for d in registry.values()),
            "prior_unknown_groups": sum(d is None for d in registry.values()),
            "fresh_known_prompts": len(fresh), "fresh_unknown_prompts": unavailable,
            "limitation": "Unpublished prompt text cannot be compared across sources."}


def freeze(archive, manifest, opened_archive=None):
    development, materialized = load_development(archive)
    prior_manifest = ROOT / "corpus-qualification.json"
    if sha256(prior_manifest) != DEVELOPMENT["source_manifest_sha256"]:
        raise ValueError("Stored development source manifest changed")
    previous = materialized + read_json(prior_manifest)["images"] + read_json(ROOT / "corpus-pilot.json")["images"]
    previous.extend({"sha256": digest} for digest in PILOT_EDITED_HASHES)
    if opened_archive is None:
        profile = "confirmation"
        best, trials = fit(development)
        rule = "Combine component logits; clip only for logit conversion. Strong is just above every category's third-highest development score. Low is below the smaller of this threshold and the development positive fifth percentile. Maximize development recall; prefer one model on ties, then ascending Frontier weight."
    else:
        profile = "robust-confirmation"
        opened_manifest = ROOT / "corpus-confirmation.json"
        if sha256(opened_manifest) != OPENED_CONFIRMATION["source_manifest_sha256"]:
            raise ValueError("Stored opened confirmation source manifest changed")
        opened, images = load_opened_confirmation(opened_archive)
        previous.extend(images + read_json(opened_manifest)["images"])
        best, trials = fit_robust(development, opened)
        rule = "Both previous cohorts are exploratory development. Among nine logit mixtures, maximize minimum generated recall across the two cohorts, with at most 3% strong false positives separately in every human category in each cohort. Prefer a single file on ties, then ascending Frontier weight. Low is strictly below the smaller cohort positive fifth percentile capped at strong. Fresh E4 targets remain 5%/70%."
    receipt = {
        "schema_version": 1, "profile": profile, "development": DEVELOPMENT,
        "development_counts": dict(Counter(r["category"] for r in development)),
        "models": {name: {"revision": CANDIDATES[name]["revision"], "asset": ASSETS[name]["model.onnx"][0],
                          "sha256": ASSETS[name]["model.onnx"][1]} for name in NAMES},
        "rule": rule, "epsilon": EPS, "development_trials": trials, "selected": best,
    }
    if opened_archive is not None:
        receipt.update(opened_confirmation=OPENED_CONFIRMATION,
                       opened_confirmation_counts=dict(Counter(r["category"] for r in opened)))
    if manifest is not None:
        incoming = read_json(manifest)
        if (incoming["scope"] != profile or any(r["split"] != "test" for r in incoming["images"])
                or {r["category"] for r in incoming["images"]} != set(CATEGORIES)):
            raise ValueError("Confirmation requires fresh test rows in all five human categories and generated")
        check_disjoint(incoming["images"], previous)
        receipt["confirmation_manifest_sha256"] = sha256(manifest)
        if opened_archive is not None:
            receipt["prompt_audit"] = verify_prompt_registry(incoming, previous)
    return receipt, previous


def prompt_strata(predictions, bands, provenance):
    result = {}
    for view in VIEWS:
        result[view] = {}
        groups = {"known": [], "unavailable": []}
        for row in predictions:
            if row["view"] == view and row["category"] == "generated":
                source = provenance["sources"][row["id"]]["source"]
                groups["known" if source.get("prompt_sha256") else "unavailable"].append(row)
        for key, rows in groups.items():
            labels = [interpretation(r["score"], bands) for r in rows]
            result[view][key] = {label: rate(rows, [v == label for v in labels])
                                 for label in ("strong", "inconclusive")}
    return result


def confirmation_scores(work, output, rows, frozen):
    import onnxruntime

    weight = frozen["selected"]["frontier_weight"]
    names = [n for n, w in zip(NAMES, (1-weight, weight), strict=True) if w]
    cache = work / "models"
    for name in names:
        stage(name, cache)
    start = time.perf_counter()
    detectors = {name: load_detector(name, cache) for name in names}
    load_seconds = time.perf_counter()-start
    predictions = []
    for row in rows:
        for view, image in views(rgb(work / row["path"]), "test"):
            start = time.perf_counter()
            components = {name: score_image(model, image)[0] for name, model in detectors.items()}
            score = blend(components, weight)
            ms = 1000*(time.perf_counter()-start)
            record = {k: row[k] for k in ("id", "sha256", "split", "group", "category")}
            predictions.append({**record, "view": view, "family": row.get("family"), "score": score,
                                "components": components, "inference_ms": ms})
    if len(predictions) != len(rows)*len(VIEWS):
        raise ValueError("Incomplete confirmation inference")
    measured = sorted(r["inference_ms"] for r in predictions if r["view"] == "original")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(output / "mixture-test.json", {"predictions": predictions, "n_original": len(measured),
               "load_seconds": load_seconds, "median_original_ms": statistics.median(measured),
               "p95_original_ms": measured[math.ceil(.95*len(measured))-1],
               "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024})
    result = evaluate(predictions, frozen["selected"]["bands"], require_app_smoke=False)
    extra = {}
    if frozen["profile"] == "robust-confirmation":
        extra["prompt_audit"] = frozen["prompt_audit"]
        extra["generated_by_prompt_availability"] = prompt_strata(
            predictions, frozen["selected"]["bands"], read_json(work / "corpus-provenance.json"))
    write_json(output / "global-report.json", {
        **extra,
        "schema_version": 1, "profile": frozen["profile"], "source_sha": os.environ["GITHUB_SHA"],
        "frozen_sha256": sha256(output / "frozen-mixture.json"), "selected": frozen["selected"],
        "corpus_sha256": sha256(work / "corpus.json"), "source_encoding_counts": source_counts(work, rows),
        "launch_target_status": "met" if result["original"]["meets_point_targets"] else "missed",
        "results": {"mixture": result}, "providers": ["CPUExecutionProvider"], "cpu_threads": 2,
        "onnxruntime": onnxruntime.__version__, "Pillow": metadata.version("Pillow"),
        "numpy": metadata.version("numpy"), "platform": platform.platform(),
        "cpu": subprocess.check_output(["lscpu"], text=True, encoding="utf-8"),
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("develop", "freeze", "score"))
    p.add_argument("archive", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--opened-confirmation", type=Path, help="Include the pinned failed confirmation as development")
    args = p.parse_args()
    profile = "robust-confirmation" if args.opened_confirmation else "confirmation"
    manifest = ROOT / f"corpus-{profile}.json"
    receipt, previous = freeze(args.archive, None if args.phase == "develop" else manifest, args.opened_confirmation)
    if args.phase == "develop":
        write_json(args.output / "development-fit.json", receipt)
        print(json.dumps(receipt["selected"]))
        return
    frozen = args.output / "frozen-mixture.json"
    if args.phase == "freeze":
        if frozen.exists():
            raise ValueError("A frozen receipt already exists")
        write_json(frozen, receipt)
        print(json.dumps(receipt["selected"]))
        return
    assert_dispatch()
    if read_json(frozen) != receipt:
        raise ValueError("Frozen development decision changed before confirmation")
    provenance = read_json(args.work / "corpus-provenance.json")
    if (provenance["scope"] != profile or provenance["manifest_sha256"] != receipt["confirmation_manifest_sha256"]
            or provenance["corpus_sha256"] != sha256(args.work / "corpus.json")):
        raise ValueError("Confirmation corpus identity mismatch")
    rows = read_json(args.work / "corpus.json")
    manifest_rows = {r["id"]: r for r in read_json(manifest)["images"]}
    if {r["id"] for r in rows} != set(manifest_rows) or any(
            r.get(k) != manifest_rows[r["id"]].get(k) for r in rows for k in ("category", "family", "split", "group")):
        raise ValueError("Materialized rows differ from the frozen confirmation cohort")
    validate_corpus(args.work, rows, confirmation=True)
    check_disjoint(rows, previous)
    confirmation_scores(args.work, args.output, rows, receipt)


if __name__ == "__main__":
    main()
