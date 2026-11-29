"""Fit a fixed two-detector mixture on prior scores; confirm on fresh images."""
import argparse
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter
from importlib import metadata
from pathlib import Path

from metrics import HUMAN, VIEWS, evaluate, read_json, validate_corpus, write_json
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


def freeze(archive, manifest):
    development, materialized = load_development(archive)
    prior_manifest = ROOT / "corpus-qualification.json"
    if sha256(prior_manifest) != DEVELOPMENT["source_manifest_sha256"]:
        raise ValueError("Stored development source manifest changed")
    previous = materialized + read_json(prior_manifest)["images"] + read_json(ROOT / "corpus-pilot.json")["images"]
    previous.extend({"sha256": digest} for digest in PILOT_EDITED_HASHES)
    incoming = read_json(manifest)
    if (incoming["scope"] != "confirmation" or any(r["split"] != "test" for r in incoming["images"])
            or {r["category"] for r in incoming["images"]} != set(CATEGORIES)):
        raise ValueError("Confirmation requires fresh test rows in all five human categories and generated")
    check_disjoint(incoming["images"], previous)
    best, trials = fit(development)
    receipt = {
        "schema_version": 1, "profile": "confirmation", "development": DEVELOPMENT,
        "development_counts": dict(Counter(r["category"] for r in development)),
        "confirmation_manifest_sha256": sha256(manifest),
        "models": {name: {"revision": CANDIDATES[name]["revision"], "asset": ASSETS[name]["model.onnx"][0],
                          "sha256": ASSETS[name]["model.onnx"][1]} for name in NAMES},
        "rule": "Combine component logits; clip only for logit conversion. Strong is just above every category's third-highest development score. Low is below the smaller of this threshold and the development positive fifth percentile. Maximize development recall; prefer one model on ties, then ascending Frontier weight.",
        "epsilon": EPS, "development_trials": trials, "selected": best,
    }
    return receipt, previous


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
    write_json(output / "global-report.json", {
        "schema_version": 1, "profile": "confirmation", "source_sha": os.environ["GITHUB_SHA"],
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
    p.add_argument("phase", choices=("freeze", "score"))
    p.add_argument("archive", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    manifest = ROOT / "corpus-confirmation.json"
    receipt, previous = freeze(args.archive, manifest)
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
    if (provenance["scope"] != "confirmation" or provenance["manifest_sha256"] != receipt["confirmation_manifest_sha256"]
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
