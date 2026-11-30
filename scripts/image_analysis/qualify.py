"""CPU analysis benchmark. Learned steps run only in the dedicated dispatch."""
import argparse
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from metrics import (VIEWS, calibrate, choose_candidate, evaluate,
                     read_json, validate_corpus, write_json)
from models import (ASSETS, CANDIDATES, CANDIDATE_SETS, EXCLUSIONS, IMAGENET, commfor_reference,
                    input_array, load_detector, onnx_session, sha256, stage)


def rgb(path):
    from PIL import Image
    with Image.open(path) as source:
        # PIL does not implicitly transpose EXIF orientation when decoding.
        return source.convert("RGB")


def views(image, split):
    from PIL import Image

    yield "original", image
    if split == "calibration":
        return
    jpeg = BytesIO()
    image.save(jpeg, format="JPEG", quality=75, subsampling=2, optimize=False)
    jpeg.seek(0)
    with Image.open(jpeg) as compressed:
        yield "jpeg-q75", compressed.convert("RGB")
    w, h = image.size
    yield "resize-half", image.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.LANCZOS)
    cw, ch = max(1, 3*w // 4), max(1, 3*h // 4)
    x, y = (w-cw) // 2, (h-ch) // 2
    yield "center-crop-75", image.crop((x, y, x+cw, y+ch))


def export_commfor(args, folder, calibration):
    import numpy as np
    import torch
    from torchvision import transforms as T

    torch.set_num_threads(2)
    model = commfor_reference(folder)
    example = torch.zeros(1, 3, 384, 384)
    path = folder / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(model, example, path, export_params=True, input_names=["pixel_values"],
                          output_names=["logit"], opset_version=17, dynamo=False)
    session = onnx_session(path)
    errors = []
    transform = T.Compose([T.Resize(440), T.CenterCrop(384), T.ToTensor(), T.Normalize(*IMAGENET)])
    # Exercise diverse calibration categories and compare reference and production
    # input paths before scoring. Differences are absolute single-logit errors.
    checked = set()
    for row in calibration:
        if row["category"] in checked:
            continue
        checked.add(row["category"])
        image = rgb(args.work / row["path"])
        arr = input_array(image, "commfor")
        x = transform(image).unsqueeze(0)
        np.testing.assert_allclose(arr, x.numpy(), atol=1e-6, rtol=0)
        with torch.inference_mode():
            ref = model(x).item()
        exported = session.run(["logit"], {"pixel_values": arr})[0].item()
        errors.append({"id": row["id"], "reference_logit": ref, "ort_logit": exported,
                       "absolute_error": abs(exported-ref)})
    # 1e-3 logits changes sigmoid evidence by at most 0.025 points out of 100.
    passed = bool(errors) and all(e["absolute_error"] <= 0.001 for e in errors)
    write_json(args.output / "commfor-export.json",
               {"opset": 17, "onnx_sha256": sha256(path), "onnx_bytes": path.stat().st_size,
                "logit_atol": 0.001, "comparisons": errors, "passed": passed})
    if not passed:
        raise ValueError("Export differs from pinned Community Forensics reference")


def score_image(detector, image):
    start = time.perf_counter()
    value = float(detector(image)) * 100
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Nonfinite or out-of-range model prediction")
    return value, 1000*(time.perf_counter()-start)


def score_split(args, rows):
    name, split = args.candidate, args.split
    started = time.perf_counter()
    detector = load_detector(name, args.work / "models")
    load_seconds = time.perf_counter() - started
    predictions = []
    for row in rows:
        if row["split"] != split:
            continue
        image = rgb(args.work / row["path"])
        for view, transformed in views(image, split):
            score, latency = score_image(detector, transformed)
            record = {k: row[k] for k in ("id", "sha256", "split", "group", "category")}
            record.update(family=row.get("family"), view=view, score=score, inference_ms=latency)
            predictions.append(record)
    times = sorted(r["inference_ms"] for r in predictions if r["view"] == "original")
    if not times:
        raise ValueError(f"No images for {split}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(args.output / f"{name}-{split}.json",
               {"candidate": name, "predictions": predictions, "load_seconds": load_seconds,
                "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
                "median_original_ms": statistics.median(times),
                "p95_original_ms": times[math.ceil(.95*len(times))-1],
                "n_original": len(times)})


def child(args, mode, *extra):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), mode,
                    str(args.work), str(args.output), *extra], check=True)


def assert_dispatch():
    if not (os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and os.environ.get("GITHUB_REPOSITORY") == "SceneWorks/SceneWorks"
            and os.environ.get("IMAGE_ANALYSIS_CPU_QUALIFICATION") == "1"):
        raise ValueError("Learned computation requires the SceneWorks CPU validation dispatch")


def source_counts(work, rows):
    sources = read_json(work / "corpus-provenance.json")["sources"]
    counts = Counter()
    for row in rows:
        source = sources[row["id"]]["source"]
        url = urlsplit(source.get("uri", ""))
        parts = url.path.strip("/").split("/")
        if url.hostname == "huggingface.co" and parts[0] == "datasets":
            collection = "/".join(parts[:3])
        elif url.hostname in ("github.com", "raw.githubusercontent.com"):
            collection = "github.com/" + "/".join(parts[:2])
        else:
            collection = url.hostname or source.get("dataset") or source["transport"]
        # corpus.py determines suffix from PNG/JPEG magic after optional edits.
        encoding = Path(row["path"]).suffix.lower().lstrip(".")
        counts[(row["split"], row["category"], collection, encoding)] += 1
    return [dict(split=k[0], category=k[1], source=k[2], encoding=k[3], count=n)
            for k, n in sorted(counts.items())]


def suite(args, rows):
    """Freeze candidate and bands in a receipt before the held-out phase starts."""
    calibrations, failures = {}, {}
    candidates = CANDIDATE_SETS[args.candidates]
    references = {}
    for candidate in candidates:
        try:
            stage(candidate, args.work / "models")
            if candidate == "commfor":
                child(args, "export")
            child(args, "score", "--candidate", candidate, "--split", "calibration")
            calibration_run = read_json(args.output / f"{candidate}-calibration.json")
            predictions = calibration_run["predictions"]
            # Frozen, category-complete source references for the product CPU scorer.
            examples = {}
            for row in predictions:
                examples.setdefault(row["category"], {k: row[k] for k in ("id", "sha256", "score", "inference_ms")})
            references[candidate] = {"revision": CANDIDATES[candidate]["revision"], "examples": examples,
                                     "median_original_ms": calibration_run["median_original_ms"],
                                     "p95_original_ms": calibration_run["p95_original_ms"]}
            bands = calibrate(predictions)
            if bands is None:
                raise ValueError("Calibration categories incomplete")
            ai = [r for r in predictions if r["category"] == "generated"]
            recall = sum(r["score"] >= bands["strong_at_or_above"] for r in ai) / len(ai)
            calibrations[candidate] = {"bands": bands, "calibration_recall": recall}
        except Exception as exc:
            failures[candidate] = f"Calibration or setup failed: {exc}"
    selected = choose_candidate(calibrations)
    manifest_hash = sha256(args.work / "corpus.json")
    freeze = {"schema_version": 1, "profile": args.profile, "selected": selected,
              "rule": "Highest original-image calibration recall subject to <=5% strong in each negative category; break ties in published candidate order.",
              "candidate_set": args.candidates, "order": list(candidates), "corpus_sha256": manifest_hash, "calibrations": calibrations}
    write_json(args.output / "frozen-bands.json", freeze)
    write_json(args.output / "cpu-reference.json", references)
    results = {}
    for name in calibrations:
        try:
            child(args, "score", "--candidate", name, "--split", "test")
            scores = read_json(args.output / f"{name}-test.json")
            results[name] = evaluate(scores["predictions"], calibrations[name]["bands"])
        except Exception as exc:
            failures[name] = f"Held-out execution failed: {exc}"
    rates = results.get(selected, {}).get("original", {})
    status = ("incomplete" if failures or not rates.get("complete_categories")
              else "pilot" if args.profile == "pilot"
              else "met" if rates.get("meets_point_targets") else "missed")
    dependencies = ["Pillow", "onnxruntime", "numpy"]
    if args.candidates == "original":
        dependencies.extend(["torch", "torchvision", "timm", "safetensors", "onnx"])
    packages = {p: metadata.version(p) for p in dependencies}
    write_json(args.output / "global-report.json", {
        "schema_version": 1, **freeze, "source_sha": os.environ["GITHUB_SHA"],
        "launch_target_status": status, "results": results, "failures": failures,
        "excluded_candidates": EXCLUSIONS if args.candidates == "original" else {},
        "candidates": {c: CANDIDATES[c] for c in candidates},
        "source_encoding_counts": source_counts(args.work, rows),
        "model_assets": {c: ASSETS[c] for c in candidates}, "python": sys.version, "packages": packages,
        "platform": platform.platform(), "cpu_threads": 2,
        "cpu": subprocess.check_output(["lscpu"], text=True, encoding="utf-8"),
        "score_units": "100 × raw model synthetic-class probability; interpretation uses calibrated bands.",
        "sceneworks_cases": "Application smoke cases are reported separately and excluded from band fitting, candidate selection and held-out recall.",
        "uncertainty": "95% Wilson per-image intervals; for correlated groups also report percentile cluster bootstrap (1000 draws, seed 7307), undefined with only one cluster.",
        "transforms": list(VIEWS), "counts": dict(Counter(r["split"] + "/" + r["category"] for r in rows)),
    })
    print(f"selected={selected} target={status} failures={failures}", flush=True)
    if failures:
        raise ValueError("One or more eligible candidates did not complete; see global-report.json")


def region_scores(args):
    frozen = read_json(args.output / "frozen-bands.json")
    name = frozen["selected"]
    if not name:
        raise ValueError("No candidate qualified for regional score comparison")
    inputs = read_json(args.work / "regional_global_inputs.json")
    detector = load_detector(name, args.work / "models")
    scores = {}
    for row in inputs:
        path = (args.work / row["path"]).resolve()
        if not path.is_relative_to(args.work.resolve()) or sha256(path) != row["sha256"] or row["id"] in scores:
            raise ValueError(f"Invalid regional image identity for {row['id']}")
        value, _ = score_image(detector, rgb(path))
        scores[row["id"]] = {"input_sha256": row["sha256"], "score": value}
    write_json(args.work / "regional_global_scores.json", {
        "schema_version": 1, "global_profile": frozen["profile"],
        "scorer": {"candidate": name, **CANDIDATES[name],
                                       "bands_file_sha256": sha256(args.output / "frozen-bands.json")},
        "low_score_threshold": frozen["calibrations"][name]["bands"]["low_below"], "scores": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "suite", "score", "export", "regional-scores", "gate"))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidates", choices=CANDIDATE_SETS, default="original")
    parser.add_argument("--candidate", choices=CANDIDATES)
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--profile", choices=("pilot", "qualification", "confirmation", "robust-confirmation"), default="pilot")
    args = parser.parse_args()
    if args.mode == "gate":
        report = read_json(args.output / "global-report.json")
        if report["launch_target_status"] not in ("met", "pilot"):
            raise SystemExit("Global qualification incomplete or frozen detector missed the launch target")
        return
    rows = read_json(args.work / "corpus.json")
    if args.mode in ("suite", "preflight"):
        scope = read_json(args.work / "corpus-provenance.json")["scope"]
        if scope != args.profile:
            raise ValueError(f"Cannot treat {scope} corpus as {args.profile}")
    if args.profile in ("confirmation", "robust-confirmation") and args.mode != "preflight":
        parser.error("Use confirm.py for the prospective confirmation cohort")
    if args.mode == "preflight":
        validate_corpus(args.work, rows, confirmation=args.profile in ("confirmation", "robust-confirmation"))
        print(dict(Counter((r["split"], r["category"]) for r in rows)))
        return
    assert_dispatch()
    if args.mode == "suite":
        validate_corpus(args.work, rows)
        suite(args, rows)
    elif args.mode == "score":
        score_split(args, rows)
    elif args.mode == "export":
        export_commfor(args, args.work / "models" / "commfor", [r for r in rows if r["split"] == "calibration"])
    else:
        region_scores(args)


if __name__ == "__main__":
    main()
