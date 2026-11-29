#!/usr/bin/env python3
"""Compare two local checkpoints on the same held-out, known-mask regional cases."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ASSETS = json.loads(Path(__file__).with_name("regional_assets.json").read_text())
SMALL_FRACTION = 0.10
PATCH_SIZE = 224
PATCH_BATCH = 8
CANDIDATE_THRESHOLDS = range(5, 100, 5)
DEFAULT_THRESHOLDS = {"susy": 0.50, "authentilens": 0.70}
CANDIDATES = tuple(DEFAULT_THRESHOLDS)
CALIBRATION_FPR = 0.05


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_path(workdir, artifact):
    root = workdir.resolve()
    path = (root / artifact["path"]).resolve()
    if not path.is_relative_to(root) or file_sha256(path) != artifact["sha256"]:
        raise ValueError(f"Unverified regional input {artifact['path']}")
    return path


def verified_weight(workdir, name):
    path = workdir / "regional" / f"{name}.pt"
    asset = ASSETS[name]
    if path.stat().st_size != asset["bytes"] or file_sha256(path) != asset["sha256"]:
        raise ValueError(f"Checkpoint differs from the pinned {name} artifact")
    return path


def load_models(workdir):
    import segmentation_models_pytorch as smp
    import torch

    susy_path = verified_weight(workdir, "susy")
    edit_path = verified_weight(workdir, "authentilens")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    # This exact author TorchScript archive has a recorded static inspection
    # and is used only in the dedicated credential-free qualification job.
    susy = torch.jit.load(str(susy_path), map_location="cpu").eval()

    localizer = smp.DeepLabV3Plus(
        encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1, activation=None
    )
    # The published state dict includes the same decoder tensors under both
    # attribute names. Register the alias for strict loading.
    localizer.decoder.block = torch.nn.Sequential(
        torch.nn.Dropout2d(p=0.3), localizer.decoder.block2
    )
    state = torch.load(edit_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("AuthentiLens checkpoint must be a tensor state dict")
    localizer.load_state_dict(state, strict=True)
    return susy, localizer.eval()


def patch_starts(length):
    end = max(length - PATCH_SIZE, 0)
    starts = list(range(0, end + 1, PATCH_SIZE))
    if starts[-1] != end:
        starts.append(end)
    return starts


def susy_map(model, image):
    import torch

    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    rgb = np.pad(rgb, ((0, max(0, PATCH_SIZE - height)), (0, max(0, PATCH_SIZE - width)), (0, 0)), mode="edge")
    padded_h, padded_w = rgb.shape[:2]
    bounds = [(y, x) for y in patch_starts(padded_h) for x in patch_starts(padded_w)]
    totals = np.zeros((padded_h, padded_w), dtype=np.float32)
    counts = np.zeros((padded_h, padded_w), dtype=np.uint8)
    scores = []
    for index in range(0, len(bounds), PATCH_BATCH):
        batch = bounds[index:index + PATCH_BATCH]
        patches = np.stack([rgb[y:y + PATCH_SIZE, x:x + PATCH_SIZE] for y, x in batch])
        inputs = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            probabilities = model(inputs)
        if (probabilities.shape != (len(batch), 6) or not torch.isfinite(probabilities).all()
                or not ((0 <= probabilities) & (probabilities <= 1)).all()):
            raise ValueError("Unexpected output from SuSy")
        if not torch.allclose(probabilities.sum(dim=1), torch.ones(len(batch)), atol=1e-5):
            raise ValueError("SuSy must return six normalized probabilities")
        for (y, x), authentic in zip(batch, probabilities[:, 0].tolist(), strict=True):
            score = 1 - authentic
            scores.append({"x": x, "y": y, "width": min(width - x, PATCH_SIZE),
                           "height": min(height - y, PATCH_SIZE), "synthetic_score": score})
            totals[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += score
            counts[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1
    return quantize(totals[:height, :width] / counts[:height, :width]), scores


def authentilens_map(model, image):
    import torch
    from torchvision.transforms import functional as transforms

    resized = image.resize((512, 512), Image.Resampling.BILINEAR)
    tensor = transforms.normalize(
        transforms.to_tensor(resized),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    with torch.inference_mode():
        logits = model(tensor.unsqueeze(0))
    if logits.shape != (1, 1, 512, 512) or not torch.isfinite(logits).all():
        raise ValueError("Unexpected output from AuthentiLens")
    native = quantize(logits[0, 0].float().sigmoid().numpy())
    return np.asarray(Image.fromarray(native).resize(image.size, Image.Resampling.BILINEAR))


def quantize(probability):
    return (np.clip(probability, 0, 1) * 255).astype(np.uint8)


def histograms(prob, mask):
    if prob.shape != mask.shape:
        raise ValueError("Probability map and mask dimensions differ")
    positive = np.bincount(prob[mask], minlength=256)
    negative = np.bincount(prob[~mask], minlength=256)
    return positive, negative


def pixel_average_precision(hist):
    positive, negative = hist
    if not positive.sum():
        return None
    tp = np.cumsum(positive[::-1])
    fp = np.cumsum(negative[::-1])
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.dot(positive[::-1], precision) / positive.sum())


def threshold_metrics(hist, threshold):
    positive, negative = hist
    first = math.floor(threshold * 255) + 1
    tp = int(positive[first:].sum())
    fp = int(negative[first:].sum())
    mask_area = int(positive.sum())
    predicted_area = tp + fp
    image_area = int(positive.sum() + negative.sum())
    iou = tp / (mask_area + fp) if mask_area else None
    return {
        "iou": iou,
        "dice": 2 * tp / (mask_area + predicted_area) if mask_area else None,
        "predicted_fraction": predicted_area / image_area,
        "visible": predicted_area >= max(8, math.ceil(0.001 * image_area)),
    }


def fit_threshold(rows, name):
    positives = [row for row in rows if row["mask_fraction"]]
    negatives = [row for row in rows if not row["mask_fraction"]]
    if not positives or not negatives:
        raise ValueError("Calibration split needs edited and pristine cases")
    # Highest mean IoU among settings meeting the calibration FPR budget.
    # A threshold of 1.0 provides an explicit abstention if none qualify.
    best = (0.0, 1.0)
    for setting in CANDIDATE_THRESHOLDS:
        threshold = setting / 100
        alarms = sum(threshold_metrics(row["hist"][name], threshold)["visible"] for row in negatives)
        if alarms / len(negatives) <= CALIBRATION_FPR:
            mean_iou = np.mean([threshold_metrics(row["hist"][name], threshold)["iou"] for row in positives])
            best = max(best, (float(mean_iou), threshold))
    return best[1]


def wilson(successes, count):
    if not count:
        return None
    z = 1.959963984540054
    frac = successes / count
    factor = 1 + z * z / count
    center = (frac + z * z / (2 * count)) / factor
    margin = z * math.sqrt(frac * (1 - frac) / count + z * z / (4 * count * count)) / factor
    return [max(0.0, center - margin), min(1.0, center + margin)]


def mean_summary(values):
    if not values:
        return {"count": 0, "mean": None, "bootstrap_95_ci": None}
    samples = np.asarray(values, dtype=np.float64)
    # One edited case per held-out source. Bootstrap sources, not correlated pixels.
    rng = np.random.default_rng(7307)
    draws = rng.choice(samples, size=(2000, len(samples)), replace=True).mean(axis=1)
    return {
        "count": len(values),
        "mean": float(samples.mean()),
        "bootstrap_95_ci": np.percentile(draws, [2.5, 97.5]).tolist(),
    }


def aggregate(edited, pristine, name):
    metrics = [row["methods"][name] for row in edited]
    localized = sum(metric["visible"] and metric["iou"] >= 0.10 for metric in metrics)
    alarms = sum(row["methods"][name]["visible"] for row in pristine)
    return {
        "pixel_average_precision": mean_summary([metric["pixel_average_precision"] for metric in metrics]),
        "mask_iou": mean_summary([metric["iou"] for metric in metrics]),
        "mask_dice": mean_summary([metric["dice"] for metric in metrics]),
        "localized_at_iou_0_10": {"count": localized, "of": len(edited), "wilson_95_ci": wilson(localized, len(edited))},
        "pristine_alerts": {"count": alarms, "of": len(pristine), "wilson_95_ci": wilson(alarms, len(pristine))},
    }


def join_global(rows, score_path):
    if not score_path.is_file():
        return None
    record = read_json(score_path)
    threshold = record["low_score_threshold"]
    scorer = record["scorer"]
    scores = record["scores"]
    if (record["schema_version"] != 1 or not isinstance(scorer, dict) or not scorer
            or type(threshold) not in (float, int) or not math.isfinite(threshold)
            or not 0 <= threshold <= 100 or not isinstance(scores, dict)):
        raise ValueError("Invalid global score manifest")
    case_ids = {row["id"] for row in rows}
    if set(scores) - case_ids:
        raise ValueError("Global score manifest contains an unknown regional case")
    for row in rows:
        if row["id"] not in scores:
            continue
        score_row = scores[row["id"]]
        score = score_row["score"]
        if (score_row["input_sha256"] != row["input_sha256"] or type(score) not in (float, int)
                or not math.isfinite(score) or not 0 <= score <= 100):
            raise ValueError(f"Unverified global score for {row['id']}")
        row["whole_image_score"] = score
    return {"scorer": scorer, "low_score_threshold": threshold}


def verify_cases(cases):
    seen = set()
    groups = defaultdict(list)
    for case in cases:
        case_id = case["id"]
        if case_id in seen or case["split"] not in {"calibration", "test"}:
            raise ValueError(f"Duplicate case or invalid split for {case_id}")
        seen.add(case_id)
        groups[case["group"]].append(case)
    for group, members in groups.items():
        if (len(members) != 2 or members[0]["split"] != members[1]["split"]
                or sum(member["mask"] is not None for member in members) != 1
                or members[0]["image"]["sha256"] == members[1]["image"]["sha256"]):
            raise ValueError(f"Invalid edited/pristine group {group}")
    # Guard byte-level duplicate samples and leakage across split boundaries.
    image_ids = set()
    for case in cases:
        digest = case["image"]["sha256"]
        if digest in image_ids:
            raise ValueError(f"Duplicate input pixels in regional case {case['id']}")
        image_ids.add(digest)


def measure_case(workdir, case, susy, localizer):
    with Image.open(checked_path(workdir, case["image"])) as source:
        image = source.convert("RGB")
    if case["mask"] is None:
        mask = np.zeros((image.height, image.width), dtype=np.bool_)
    else:
        with Image.open(checked_path(workdir, case["mask"])) as source:
            mask = np.asarray(source.convert("L")) >= 128
        if mask.shape != (image.height, image.width) or not mask.any() or mask.all():
            raise ValueError(f"Invalid mask for {case['id']}")
    baseline, patch_scores = susy_map(susy, image)
    specialized = authentilens_map(localizer, image)
    return {
        "id": case["id"], "group": case["group"], "split": case["split"],
        "input_sha256": case["image"]["sha256"],
        "mask_sha256": case["mask"]["sha256"] if case["mask"] else None,
        "source_shard": case["source_shard"],
        "mask_fraction": float(mask.mean()),
        "susy_patches": patch_scores,
        "hist": {"susy": histograms(baseline, mask), "authentilens": histograms(specialized, mask)},
    }


def summarize(rows, global_score):
    cal = [row for row in rows if row["split"] == "calibration"]
    thresholds = {name: fit_threshold(cal, name) for name in CANDIDATES}
    for row in rows:
        row["methods"] = {
            name: {
                "pixel_average_precision": pixel_average_precision(hist),
                **threshold_metrics(hist, thresholds[name]),
                "at_default_threshold": threshold_metrics(hist, DEFAULT_THRESHOLDS[name]),
            }
            for name, hist in row.pop("hist").items()
        }

    test = [row for row in rows if row["split"] == "test"]
    edited = [row for row in test if row["mask_fraction"]]
    pristine = [row for row in test if not row["mask_fraction"]]
    small = [row for row in edited if row["mask_fraction"] <= SMALL_FRACTION]
    scored = [row for row in small if "whole_image_score" in row]
    low = [row for row in scored if global_score and row["whole_image_score"] < global_score["low_score_threshold"]]
    evidence = {
        name: {
            "calibrated_pixel_threshold": thresholds[name],
            "default_pixel_threshold": DEFAULT_THRESHOLDS[name],
            "all_test": aggregate(edited, pristine, name),
            "small_test": aggregate(small, pristine, name),
            "small_low_global_test": aggregate(low, pristine, name),
        }
        for name in CANDIDATES
    }
    gain = mean_summary([
        row["methods"]["authentilens"]["pixel_average_precision"]
        - row["methods"]["susy"]["pixel_average_precision"]
        for row in low
    ])
    intervals = evidence["authentilens"]["small_low_global_test"]
    regional_gate = {
        "test_scope": "held-out MagicBrush first-turn DALL-E 2 edit masks",
        "complete_small_global_scores": bool(global_score and small and len(scored) == len(small)),
        "at_least_20_small_low_global_edits": len(low) >= 20,
        "at_least_40_pristine_test_sources": len(pristine) >= 40,
        "pristine_false_alert_ci_upper_at_most_0_10": (
            intervals["pristine_alerts"]["wilson_95_ci"] is not None
            and intervals["pristine_alerts"]["wilson_95_ci"][1] <= 0.10
        ),
        "small_low_mean_iou_ci_lower_at_least_0_10": (
            intervals["mask_iou"]["bootstrap_95_ci"] is not None
            and intervals["mask_iou"]["bootstrap_95_ci"][0] >= 0.10
        ),
        "small_low_localized_rate_ci_lower_at_least_0_25": (
            intervals["localized_at_iou_0_10"]["wilson_95_ci"] is not None
            and intervals["localized_at_iou_0_10"]["wilson_95_ci"][0] >= 0.25
        ),
        "small_low_average_precision_gain_ci_lower_above_0": (
            gain["bootstrap_95_ci"] is not None and gain["bootstrap_95_ci"][0] > 0
        ),
    }
    passed = all(value for key, value in regional_gate.items() if key != "test_scope")
    return {
        "methods": evidence,
        "small_fraction_max": SMALL_FRACTION,
        "small_test_count": len(small),
        "small_test_global_scored_count": len(scored),
        "small_test_low_global_count": len(low),
        "small_low_test_pixel_ap_gain_authentilens_minus_susy": gain,
        "regional_gate": {**regional_gate, "passed_for_test_scope": passed},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    manifest_path = args.workdir / "regional" / "cases.json"
    manifest = read_json(manifest_path)
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported regional case manifest version")
    verify_cases(manifest["cases"])

    susy, localizer = load_models(args.workdir)
    rows = [measure_case(args.workdir, case, susy, localizer) for case in manifest["cases"]]
    global_score = join_global(rows, args.workdir / "regional_global_scores.json")
    result = summarize(rows, global_score)
    write_json(args.output, {
        "schema_version": 1,
        "sources": ASSETS,
        "cases_manifest_sha256": file_sha256(manifest_path),
        "selection": manifest["selection"],
        "whole_image_score_source": global_score,
        "whole_image_score_unit": "0 to 100 evidence points",
        **result,
        "cases": rows,
    })
    print(json.dumps(result["regional_gate"], sort_keys=True))


if __name__ == "__main__":
    main()
