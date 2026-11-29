"""Produce product and native parity fixtures from an independent E4 pass."""
import argparse
from collections import Counter
from hashlib import sha256 as hash_bytes
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
import zipfile

from confirm import NAMES, ROOT, blend
from corpus import REPOSITORY, materialize_image
from metrics import HUMAN, interpretation, read_json, write_json
from models import ASSETS, CANDIDATES, load_detector, sha256, stage
from qualify import assert_dispatch, rgb, score_image

VERSION = "frontier-detectra-2026-08-v2"
PROFILE = "robust-confirmation"
BANDS = {"strong_at_or_above": 99.09057834676472, "low_below": 75.56533274362562}
WEIGHT = .625
TOLERANCE = .001
# The product's image 0.25.10 / zune-jpeg 0.5.15 decoder, interleaved RGB8.
JPEG_NATIVE_RGB = "324630e1f1c43ef5319476b2732b5ce520d3d1853d2a10eefe686b5d5dbd1b52"
JPEG_NATIVE_FILE = "4fdea48475e55fab84bc9c19ddb1c1b14257e2a9ff89d881c505600a2e928fad"
MANIFEST = ROOT / f"corpus-{PROFILE}.json"
WORKFLOW = ".github/workflows/cv-provider-validation.yml"


def github_artifact(identity, work):
    match = re.fullmatch(r"([1-9][0-9]*):([0-9a-f]{64})", identity)
    if not match:
        raise ValueError("Expected E4 artifact ID:archive SHA256")
    artifact_id, digest = match.groups()
    endpoint = "repos/SceneWorks/SceneWorks/actions/"
    def metadata(path):
        return json.loads(subprocess.check_output(["gh", "api", endpoint + path]))

    artifact = metadata(f"artifacts/{artifact_id}")
    run = metadata(f"runs/{artifact['workflow_run']['id']}")
    if (str(artifact["id"]) != artifact_id or artifact["expired"] or artifact["digest"] != "sha256:" + digest
            or run["path"] != WORKFLOW or run["head_repository"]["full_name"] != "SceneWorks/SceneWorks"
            or run["event"] != "workflow_dispatch" or run["conclusion"] != "success"
            or run["head_sha"] != artifact["workflow_run"]["head_sha"]
            or artifact["name"] != f"image-analysis-{PROFILE}-{run['id']}-{run['run_attempt']}"):
        raise ValueError("Expected a successful SceneWorks manual independent confirmation artifact")
    work.mkdir(parents=True, exist_ok=True)
    archive = work / "e4.zip"
    with archive.open("wb") as out:
        subprocess.run(["gh", "api", endpoint + f"artifacts/{artifact_id}/zip"], stdout=out, check=True)
    if sha256(archive) != digest:
        raise ValueError("Qualification archive digest mismatch")
    write_json(work / "source.json", {"artifactId": artifact_id, "archiveSha256": digest,
               "sourceSha": run["head_sha"], "runId": str(run["id"]), "attempt": str(run["run_attempt"])})


def read_gate(work):
    source = read_json(work / "source.json")
    with zipfile.ZipFile(work / "e4.zip") as archive:
        def read(name):
            return archive.read("image-analysis-report/" + name)
        report = json.loads(read("global-report.json"))
        frozen = read("frozen-mixture.json")
        calibration = json.loads(frozen)
        corpus = read("corpus.json")
        provenance = json.loads(read("corpus-provenance.json"))
        dispatch = json.loads(read("dispatch.json"))
        predictions = json.loads(read("mixture-test.json"))["predictions"]
    frozen_digest = hash_bytes(frozen).hexdigest()
    corpus_digest = hash_bytes(corpus).hexdigest()
    manifest = read_json(MANIFEST)
    if (report["launch_target_status"] != "met" or report["providers"] != ["CPUExecutionProvider"]
            or any(d["profile"] != PROFILE for d in (calibration, dispatch, report))
            or report["source_sha"] != source["sourceSha"] or dispatch["source_sha"] != source["sourceSha"]
            or dispatch["run_id"] != source["runId"] or dispatch["run_attempt"] != source["attempt"]
            or dispatch["candidates"] != "mixture" or dispatch["execution"] != "cpu"
            or report["frozen_sha256"] != frozen_digest
            or report["corpus_sha256"] != corpus_digest or provenance["corpus_sha256"] != corpus_digest
            or calibration["confirmation_manifest_sha256"] != sha256(MANIFEST)
            or provenance["manifest_sha256"] != calibration["confirmation_manifest_sha256"]
            or report["selected"] != calibration["selected"] or calibration["selected"]["bands"] != BANDS
            or calibration["selected"]["frontier_weight"] != WEIGHT):
        raise ValueError("Independent E4 pass and prospective detector identity required")
    lookup = {r["id"]: r for r in manifest["images"]}
    originals = [r for r in predictions if r["view"] == "original"]
    rows = {r["id"]: r for r in json.loads(corpus)}
    if set(rows) != set(lookup) or len(originals) != len(rows) or {r["id"] for r in originals} != set(rows):
        raise ValueError("Incomplete original-view references")
    strong = Counter()
    for r in originals:
        entry = rows[r["id"]]
        if (r["sha256"] != entry["sha256"] or r["split"] != "test"
                or lookup[r["id"]]["category"] != r["category"] or entry["category"] != r["category"]
                or not math.isclose(r["score"], blend(r["components"], WEIGHT), abs_tol=1e-12, rel_tol=0)):
            raise ValueError("Mismatched original-view input or score")
        strong[r["category"]] += interpretation(r["score"], BANDS) == "strong"
    result = report["results"]["mixture"]["original"]
    totals = Counter(r["category"] for r in originals)
    for category in (*HUMAN, "generated"):
        n, positives = totals[category], strong[category]
        rate = result["categories"][category]["strong"]
        if (not result["meets_point_targets"] or not n or rate["total"] != n or rate["count"] != positives
                or (positives*10 < n*7 if category == "generated" else positives*20 > n)):
            raise ValueError(f"Independent E4 target missed for {category}")
    models = []
    for name in NAMES:
        uri, digest = ASSETS[name]["model.onnx"]
        revision = CANDIDATES[name]["revision"]
        if calibration["models"][name] != {"asset": uri, "revision": revision, "sha256": digest}:
            raise ValueError("Qualification weights differ from the fixture scorer")
        org, repo, _, _, filename = urlsplit(uri).path.strip("/").split("/")
        models.append({"repo": f"{org}/{repo}", "sha256": digest,
                       "path": f"cache/huggingface/hub/models--{org}--{repo}/snapshots/{revision}/{filename}"})
    return {**source, "frozenSha256": frozen_digest}, models, lookup, originals


def parity_cases(output, work, lookup, predictions, qualification):
    (work / "images").mkdir(parents=True, exist_ok=True)
    cases, attributions = [], []
    for label, target in (("low", 0), ("inconclusive", sum(BANDS.values())/2), ("strong", 100)):
        eligible = []
        for r in predictions:
            entry = lookup[r["id"]]
            source = entry["source"]
            # Ship only CC0 or attributed WasIt examples, without changing their pixels.
            if (interpretation(r["score"], BANDS) == label and source["transport"] == "https"
                    and (source["rights"] == "CC0" or source["rights"] == "CC BY 4.0 (WasItAIGenerated)")
                    and not r["id"].startswith("aic-") and "edit" not in entry):
                eligible.append(r)
        if not eligible:
            raise ValueError(f"No distributable original-view {label} reference")
        ref = min(eligible, key=lambda r: (not lookup[r["id"]]["source"]["uri"].endswith(".png"),
                                           abs(r["score"]-target), r["id"]))
        entry = lookup[ref["id"]]
        actual = materialize_image(entry, work, ROOT)
        if actual["sha256"] != ref["sha256"]:
            raise ValueError("Qualified original byte identity mismatch")
        pixels = rgb(work / actual["path"])
        path = output / f"parity-{label}.png"
        pixels.save(path)
        rgb_hash = hash_bytes(pixels.tobytes()).hexdigest()
        if hash_bytes(rgb(path).tobytes()).hexdigest() != rgb_hash:
            raise ValueError("Lossless RGB8 parity encoding changed pixels")
        cases.append({"id": ref["id"], "png": path.name, "png_sha256": sha256(path),
                      "width": pixels.width, "height": pixels.height, "rgb_sha256": rgb_hash,
                      "score": ref["score"], "interpretation": label})
        license_url = ("https://creativecommons.org/licenses/by/4.0/" if "CC BY" in entry["source"]["rights"]
                       else "https://creativecommons.org/publicdomain/zero/1.0/")
        attributions.append({"id": ref["id"], "source_sha256": ref["sha256"], "source": entry["source"],
                             "license_url": license_url,
                             "conversion": "Pillow RGB8, stored orientation, lossless PNG"})
    write_json(output / "parity.json", {"detector_version": VERSION,
               "calibration_sha256": qualification["frozenSha256"], "cases": cases})
    write_json(output / "parity-sources.json", attributions)


def repo_images():
    sources = [entry for entry in read_json(ROOT / "corpus-qualification.json")["images"]
               if entry["category"] == "sceneworks"]
    images = {}
    for entry in sources:
        path = REPOSITORY / entry["source"]["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("SceneWorks asset bytes changed")
        images[entry["id"]] = (rgb(path), entry)
    return images


def jpeg_fixture(image, target):
    from PIL import Image, ImageChops
    # One neutral gray value per JPEG block keeps native IDCTs in agreement.
    thumb = image.convert("L").resize((576, 288), Image.Resampling.LANCZOS)
    blocks = thumb.resize((4608, 2304), Image.Resampling.NEAREST)
    exif = Image.Exif()
    exif[274] = 6
    blocks.save(target, quality=100, exif=exif)
    if sha256(target) != JPEG_NATIVE_FILE or hash_bytes(rgb(target).tobytes()).hexdigest() != JPEG_NATIVE_RGB:
        raise ValueError("Encoded JPEG or stored pixels differ from the native decoder proof")
    with Image.open(target) as decoded:
        if decoded.getexif().get(274) != 6 or ImageChops.difference(decoded, blocks).getbbox():
            raise ValueError("JPEG did not preserve its stored gray raster and EXIF orientation")


def product_cases(work, output, qualification, models):
    from PIL import Image, __version__ as pillow_version, features
    from importlib.metadata import version
    assert_dispatch()
    native = repo_images()
    cache = work / "models"
    for name in NAMES:
        stage(name, cache)
    detectors = {name: load_detector(name, cache) for name in NAMES}
    def reference(file, entry, recipe):
        pixels = rgb(file)
        components = {name: score_image(model, pixels)[0] for name, model in detectors.items()}
        score = blend(components, WEIGHT)
        scale = min(1, 1024/max(pixels.size))
        return {"path": file.name, "sha256": sha256(file), "expectedScore": score,
                "scoreTolerance": TOLERANCE, "interpretation": interpretation(score, BANDS),
                "regionalExpected": False, "diagnosticSize": [max(1, math.floor(n*scale+.5)) for n in pixels.size],
                "rgb_sha256": hash_bytes(pixels.tobytes()).hexdigest(), "stored_size": list(pixels.size),
                "source": entry["source"], "source_sha256": entry["sha256"], "recipe": recipe, "components": components}

    jpeg = output / "original.jpg"
    source, entry = native["sceneworks-sdxl-endpoints"]
    jpeg_fixture(source, jpeg)
    original = reference(jpeg, entry, "Pillow grayscale, Lanczos 576x288, nearest 8x, JPEG Q100, EXIF 6")
    original["nativeDecode"] = {"image": "0.25.10", "zune_jpeg": "0.5.15", "rgb_sha256": JPEG_NATIVE_RGB}
    png = output / "upscaled.png"
    source, entry = native["sceneworks-flux2-control"]
    neutral = Image.new("RGB", source.size, (128, 128, 128))
    for i in range(33):
        Image.blend(source, neutral, i/32).save(png)
        upscaled = reference(png, entry, f"RGB8 original blended with constant RGB 128 at {i}/32; lossless PNG")
        if any(r["interpretation"] == "inconclusive" for r in (original, upscaled)):
            break
    else:
        raise ValueError("No SceneWorks product fixture fell in the qualified inconclusive band")
    write_json(output / "fixture.json", {"detectorVersion": VERSION, "models": models, "qualification": qualification,
               "original": original, "upscaled": upscaled, "Pillow": pillow_version,
               "libjpeg_turbo": features.version_feature("libjpeg_turbo"), "onnxruntime": version("onnxruntime"),
               "numpy": version("numpy"), "provider": "CPUExecutionProvider", "scoreInput": "decoded stored RGB8"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["acquire", "preflight", "produce"])
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.phase == "acquire":
        github_artifact(os.environ["FIXTURE_E4"], args.work)
        return
    qualification, models, lookup, originals = read_gate(args.work)
    if args.phase == "preflight":
        image, _ = repo_images()["sceneworks-sdxl-endpoints"]
        jpeg_fixture(image, args.work / "preflight.jpg")
        print(f"Independent E4 archive verified: {qualification}")
        return
    assert_dispatch()
    args.output.mkdir(parents=True, exist_ok=False)
    parity_cases(args.output, args.work, lookup, originals, qualification)
    product_cases(args.work, args.output, qualification, models)


if __name__ == "__main__":
    main()
