#!/usr/bin/env python3
"""Acquire the pinned regional evaluation inputs. Run before offline scoring."""

import argparse
import csv
import hashlib
import http.client
import io
import json
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from regional import ASSETS, SMALL_FRACTION, file_sha256, write_json


COHORT_LIMITS = {
    ("calibration", "small"): 28,
    ("calibration", "larger"): 20,
    ("test", "small"): 84,
    ("test", "larger"): 36,
}
COLUMNS = ("img_id", "turn_index", "source_img", "target_img", "mask_img")


def download(url, asset, destination):
    if destination.is_file() and destination.stat().st_size == asset["bytes"]:
        if file_sha256(destination) == asset["sha256"]:
            return
    for attempt in range(3):
        try:
            download_once(url, asset, destination)
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead):
            if attempt == 2:
                raise
        else:
            return
        time.sleep(2 ** attempt)


def download_once(url, asset, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "SceneWorks-qualification"})
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        partial = Path(temporary.name)
        try:
            digest = hashlib.sha256()
            count = 0
            with urllib.request.urlopen(request, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > asset["bytes"]:
                        raise ValueError(f"Unexpected file length from {url}")
                    digest.update(chunk)
                    temporary.write(chunk)
            if count != asset["bytes"] or digest.hexdigest() != asset["sha256"]:
                raise ValueError(f"File integrity check failed for {url}")
            temporary.close()
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)


def hub_url(source, file, *, dataset=False):
    prefix = "datasets/" if dataset else ""
    return f"https://huggingface.co/{prefix}{source['repository']}/resolve/{source['revision']}/{file}"


def tgif_source_ids(directory):
    source = ASSETS["tgif"]
    source_ids = set()
    for asset in source["files"]:
        url = f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{asset['file']}"
        destination = directory / Path(asset["file"]).name
        download(url, asset, destination)
        with destination.open(newline="", encoding="utf-8") as stream:
            source_ids.update(str(int(row["image_id"])) for row in csv.DictReader(stream))
    return source_ids


def susy_source_ids(directory):
    asset = ASSETS["susy_source_index"]
    destination = directory / asset["file"]
    download(hub_url(asset, asset["file"], dataset=True), asset, destination)
    splits = json.loads(destination.read_text(encoding="utf-8"))
    return {str(int(Path(name).stem)) for split in splits.values() for name in split["coco"]}


def group_digest(coco_id):
    return hashlib.sha256(f"SW-7307/MagicBrush/v1/{coco_id}".encode()).hexdigest()


def split_for(coco_id):
    return "calibration" if int(group_digest(coco_id)[:8], 16) % 4 == 0 else "test"


def embedded_image(field):
    if not isinstance(field["bytes"], bytes):
        raise ValueError("The pinned MagicBrush shards must embed their image bytes")
    return Image.open(io.BytesIO(field["bytes"]))


def read_image(field):
    with embedded_image(field) as image:
        return image.convert("RGB")


def read_edit_mask(field):
    with embedded_image(field) as image:
        if image.mode != "RGBA":
            raise ValueError(f"Expected an RGBA MagicBrush edit mask, got {image.mode}")
        # The source contains a masked photograph. MagicBrush defines any
        # non-opaque alpha, including antialiasing, as inside the edit mask.
        return image.getchannel("A").point([255] * 255 + [0])


def save_image(image, directory, stem):
    path = directory / f"{stem}.png"
    image.save(path, compress_level=3)
    return {"path": f"regional/images/{path.name}", "sha256": file_sha256(path)}


def collect_cases(workdir, scratch, tgif_ids, susy_ids):
    import pyarrow.parquet as parquet

    candidates = defaultdict(list)
    counts = Counter()
    seen = set()
    source = ASSETS["magicbrush"]
    images = workdir / "regional" / "images"
    images.mkdir(parents=True, exist_ok=True)

    for shard in source["files"]:
        print(f"Acquiring {shard['file']}", flush=True)
        local = scratch / Path(shard["file"]).name
        download(hub_url(source, shard["file"], dataset=True), shard, local)
        try:
            for batch in parquet.ParquetFile(local).iter_batches(batch_size=8, columns=COLUMNS):
                for row in batch.to_pylist():
                    if row["turn_index"] != 1:
                        counts["subsequent_turns_excluded"] += 1
                        continue
                    coco_id = str(int(row["img_id"]))
                    if coco_id in seen:
                        raise ValueError(f"Duplicate first turn for COCO source {coco_id}")
                    seen.add(coco_id)
                    tgif_overlap = coco_id in tgif_ids
                    susy_overlap = coco_id in susy_ids
                    if tgif_overlap or susy_overlap:
                        counts["tgif_source_overlap_excluded"] += tgif_overlap
                        counts["susy_source_overlap_excluded"] += susy_overlap
                        counts["unique_source_overlap_excluded"] += 1
                        continue

                    target = read_image(row["target_img"])
                    mask = read_edit_mask(row["mask_img"])
                    if mask.size != target.size:
                        raise ValueError(f"Mask geometry mismatch for COCO source {coco_id}")
                    fraction = mask.histogram()[255] / (target.width * target.height)
                    if fraction in (0, 1):
                        counts["empty_or_full_mask_excluded"] += 1
                        continue
                    stratum = "small" if fraction <= SMALL_FRACTION else "larger"
                    split = split_for(coco_id)
                    counts[f"{split}_{stratum}_eligible_pairs"] += 1
                    priority = group_digest(coco_id)
                    bucket = candidates[(split, stratum)]
                    limit = COHORT_LIMITS[(split, stratum)]
                    if len(bucket) == limit and priority >= bucket[-1][0]:
                        continue

                    # Match resolution and encoding on the original to avoid a
                    # trivial class cue. MagicBrush's target/mask stay aligned.
                    pristine = read_image(row["source_img"]).resize(
                        target.size, Image.Resampling.BILINEAR
                    )
                    group = f"magicbrush-{coco_id}"
                    shared = {"group": group, "split": split, "source_shard": shard["file"]}
                    edited_case = {
                        **shared,
                        "id": f"{group}-edited",
                        "image": save_image(target, images, f"{group}-edited"),
                        "mask": save_image(mask, images, f"{group}-mask"),
                    }
                    pristine_case = {
                        **shared,
                        "id": f"{group}-pristine",
                        "image": save_image(pristine, images, f"{group}-pristine"),
                        "mask": None,
                    }
                    bucket.append((priority, edited_case, pristine_case))
                    bucket.sort(key=lambda item: item[0])
                    if len(bucket) > limit:
                        _, old_edit, old_pristine = bucket.pop()
                        for artifact in (old_edit["image"], old_edit["mask"], old_pristine["image"]):
                            (workdir / artifact["path"]).unlink()
        finally:
            local.unlink(missing_ok=True)

    cases = []
    for (split, stratum), bucket in sorted(candidates.items()):
        counts[f"{split}_{stratum}_selected_pairs"] = len(bucket)
        for _, edited, pristine in bucket:
            cases.extend((edited, pristine))
    if not cases:
        raise ValueError("No eligible known-mask pairs in pinned MagicBrush test shards")
    return cases, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args()

    directory = args.workdir / "regional"
    directory.mkdir(parents=True, exist_ok=True)
    for key in ("susy", "authentilens"):
        asset = ASSETS[key]
        download(hub_url(asset, asset["file"]), asset, directory / f"{key}.pt")

    with tempfile.TemporaryDirectory(dir=directory, prefix="acquire-") as path:
        scratch = Path(path)
        cases, selection = collect_cases(
            args.workdir, scratch, tgif_source_ids(scratch), susy_source_ids(scratch)
        )

    write_json(directory / "cases.json", {
        "schema_version": 1,
        "cases": cases,
        "selection": selection,
    })
    write_json(args.workdir / "regional_global_inputs.json", [
        {
            "id": case["id"],
            "path": case["image"]["path"],
            "sha256": case["image"]["sha256"],
            "stratum": "local_edit" if case["mask"] else "pristine",
        }
        for case in cases
    ])
    print(json.dumps(selection, sort_keys=True))


if __name__ == "__main__":
    main()
