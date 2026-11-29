#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["Pillow==11.3.0"]
# ///
"""Materialize the pinned image detector corpus, or an independently acquired qualification manifest."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import zlib


REPOSITORY = Path(__file__).resolve().parents[2]
PILOT = Path(__file__).with_name("corpus-pilot.json")
QUALIFICATION = Path(__file__).with_name("corpus-qualification.json")
CONFIRMATION = Path(__file__).with_name("corpus-confirmation.json")
HUMAN_CATEGORIES = {"camera", "illustration", "screenshot", "cgi", "edited"}
CATEGORIES = HUMAN_CATEGORIES | {"sceneworks", "generated"}
SPLITS = {"calibration", "test"}
MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024
FILE_ID = re.compile(r"[a-z0-9][a-z0-9_.-]{0,160}")
SHA256 = re.compile(r"[0-9a-f]{64}")
ARTIC_ID = re.compile(r"aic-[0-9]+")
ARTIC_843 = re.compile(r"https://www\.artic\.edu/iiif/2/[0-9a-f-]+/full/843,/0/default\.jpg")
ARTIC_REQUEST = Lock()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(manifest, qualification):
    confirmation = qualification and manifest.get("scope") in {"confirmation", "robust-confirmation"}
    expected_scope = "qualification" if qualification else "pilot"
    if confirmation:
        expected_scope = manifest["scope"]
    if manifest.get("schema") != 1 or manifest.get("scope") != expected_scope:
        raise ValueError(f"expected a schema 1 {expected_scope} source manifest")
    splits = {"test"} if confirmation else SPLITS
    categories = CATEGORIES - {"sceneworks"} if confirmation else CATEGORIES
    groups_by_slot = defaultdict(set)
    group_splits = {}
    family_splits = defaultdict(set)
    source_groups = {}
    ids = set()
    for entry in manifest["images"]:
        image_id, group = entry["id"], entry["group"]
        split, category = entry["split"], entry["category"]
        source = entry["source"]
        if not FILE_ID.fullmatch(image_id) or image_id in ids or not group:
            raise ValueError(f"invalid or repeated image ID or empty group: {image_id}")
        ids.add(image_id)
        if category not in categories or split not in splits or not SHA256.fullmatch(entry["sha256"]):
            raise ValueError(f"invalid category, split or SHA-256 for {image_id}")
        for key in ("uri", "rights", "record"):
            if not source.get(key):
                raise ValueError(f"missing {key} provenance for {image_id}")
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"group {group} crosses the split")
        if source_groups.setdefault(entry["sha256"], group) != group:
            raise ValueError(f"duplicate source bytes belong to different groups for {image_id}")
        if category in {"generated", "sceneworks"}:
            family = entry.get("family")
            if not family:
                raise ValueError(f"missing generator family for {image_id}")
            family_splits[family].add(split)
        if source.get("transport") == "hf_viewer" and qualification:
            raise ValueError(f"a dataset viewer rendition cannot qualify {image_id}")
        groups_by_slot[split, category].add(group)

    if any(len(splits) != 1 for splits in family_splits.values()):
        raise ValueError("a generator family crosses calibration and test")
    for split in sorted(splits):
        for category in sorted(categories):
            groups = groups_by_slot[split, category]
            # With zero false positives, 59 independent images are needed for the
            # one-sided exact 95% upper confidence limit to reach 5%.
            minimum = 59 if qualification and split == "test" and category in HUMAN_CATEGORIES else 1
            if len(groups) < minimum:
                raise ValueError(f"{split} {category} has {len(groups)} groups, needs at least {minimum}")
    held_out = {entry["family"] for entry in manifest["images"]
                if entry["split"] == "test" and entry["category"] == "generated"}
    if len(held_out) < 2:
        raise ValueError("test needs at least two fully generated families held out from calibration")


def validate_pilot_separation(qualification, pilot):
    pilot_groups = {image["group"] for image in pilot["images"]}
    pilot_hashes = {image["sha256"] for image in pilot["images"]}
    for image in qualification["images"]:
        if image["split"] != "test" or image["category"] == "sceneworks":
            continue
        if image["group"] in pilot_groups or image["sha256"] in pilot_hashes:
            raise ValueError(f"qualification test image {image['id']} overlaps the pilot")


def validate_confirmation_separation(confirmation, prior_manifests):
    fields = ("id", "group", "sha256", "family")
    used = defaultdict(set)
    for manifest in prior_manifests:
        for entry in manifest["images"]:
            for field in fields:
                if field in entry:
                    used[field].add(entry[field])
    for entry in confirmation["images"]:
        for field in fields:
            if entry.get(field) in used[field]:
                raise ValueError(f"confirmation image {entry['id']} overlaps prior data by {field}")


def validate_prompt_separation(confirmation, prior_manifests):
    prior_groups = {entry["group"] for manifest in prior_manifests for entry in manifest["images"]
                    if entry["category"] == "generated"}
    registry = confirmation["prior_prompt_sha256"]
    if registry.keys() != prior_groups or any(value is not None and not SHA256.fullmatch(value)
                                               for value in registry.values()):
        raise ValueError("prior prompt registry must cover all prior generated groups")
    used = {digest for digest in registry.values() if digest is not None}
    for entry in confirmation["images"]:
        if entry["category"] != "generated":
            continue
        source = entry["source"]
        prompt_hash = source.get("prompt_sha256")
        if prompt_hash is None:
            if source.get("prompt_identity") != "unavailable" or source.get("prompt_id") is not None:
                raise ValueError(f"unavailable prompt identity must be explicit for {entry['id']}")
            continue
        if not source.get("prompt_id") or not SHA256.fullmatch(prompt_hash) or prompt_hash in used:
            raise ValueError(f"invalid or overlapping known prompt for {entry['id']}")
        used.add(prompt_hash)


def get_bytes(url, byte_range=None):
    for attempt in range(3):
        try:
            return fetch_bytes(url, byte_range)
        except HTTPError as error:
            delay = retry_after_seconds(error.headers.get("Retry-After"))
            if error.code == 403:
                # A bare refusal is final. Retry once if the server explicitly invites it.
                if attempt != 0 or delay is None:
                    raise
            elif attempt == 2 or error.code not in {429, 500, 502, 503, 504}:
                raise
            if delay is not None and delay > 30:
                raise
            error.close()
            time.sleep(delay if delay is not None else 2 ** attempt)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def retry_after_seconds(value):
    if not value:
        return None
    try:
        if value.isascii() and value.isdecimal():
            return int(value)
        when = parsedate_to_datetime(value)
        if when.tzinfo is not None:
            return max(0.0, when.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def fetch_bytes(url, byte_range):
    target = urlsplit(url)
    if target.hostname == "www.artic.edu" and target.path.startswith("/iiif/"):
        with ARTIC_REQUEST:
            try:
                return request_bytes(url, byte_range)
            finally:
                # ArtIC asks for serial IIIF downloads with a second between images.
                time.sleep(1)
    return request_bytes(url, byte_range)


def request_bytes(url, byte_range):
    if urlsplit(url).scheme != "https":
        raise ValueError("expected an HTTPS source")
    headers = {"User-Agent": "SceneWorks/ImageAnalysisCorpus"}
    if byte_range is not None:
        first, last = byte_range
        headers["Range"] = f"bytes={first}-{last}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=45) as response:
        if urlsplit(response.geturl()).scheme != "https":
            raise ValueError("source redirected away from HTTPS")
        if byte_range is not None:
            expected = f"bytes {first}-{last}/"
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                raise ValueError("source did not return the requested byte range")
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError("image download exceeded size limit")
    if byte_range is not None and len(data) != last - first + 1:
        raise ValueError("source returned an incomplete byte range")
    return data


def viewer_image(source):
    # The dataset viewer signs individual rendition URLs. Resolve the row by
    # position, then verify both its immutable revision and its source image ID.
    params = {"dataset": source["repo"], "config": "default", "split": source["upstream_split"],
              "offset": source["row"], "length": 1, "cache_bust": int(time.time())}
    response = json.loads(get_bytes(f"https://datasets-server.huggingface.co/rows?{urlencode(params)}"))
    row = response["rows"][0]["row"]
    url = row["image"]["src"]
    if row["image_id"] != source["record"] or f"/--/{source['revision']}/--/" not in urlsplit(url).path:
        raise ValueError(f"dataset viewer changed revision or row for {source['record']}")
    return get_bytes(url)


def checked_path(root, location):
    path = (root / location).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"path leaves its source directory: {location}")
    return path


def conventional_edit(data, edit):
    from PIL import Image, ImageEnhance, __version__ as pillow_version

    if pillow_version != "11.3.0":
        raise ValueError("conventional edits require Pillow 11.3.0")
    with Image.open(BytesIO(data)) as image:
        image = ImageEnhance.Contrast(image.convert("RGB")).enhance(edit["contrast"])
        image = ImageEnhance.Color(image).enhance(edit["saturation"])
        png = BytesIO()
        image.save(png, format="PNG", compress_level=0)
    return png.getvalue()


def materialize_image(entry, workdir, manifest_root, artic_cache=None):
    source = entry["source"]
    image_id = entry["id"]
    kind = source["transport"]
    if artic_cache is not None and ARTIC_ID.fullmatch(image_id):
        data = cached_artic_image(entry, artic_cache)
    elif kind == "repository":
        data = checked_path(REPOSITORY, source["path"]).read_bytes()
    elif kind == "local":
        data = checked_path(manifest_root, source["path"]).read_bytes()
    else:
        data = download_source(source, image_id)
    if digest(data) != entry["sha256"]:
        raise ValueError(f"source SHA-256 mismatch for {image_id}")

    if "edit" in entry:
        data = conventional_edit(data, entry["edit"])
    suffix = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg"}
    extension = next((ext for magic, ext in suffix.items() if data.startswith(magic)), None)
    if extension is None:
        raise ValueError(f"expected JPG or PNG pixels for {image_id}")
    output = Path("images") / f"{image_id}{extension}"
    checked_path(workdir, output).write_bytes(data)
    row = {key: entry[key] for key in ("id", "group", "split", "category")}
    # Preserve the exact reporting source without passing source attributes to the detector.
    return {**row, "path": output.as_posix(), "sha256": digest(data),
            **({"family": entry["family"]} if "family" in entry else {})}


def artic_entries(manifest):
    entries = [entry for entry in manifest["images"] if ARTIC_ID.fullmatch(entry["id"])]
    for entry in entries:
        source = entry["source"]
        if (entry["category"] != "illustration" or "edit" in entry or source["rights"] != "CC0"
                or source["transport"] != "https" or not ARTIC_843.fullmatch(source["uri"])):
            raise ValueError(f"{entry['id']}: expected a pinned ArtIC CC0 843 JPEG")
    if not entries:
        raise ValueError("source manifest has no pinned ArtIC images")
    return entries


def cached_artic_image(entry, cache):
    file = checked_path(cache, f"{entry['id']}.jpg")
    with file.open("rb") as handle:
        return handle.read(MAX_DOWNLOAD_BYTES + 1)


def stage_artic(entries, output, cache):
    output.mkdir(parents=True)
    for entry in entries:
        image_id = entry["id"]
        if cache is None:
            data = download_source(entry["source"], image_id)
        else:
            data = cached_artic_image(entry, cache)
        if (len(data) > MAX_DOWNLOAD_BYTES or not data.startswith(b"\xff\xd8\xff")
                or digest(data) != entry["sha256"]):
            raise ValueError(f"invalid or changed ArtIC JPEG for {image_id}")
        (output / f"{image_id}.jpg").write_bytes(data)
    print(f"Staged {len(entries)} pinned ArtIC CC0 JPEGs at {output}")


def download_source(source, image_id):
    uri = source["uri"]
    transport = source["transport"]
    try:
        if transport == "hf_viewer":
            return viewer_image(source)
        if transport == "https":
            return get_bytes(uri)
        if transport != "https_range":
            raise ValueError(f"unknown source transport for {image_id}: {transport}")
        data = get_bytes(uri, source["byte_range"])
        if source.get("encoding") == "deflate":
            payload = zlib.decompressobj(-zlib.MAX_WBITS)
            data = payload.decompress(data, MAX_DOWNLOAD_BYTES + 1)
            if not payload.eof or len(data) > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"invalid or oversized ZIP member for {image_id}")
        return data
    except HTTPError as error:
        host = urlsplit(uri).hostname
        response_host = urlsplit(error.geturl() or uri).hostname
        if response_host and response_host != host:
            host = f"{host} via {response_host}"
        error.close()
        raise RuntimeError(f"{image_id}: HTTPS source {host} returned HTTP {error.code}") from None
    except (URLError, TimeoutError):
        raise RuntimeError(f"{image_id}: network failure for HTTPS source {urlsplit(uri).hostname}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("--manifest", type=Path, help="Use a qualification or confirmation source manifest.")
    parser.add_argument("--artic-cache", type=Path, help="Read the pinned ArtIC JPEGs from this directory.")
    parser.add_argument("--stage-artic", action="store_true", help="Stage only the pinned ArtIC JPEGs.")
    args = parser.parse_args()
    if (args.stage_artic or args.artic_cache) and args.manifest is None:
        parser.error("ArtIC staging and offline reads require a qualification or confirmation manifest")
    manifest_path = (args.manifest or PILOT).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate(manifest, args.manifest is not None)
    if args.manifest is not None:
        pilot = json.loads(PILOT.read_text(encoding="utf-8"))
        if manifest["scope"] in {"confirmation", "robust-confirmation"}:
            development = json.loads(QUALIFICATION.read_text(encoding="utf-8"))
            prior = (pilot, development)
            if manifest["scope"] == "robust-confirmation":
                prior += (json.loads(CONFIRMATION.read_text(encoding="utf-8")),)
                validate_prompt_separation(manifest, prior)
            validate_confirmation_separation(manifest, prior)
        else:
            validate_pilot_separation(manifest, pilot)
    workdir = args.workdir.resolve()
    artic_cache = args.artic_cache.resolve() if args.artic_cache else None
    if args.stage_artic:
        stage_artic(artic_entries(manifest), workdir, artic_cache)
        return
    if artic_cache is not None:
        artic_entries(manifest)
    workdir.mkdir(parents=True, exist_ok=True)
    checked_path(workdir, "images").mkdir(exist_ok=True)
    # Publish the scorer's input only after every checked source is materialized.
    index = workdir / "corpus.json"
    lock = workdir / ".materializing-corpus"
    lock.mkdir()
    try:
        if index.exists():
            parser.error(f"corpus already exists at {index}; choose a new output directory")
        with ThreadPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(lambda entry: materialize_image(entry, workdir, manifest_path.parent, artic_cache),
                                 manifest["images"]))
        index_data = (json.dumps(rows, indent=2) + "\n").encode("utf-8")
        provenance = {"scope": manifest["scope"], "manifest_sha256": digest(manifest_path.read_bytes()),
                      "corpus_sha256": digest(index_data),
                      "limitations": manifest.get("limitations", []),
                      "sources": {entry["id"]: {key: value for key, value in entry.items()
                                                if key in {"source", "sha256", "edit"}}
                                  for entry in manifest["images"]}}
        checked_path(workdir, "corpus-provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        pending = checked_path(workdir, "corpus.pending")
        pending.write_bytes(index_data)
        pending.replace(index)
    finally:
        lock.rmdir()
    print(f"Materialized {len(rows)} {manifest['scope']} images at {index}")


if __name__ == "__main__":
    main()
