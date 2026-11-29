#!/usr/bin/env python3
"""Observe a dedicated native macOS installed-application acceptance run."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from ax_broker import Channel
from launch import open_local, sha256

FLOWS = (
    ("Advanced fullscreen preview, Original", "original"),
    ("Simple preview, Upscaled", "upscaled"),
    ("Image Editor, catalog Original", "original"),
    ("Image Editor, native direct upload", "original"),
)
VIEWS = {
    "base": ("Analyzed image", "Image as analyzed by the detector"),
    "residual": ("High-pass residual", "High-pass residual over the analyzed image"),
    "spectrum": ("FFT spectrum", "Two-dimensional frequency spectrum"),
    "ela": ("Error Level Analysis", "Differences after JPEG recompression"),
    "region": ("Regional evidence", "Regional detector evidence over the analyzed image"),
}
INTERPRETATION = {"strong": "Strong evidence", "low": "Low evidence", "inconclusive": "Inconclusive"}
ONLINE_OPENER = build_opener(ProxyHandler({}))
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_PNG_BYTES = 8 * 1024 * 1024
MAX_DIAGNOSTIC_SIDE = 1024
ANALYSIS_ROUTE = "/api/v1/projects/:project_id/ai-analysis/jobs"
INSTALL_GUIDANCE = "Install or repair AI Image Analysis in Model Manager → Utility Models, then try again."


def ax_rows(tree):
    return [(len(line) - len(line.lstrip()), *line.strip().split(" | "))
            for line in tree.splitlines() if line.strip()]


def ax_scope(rows, name):
    for index, (depth, role, *names) in enumerate(rows):
        if role not in {"AXDialog", "AXGroup"} or name not in names:
            continue
        end = next((stop for stop in range(index + 1, len(rows)) if rows[stop][0] <= depth), len(rows))
        return rows[index + 1:end]
    return []


def ax_has(rows, name, role=None, state=None):
    return any((role is None or kind == role) and name in names and
               (state is None or f"state={state}" in names) for _, kind, *names in rows)


def checkpoint_matches(tree, surface, asset_name, upload):
    rows = ax_rows(tree)
    if ax_has(rows, "Analyze for AI", "AXHeading"):
        return False
    if surface in {"advanced", "simple", "catalog-preview"}:
        simple = surface == "simple"
        dialog = ax_scope(rows, "Image preview" if simple else "Asset preview")
        variants = ax_scope(dialog, "Image variant")
        return (ax_has(dialog, "Analyze for AI", "AXButton") and
                ax_has(dialog, "Close preview" if simple else "Enter full screen", "AXButton") and
                ax_has(dialog, "Use as reference" if simple else "Edit", "AXButton") and
                ax_has(variants, "Upscaled" if simple else "Original", state=1) and
                ax_has(variants, "Original" if simple else "Upscaled", state=0))
    if surface == "editor-file-picker":
        picker = ax_scope(rows, "Open image")
        return (ax_has(picker, "File", "AXRadioButton") and
                ax_has(picker, "Browse files", "AXButton"))
    if (ax_scope(rows, "Asset preview") or ax_scope(rows, "Image preview") or ax_scope(rows, "Open image") or
        not ax_has(rows, "Image Editor", "AXHeading") or
        not ax_has(rows, "Analyze for AI", "AXButton")):
        return False
    catalog_source = ax_has(rows, "Source", "AXButton")
    if surface == "editor-catalog":
        return catalog_source and ax_has(rows, asset_name, "AXStaticText")
    if surface == "editor-upload":
        large_source = any(role == "AXStaticText" and any(
            name.startswith("Large source scaled from ") and "for reliable WebKit editing" in name for name in names
        ) for _, role, *names in rows)
        return not catalog_source and ax_has(rows, upload.name, "AXStaticText") and large_source
    raise ValueError(f"Unknown AX checkpoint surface: {surface}")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def verified_file(root, relative, digest):
    file = (root / relative).resolve(strict=True)
    assert file.is_relative_to(root.resolve()) and sha256(file) == digest, f"Incorrect bytes: {file}"
    return file


def prepare(root):
    sources = read(root / "installed-evidence/sources.json")
    qualification = read(root / "installed-evidence/qualification.json")
    manifest = root / "installed-fixture/fixture.json"
    assert sha256(manifest) == qualification["fixtureSha256"]
    spec = read(manifest)
    assert spec["qualification"]["archiveSha256"] == sources["e4"]["digest"].removeprefix("sha256:")
    assert spec["qualification"]["sourceSha"] == sources["e4"]["sourceSha"]
    assert spec["qualification"]["frozenSha256"] == qualification["frozenSha256"]
    package = root / "macos-package"
    receipt = read(package / "provenance.json")
    assert receipt["source_sha"] == receipt["workflow_sha"] == sources["packageSha"]
    assert receipt["inference_sha"] == sources["inferenceSha"]
    assert receipt["run_id"] == sources["package"]["runId"] and receipt["run_attempt"] == sources["package"]["attempt"]
    assert receipt["signing"] == "ad-hoc" and receipt["architecture"] == "arm64"
    archive = (package / "SHA256SUMS").read_text().split()
    assert len(archive) == 2 and archive[1] == "SceneWorks-macos-arm64.zip"
    verified_file(package, archive[1], archive[0])
    app_root = root / "macos-app"
    app_root.mkdir()
    subprocess.run(["/usr/bin/ditto", "-x", "-k", str(package / archive[1]), str(app_root)], check=True)
    app = app_root / "SceneWorks.app"
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    verified_file(app, receipt["metallib"]["path"], receipt["metallib"]["sha256"])
    verified_file(app, receipt["onnxruntime"]["path"], receipt["onnxruntime"]["sha256"])
    check_ort = json.loads(subprocess.check_output([
        sys.executable, "-I", "-B", "apps/desktop/scripts/stage-onnxruntime.py", "--verify-bundle", str(app),
    ]))
    assert check_ort == receipt["onnxruntime"]
    save(root / "installed-evidence/package.json", receipt)

    reports = list((root / "installed-e4").glob("**/frozen-mixture.json"))
    assert len(reports) == 1 and sha256(reports[0]) == qualification["frozenSha256"]
    by_hash = {model["sha256"]: model["asset"] for model in read(reports[0])["models"].values()}
    hf = root / "macos-models"
    hf.mkdir()
    for model in spec["models"]:
        path = Path(model["path"]).relative_to("cache/huggingface")
        destination = hf / path
        destination.parent.mkdir(parents=True)
        url = by_hash[model["sha256"]]
        assert url.startswith("https://huggingface.co/")
        with ONLINE_OPENER.open(url, timeout=60) as response, destination.open("xb") as output:
            shutil.copyfileobj(response, output)
        verified_file(hf, path, model["sha256"])
    # The packaged app's native upload needs a local file while the app is offline.
    upload = root / "native-original.jpg"
    shutil.copyfile(verified_file(manifest.parent, spec["original"]["path"], spec["original"]["sha256"]), upload)
    assert sha256(upload) == spec["original"]["sha256"]


@contextlib.contextmanager
def missing_checkpoint(hf, model):
    relative = Path(model["path"]).relative_to("cache/huggingface")
    checkpoint = verified_file(hf, relative, model["sha256"])
    if checkpoint != hf.resolve(strict=True) / relative:
        raise ValueError("Expected the exact task-owned restored checkpoint path")
    holding = Path(tempfile.mkdtemp(prefix=".withheld-detector-", dir=hf))
    backup = holding / checkpoint.name
    try:
        checkpoint.rename(backup)
        yield
    finally:
        if backup.exists():
            backup.replace(checkpoint)
            verified_file(hf, relative, model["sha256"])
        holding.rmdir()


def missing_detector_detail(tree, repo_and_file):
    dialog = ax_scope(ax_rows(tree), "Analyze for AI")
    if not ax_has(dialog, "Analysis failed", "AXStaticText"):
        return None
    assert not ax_has(dialog, "AI evidence score") and not ax_has(dialog, "Diagnostic view")
    assert ax_has(dialog, "Close", "AXButton") and ax_has(dialog, "Try again", "AXButton")
    details = {name for _, role, *names in dialog if role == "AXStaticText" for name in names
               if INSTALL_GUIDANCE + " " + repo_and_file + ":" in name}
    assert len(details) == 1, "The dialog did not identify the missing detector and its repair action"
    return next(iter(details))


def read_analysis_conflict(log, offset, detail):
    log.seek(offset)
    chunk = log.read(1024 * 1024 + 1)
    if len(chunk) > 1024 * 1024:
        raise RuntimeError("Missing-detector API log window exceeded its bound")
    records = [json.loads(line) for line in chunk.rpartition(b"\n")[0].splitlines()]
    attempts = [event for event in records if event.get("event") == "api_request_duration" and
                event.get("method") == "POST" and event.get("route") == ANALYSIS_ROUTE]
    if not attempts:
        return None
    assert len(attempts) == 1 and attempts[0]["status"] == 409, "Expected one rejected UI analysis submission"
    matching_errors = [event for event in records if event.get("event") == "api_error" and
                       event.get("status") == 409 and event.get("detail") == detail]
    return {"request": attempts[0], "matchingError": matching_errors[-1] if matching_errors else None,
            "expectedResponseCode": "model_artifact_incomplete",
            "responseCodeEvidence": "installed source maps the observed repair detail to this code. API logs record the HTTP status."}


def observe_missing_detector(hf, model, api_log, jobs, ui_dump, wait_for, evidence, point, ready):
    initial = [(row["id"], row["status"]) for row in jobs()]
    repo_and_file = f'{model["repo"]}/{Path(model["path"]).name}'
    snapshot = evidence / "missing-detector-ui.txt"
    with api_log.open("rb") as log:
        offset = log.seek(0, os.SEEK_END)
        with missing_checkpoint(hf, model):
            ready(point)

            def failed():
                assert [(row["id"], row["status"]) for row in jobs()] == initial, "Missing detector enqueued an analysis"
                tree = ui_dump()
                if ax_has(ax_rows(tree), "Analyze for AI", "AXHeading"):
                    snapshot.write_text(tree)
                detail = missing_detector_detail(tree, repo_and_file)
                if not detail or not (api := read_analysis_conflict(log, offset, detail)):
                    return None
                assert [(row["id"], row["status"]) for row in jobs()] == initial, "Missing detector enqueued an analysis"
                return tree, detail, api

            tree, detail, api = wait_for(failed, 45, "native analysis repair guidance and the matching HTTP 409")
    snapshot.write_text(tree)
    result = {"sourceEvidence": point, "withheldModel": model, "restoredSha256": model["sha256"],
              "detail": detail, "api": api, "analysisJobsBefore": len(initial), "analysisJobsAfter": len(initial),
              "ui": {"file": snapshot.name, "sha256": sha256(snapshot), "scoreVisible": False}}
    save(evidence / "missing-detector.json", result)
    return result


def analysis_result(job, source, detector_version, worker, label):
    assert job["status"] == "completed" and job["digest"] == source["sha256"], label
    assert job["requested_gpu"] == job["assigned_gpu"] == "cpu" and job["worker_id"] == worker, label
    result = json.loads(job["result_json"])
    score = result["score"]
    interpretation = result["interpretation"]
    assert math.isfinite(score) and 0 <= score <= 100
    assert result["detectorVersion"] == detector_version and interpretation in INTERPRETATION
    tolerance = source["scoreTolerance"]
    expected = source["expectedScore"]
    assert 0 <= tolerance <= 0.001
    delta = score - expected
    parity = {"jobId": job["id"], "actual": score, "expected": expected,
              "absoluteDelta": abs(delta), "tolerance": tolerance,
              "interpretation": interpretation, "expectedInterpretation": source["interpretation"],
              "passed": abs(delta) <= tolerance and interpretation == source["interpretation"]}
    return result, parity


def png_dimensions(png):
    """Verify the bounded, noninterlaced, eight-bit PNGs written by the worker."""
    if len(png) > MAX_PNG_BYTES or not png.startswith(PNG_SIGNATURE):
        raise ValueError("Invalid PNG signature or byte limit")
    offset = len(PNG_SIGNATURE)
    width = height = channels = 0
    idat = bytearray()
    seen_idat = after_idat = False
    while offset + 12 <= len(png):
        size, kind = struct.unpack_from(">I4s", png, offset)
        start = offset + 8
        end = start + size
        if end + 4 > len(png) or not kind.isalpha() or kind[2] & 0x20:
            raise ValueError("Invalid or truncated PNG chunk")
        data = memoryview(png)[start:end]
        crc = struct.unpack_from(">I", png, end)[0]
        if zlib.crc32(data, zlib.crc32(kind)) != crc:
            raise ValueError("Invalid PNG chunk CRC")
        if offset == len(PNG_SIGNATURE):
            if kind != b"IHDR" or size != 13:
                raise ValueError("Invalid PNG header")
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", data)
            channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
            if (not (1 <= width <= MAX_DIAGNOSTIC_SIDE and 1 <= height <= MAX_DIAGNOSTIC_SIDE) or
                    depth != 8 or not channels or compression or filtering or interlace):
                raise ValueError("Unsupported diagnostic PNG raster")
        elif kind == b"IDAT":
            if after_idat:
                raise ValueError("Non-consecutive PNG image data")
            seen_idat = True
            idat.extend(data)
        elif kind == b"IEND":
            if size or end + 4 != len(png) or not idat:
                raise ValueError("Invalid PNG end")
            break
        else:
            if kind[0] & 0x20 == 0:
                raise ValueError("Unsupported critical PNG chunk")
            after_idat = after_idat or seen_idat
        offset = end + 4
    else:
        raise ValueError("Truncated PNG without an end chunk")

    stride = width * channels + 1
    expected = stride * height
    inflater = zlib.decompressobj()
    try:
        raster = inflater.decompress(idat, expected + 1)
    except zlib.error as error:
        raise ValueError("Invalid PNG compressed data") from error
    if (len(raster) != expected or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail or
            any(raster[offset] > 4 for offset in range(0, expected, stride))):
        raise ValueError("Invalid or incomplete PNG scanlines")
    return [width, height]


def diagnostic_evidence(request, project, job_id, key, source, result, output=None):
    keys = {"base", "residual", "spectrum"}
    if key == "original":
        keys.add("ela")
    if source["regionalExpected"]:
        keys.add("region")
    assert set(result["diagnostics"]) == keys
    diagnostics = {}
    if output is not None:
        output.mkdir(parents=True)
    for kind in VIEWS:
        if kind not in keys:
            continue
        path = f"/api/v1/projects/{project}/ai-analysis/jobs/{job_id}/diagnostics/{kind}"
        assert result["diagnostics"][kind] == path
        png = request(path, png=True)
        dimensions = png_dimensions(png)
        if kind != "spectrum":
            assert dimensions == source["diagnosticSize"]
        item = {"dimensions": dimensions, "sha256": hashlib.sha256(png).hexdigest()}
        if output is not None:
            file = output / f"{kind}.png"
            file.write_bytes(png)
            item["file"] = "/".join(file.parts[-3:])
        diagnostics[kind] = item
    return diagnostics


def project_jobs(db, project):
    return db.execute("SELECT id,status,requested_gpu,assigned_gpu,worker_id,result_json,"
                      "json_extract(payload_json,'$.analysisOriginalSha256') AS digest "
                      "FROM jobs WHERE type='image_ai_analysis' AND project_id=? ORDER BY rowid",
                      (project,)).fetchall()


def score_probe(request, wait_for, db, evidence, project, assets, spec, worker):
    runs = {}
    assert project_jobs(db, project) == [], "Score probe requires a fresh analysis queue"
    for index, key in enumerate(("original", "upscaled"), 1):
        asset_id = assets[key]["id"]
        nonce = str(uuid4())
        boundary = str(uuid4())
        body = f'--{boundary}\r\nContent-Disposition: form-data; name="assetId"\r\n\r\n{asset_id}\r\n--{boundary}--\r\n'.encode()
        admission = request(f"/api/v1/projects/{project}/ai-analysis/jobs?requestId={nonce}", body,
                            {"Content-Type": f"multipart/form-data; boundary={boundary}"}, expected_status=201)
        assert admission["type"] == "image_ai_analysis"
        job_id = admission["id"]

        def completed():
            rows = project_jobs(db, project)
            assert len(rows) <= index, "Unexpected extra job during the score probe"
            if len(rows) == index:
                assert rows[-1]["id"] == job_id, "Unexpected job during the score probe"
                if rows[-1]["status"] in {"completed", "failed", "canceled", "interrupted"}:
                    return rows[-1]
            return None

        job = wait_for(completed, 300, f"{key} score probe")
        source = spec[key]
        raw = {"assetId": asset_id, "jobId": job_id, "httpStatus": 201, "status": job["status"],
               "sourceSha256": job["digest"], "expectedSourceSha256": source["sha256"],
               "requestedGpu": job["requested_gpu"], "assignedGpu": job["assigned_gpu"],
               "workerId": job["worker_id"], "rawResult": json.loads(job["result_json"])}
        receipt = evidence / f"score-probe-{key}.json"
        save(receipt, raw)
        result, parity = analysis_result(job, source, spec["detectorVersion"], worker, key)
        raw["scoreParity"] = {**parity, "signedDelta": parity["actual"] - parity["expected"]}
        save(receipt, raw)
        raw["diagnostics"] = diagnostic_evidence(request, project, job_id, key, source, result,
                                                 evidence / "score-probe-diagnostics" / key)
        save(receipt, raw)
        runs[key] = raw
        print(f"Recorded macOS local API score for {key}: {parity['actual']:.12f} "
              f"(reference {parity['expected']:.12f}, {parity['interpretation']})", flush=True)

    original, upscaled = [runs[key]["diagnostics"] for key in ("original", "upscaled")]
    comparisons = {kind: {"sha256Differs": original[kind]["sha256"] != upscaled[kind]["sha256"],
                          "dimensionsDiffer": original[kind]["dimensions"] != upscaled[kind]["dimensions"]}
                   for kind in original if kind in upscaled}
    save(evidence / "macos-score-probe.json", {
        "platform": "macos", "scope": "installed local API CPU score diagnostic", "uiAcceptance": False,
        "detectorVersion": spec["detectorVersion"], "models": spec["models"],
        "workerId": worker, "allFixtureParity": all(run["scoreParity"]["passed"] for run in runs.values()),
        "runs": runs, "diagnosticDifferences": comparisons,
    })


def runtime(seed=False, probe=False):
    env = os.environ
    root = Path(env["SCENEWORKS_MACOS_INPUTS"])
    evidence = Path(env["SCENEWORKS_TEST_EVIDENCE"])
    endpoint = env["SCENEWORKS_TEST_ENDPOINT"]
    manifest = root / "installed-fixture/fixture.json"
    spec = read(manifest)
    upload = root / "native-original.jpg"
    assert sha256(upload) == spec["original"]["sha256"]
    hf = Path(env["SCENEWORKS_TEST_HF"])
    if not seed:
        for model in spec["models"]:
            verified_file(hf, Path(model["path"]).relative_to("cache/huggingface"), model["sha256"])
    ax = [env["SCENEWORKS_TEST_AX"], env["SCENEWORKS_TEST_PID"], env["SCENEWORKS_TEST_APP"]]
    broker_run = env.get("SCENEWORKS_TEST_AX_BROKER")
    broker = Channel(Path(broker_run)) if broker_run else None

    def ui_dump():
        if broker:
            return broker.request("dump", pid=int(ax[1]))
        return subprocess.check_output([*ax, "dump"], text=True, timeout=20)

    def request(route, data=None, headers=None, png=False, expected_status=None):
        with open_local(endpoint, route, data, headers) as response:
            if expected_status is not None:
                assert response.status == expected_status
            if png:
                assert response.headers.get_content_type() == "image/png"
                return response.read(MAX_PNG_BYTES + 1)
            return json.load(response)

    def wait_for(check, seconds, description):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if result := check():
                return result
            time.sleep(0.25)
        raise RuntimeError(f"Timed out waiting for {description}")

    health = request("/api/v1/health")
    assert health["readiness"]["status"] == "ready"
    jobs_db = Path(health["directories"]["jobsDb"]).resolve(strict=True)
    assert jobs_db.is_relative_to(Path(env["SCENEWORKS_TEST_DATA"]).resolve())
    if seed:
        projects = request("/api/v1/projects")
        if not projects:
            project = request("/api/v1/projects", json.dumps({"name": "Installed image analysis"}).encode(),
                              {"Content-Type": "application/json"})
            projects = [project]
        assert len(projects) == 1
        project = projects[0]["id"]
        route = f"/api/v1/projects/{project}/assets"
        assert request(route) == []
        assets = {}
        for key, content_type in (("original", "image/jpeg"), ("upscaled", "image/png")):
            fixture = verified_file(manifest.parent, spec[key]["path"], spec[key]["sha256"])
            data = fixture.read_bytes()
            boundary = str(uuid4())
            body = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{fixture.name}"\r\nContent-Type: {content_type}\r\n\r\n'.encode() + data + b"\r\n"
            if key == "upscaled":
                provenance = json.dumps({"isUpscaled": True, "upscaledFromAssetId": assets["original"]["id"]})
                body += f'--{boundary}\r\nContent-Disposition: form-data; name="provenance"\r\n\r\n{provenance}\r\n'.encode()
            assets[key] = request(route, body + f"--{boundary}--\r\n".encode(),
                                  {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        assert assets["upscaled"]["extra"]["upscaledFromAssetId"] == assets["original"]["id"]
        save(evidence / "seed.json", {"project": project, "assets": assets})
        return

    workers = request("/api/v1/workers")
    utility = [item["id"] for item in workers if item["gpuId"] == "cpu" and
               {"cpu", "image_ai_analysis"}.issubset(item["capabilities"])]
    assert len(utility) == 1, "Expected the registered CPU image-analysis worker"
    staged = read(evidence / "seed.json")
    project, assets = staged["project"], staged["assets"]
    projects = request("/api/v1/projects")
    assert len(projects) == 1 and projects[0]["id"] == project
    catalog = request(f"/api/v1/projects/{project}/assets")
    assert {asset["id"] for asset in catalog} == {asset["id"] for asset in assets.values()}
    if probe:
        with contextlib.closing(sqlite3.connect(jobs_db.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            score_probe(request, wait_for, db, evidence, project, assets, spec, utility[0])
        return
    checkpoints = (
        (("1-source", "advanced"),),
        (("2-source", "simple"),),
        (("3-preview", "catalog-preview"), ("3-source", "editor-catalog")),
        (("4-file", "editor-file-picker"), ("4-source", "editor-upload")),
    )
    save(evidence / "operator.json", {"pid": int(ax[1]), "app": ax[2], "endpoint": endpoint,
         "workspace": project, "assets": assets, "nativeUpload": str(upload),
         "flows": [{"label": label, "checkpoints": [name for name, _ in points]}
                   for (label, _), points in zip(FLOWS, checkpoints, strict=True)] +
                  [{"label": "Advanced Original with a missing detector", "checkpoints": ["5-source"]}]})
    print(f"Task native UI ready. Use the exact bundle in {evidence / 'operator.json'}", flush=True)

    with contextlib.closing(sqlite3.connect(jobs_db.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        runs = []
        def jobs():
            return project_jobs(db, project)

        def capture_checkpoint(name, surface, key, expected_jobs):
            request_file = evidence / f"capture-{name}"
            print(f"Waiting for native checkpoint {name}. Request it at {request_file}", flush=True)

            def capture_requested():
                assert len(jobs()) == expected_jobs, f"Analysis was submitted before native checkpoint {name}"
                return request_file.is_file()

            wait_for(capture_requested, 150, f"operator checkpoint {name}")
            tree = ui_dump()
            assert len(jobs()) == expected_jobs, f"Analysis was submitted while capturing native checkpoint {name}"
            dump_file = evidence / f"checkpoint-{name}.txt"
            dump_file.write_text(tree)
            assert checkpoint_matches(tree, surface, assets[key]["displayName"], upload), (
                f"Unexpected native surface for {name}; see {dump_file}"
            )
            return {"checkpoint": name, "surface": surface, "file": dump_file.name, "sha256": sha256(dump_file)}

        def ready(point):
            name = point["checkpoint"]
            save(evidence / f"ready-{name}.json", point)
            print(f"Verified native checkpoint {name}", flush=True)

        for index, ((label, key), points) in enumerate(zip(FLOWS, checkpoints, strict=True), 1):
            source_evidence = []
            for name, surface in points:
                point = capture_checkpoint(name, surface, key, index - 1)
                source_evidence.append(point)
                ready(point)

            def submitted():
                rows = jobs()
                assert len(rows) <= index, "Unexpected extra image analysis submission"
                return rows[-1]["id"] if len(rows) == index else None

            submitted_id = wait_for(submitted, 45, f"{label} Analyze for AI action after its checkpoint")

            def completed():
                rows = jobs()
                assert len(rows) == index and rows[-1]["id"] == submitted_id, "Unexpected job during scoring"
                if rows[-1]["status"] in {"completed", "failed", "canceled", "interrupted"}:
                    return rows[-1]
                return None

            job = wait_for(completed, 300, label)
            source = spec[key]
            result, parity = analysis_result(job, source, spec["detectorVersion"], utility[0], label)
            score = result["score"]
            save(evidence / f"flow-{index}-parity.json", parity)
            diagnostics = diagnostic_evidence(request, project, job["id"], key, source, result)

            def view():
                tree = ui_dump()
                if (INTERPRETATION[result["interpretation"]] not in tree or
                    spec["detectorVersion"] not in tree or "AI evidence score" not in tree or
                    f"{score:.1f}".rstrip("0").rstrip(".") not in tree):
                    return False
                for kind, (control, alt) in VIEWS.items():
                    if kind not in diagnostics:
                        assert not ax_has(ax_rows(tree), control)
                    elif alt in tree:
                        (evidence / f"flow-{index}-{kind}.txt").write_text(tree)
                return all((evidence / f"flow-{index}-{kind}.txt").is_file() for kind in diagnostics)

            wait_for(view, 180, f"{label} score and all diagnostic tabs")
            runs.append({"flow": label, "sourceEvidence": source_evidence,
                         "jobId": job["id"], "originalSha256": job["digest"],
                         "workerId": job["worker_id"], "gpuId": "cpu", "score": score,
                         "scoreParity": parity,
                         "interpretation": result["interpretation"], "detectorVersion": result["detectorVersion"],
                         "diagnostics": diagnostics})
            save(evidence / f"flow-{index}.json", runs[-1])
            print(f"Observed native flow {index}/{len(FLOWS)}: {label}; score parity "
                  f"{'passed' if parity['passed'] else 'failed'}", flush=True)
        api_log = Path(env["SCENEWORKS_TEST_API_LOG"]).resolve(strict=True)
        profile = Path(env["SCENEWORKS_TEST_DATA"]).resolve(strict=True).parent
        if hf.resolve(strict=True) != profile / "hf" or not api_log.is_relative_to(profile):
            raise ValueError("Missing-detector check requires the installed task's own cache and API log")
        point = capture_checkpoint("5-source", "advanced", "original", len(FLOWS))
        failure = observe_missing_detector(hf, spec["models"][0], api_log, jobs, ui_dump, wait_for,
                                           evidence, point, ready)
        print("Observed native missing-detector repair guidance and HTTP 409; restored checkpoint", flush=True)
        original = [run for run in runs if run["originalSha256"] == spec["original"]["sha256"]]
        assert all(run["diagnostics"] == original[0]["diagnostics"] and run["score"] == original[0]["score"] for run in original)
        passed = all(run["scoreParity"]["passed"] for run in runs)
        report_name = "image-analysis.json" if passed else "image-analysis.failed.json"
        save(evidence / report_name, {"platform": "macos", "scope": "packaged native WKWebView",
             "network": "external INET denied for desktop and inherited API/workers; WebKit XPC not covered",
             "models": spec["models"], "workers": workers, "runs": runs, "missingDetector": failure})
        if not passed:
            raise RuntimeError("Installed macOS score differs from the qualified reference; see parity receipts")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]).resolve())
    elif sys.argv[1:] == ["seed"]:
        runtime(seed=True)
    elif sys.argv[1:] == ["score-probe"]:
        runtime(probe=True)
    elif len(sys.argv) == 1:
        runtime()
    else:
        raise SystemExit("Usage: witness.py prepare <run directory> | witness.py seed | witness.py score-probe | witness.py")
