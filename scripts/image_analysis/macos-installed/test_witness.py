"""Test the macOS acceptance witness without launching a model or product app."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import json
from pathlib import Path
import select
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
import zlib

from ax_broker import Channel, EXECUTABLE, receive
from launch import group_members, open_local, stop_process_group
from witness import (
    ANALYSIS_ROUTE, INSTALL_GUIDANCE, PNG_SIGNATURE, checkpoint_matches,
    missing_checkpoint, missing_detector_detail, observe_missing_detector,
    png_dimensions, read_analysis_conflict, score_probe,
)

ADVANCED = """AXWindow | SceneWorks
  AXGroup | Asset preview
    AXButton | Enter full screen
    AXGroup | Image variant
      AXCheckBox | Original | state=1
      AXCheckBox | Upscaled | state=0
    AXButton | Analyze for AI
    AXButton | Edit
"""
SIMPLE = """AXWindow | SceneWorks
  AXGroup | Image preview
    AXButton | Close preview
    AXGroup | Image variant
      AXCheckBox | Original | state=0
      AXCheckBox | Upscaled | state=1
    AXButton | Use as reference
    AXButton | Analyze for AI
"""
EDITOR = """AXWindow | SceneWorks
  AXHeading | Image Editor
  AXStaticText | original
  AXButton | Analyze for AI
  AXButton | Source
"""
UPLOAD = """AXWindow | SceneWorks
  AXHeading | Image Editor
  AXStaticText | native-original.jpg
  AXButton | Analyze for AI
  AXStaticText | Large source scaled from 2304 x 4608 to 2048 x 4096 for reliable WebKit editing.
"""
CHOOSER = """AXWindow | SceneWorks
  AXGroup | Open image
    AXHeading | Open image
    AXTabGroup | Add source
      AXRadioButton | File
      AXRadioButton | Asset Library
    AXButton | Browse files
"""


class NativeCheckpoints(unittest.TestCase):
    def test_each_checkpoint_requires_its_own_visible_surface_and_source(self):
        cases = {
            "advanced": ADVANCED, "simple": SIMPLE, "editor-catalog": EDITOR,
            "editor-upload": UPLOAD, "editor-file-picker": CHOOSER,
        }
        for surface in cases:
            for observed, tree in cases.items():
                with self.subTest(surface=surface, observed=observed):
                    self.assertEqual(checkpoint_matches(tree, surface, "original", Path("native-original.jpg")),
                                     surface == observed)

    def test_preview_requires_native_selected_variant_and_its_own_action(self):
        for wrong in (
            ADVANCED.replace("Original | state=1", "Original | state=0"),
            ADVANCED.replace("Original | state=1", "Original"),
            ADVANCED.replace("    AXButton | Analyze for AI", "  AXButton | Analyze for AI"),
            ADVANCED + "  AXHeading | Analyze for AI\n",
        ):
            self.assertFalse(checkpoint_matches(wrong, "advanced", "original", Path("native-original.jpg")))
        self.assertTrue(checkpoint_matches(ADVANCED, "catalog-preview", "original", Path("native-original.jpg")))
        self.assertFalse(checkpoint_matches(ADVANCED.replace("AXButton | Edit", ""), "catalog-preview",
                                            "original", Path("native-original.jpg")))


class TaskCleanup(unittest.TestCase):
    def test_kills_term_ignoring_descendant_even_after_desktop_exits(self):
        child = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 "print(os.getpid(), flush=True); time.sleep(30)")
        leader = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', sys.argv[1]]); time.sleep(30)"
        with subprocess.Popen([sys.executable, "-c", leader, child], start_new_session=True,
                              stdout=subprocess.PIPE, text=True) as process:
            try:
                self.assertTrue(select.select([process.stdout], [], [], 5)[0], "test descendant never started")
                pid = int(process.stdout.readline())
                self.assertIn(pid, group_members(process.pid))
                receipt = stop_process_group(process, term_timeout=0.2)
                self.assertIn(pid, receipt["initialPids"])
                self.assertTrue(receipt["escalated"])
                self.assertEqual(receipt["remainingPids"], [])
                self.assertEqual(group_members(process.pid), [])
                self.assertEqual(process.returncode, -signal.SIGTERM)
            finally:
                if group_members(process.pid):
                    stop_process_group(process, term_timeout=0)


@unittest.skipUnless(sys.platform == "darwin", "native Darwin peer and process validation")
class AxBroker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="sw385-test-console-broker-long-job-parent-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        run = root / "cv-macos-installed-991-1"
        run.mkdir(mode=0o700)
        self.channel = Channel(run, profiles=root)
        self.channel.directory.mkdir(mode=0o700)

    def test_denies_wrong_pid_wrong_claimed_app_and_wrong_executable(self):
        channel = self.channel
        with subprocess.Popen(["/bin/sleep", "30"], start_new_session=True) as process:
            try:
                channel.claim(process.pid)
                with self.assertRaisesRegex(ValueError, "outside the active workflow claim"):
                    channel.authorize(process.pid + 1)
                claim_file = channel.directory / "claim.json"
                claim = json.loads(claim_file.read_text())
                claim_file.write_text(json.dumps({**claim, "app": str(channel.app.with_name("Other.app"))}))
                with self.assertRaisesRegex(ValueError, "outside the active workflow claim"):
                    channel.authorize(process.pid)
                channel.claim(process.pid)
                channel.profile.mkdir(mode=0o700)
                (channel.app / EXECUTABLE).parent.mkdir(parents=True)
                (channel.app / EXECUTABLE).touch()
                channel.staged_app.mkdir(parents=True)
                with self.assertRaisesRegex(ValueError, "outside the exact packaged app"):
                    channel.authorize(process.pid)
            finally:
                process.terminate()

    def test_broker_timeout_and_partial_message_deadline(self):
        start = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "broker unavailable"):
            self.channel.request("preflight", wait=0.1)
        self.assertLess(time.monotonic() - start, 2)
        incoming, outgoing = socket.socketpair()
        with incoming, outgoing:
            incoming.settimeout(0.05)
            outgoing.sendall(b'{"operation":')
            with self.assertRaises(TimeoutError):
                receive(incoming, 512)

    def test_socket_works_with_long_path_and_is_removed_on_close(self):
        channel = self.channel
        self.assertGreater(len(str(channel.directory / "ax.sock")), 104)
        commands = (
            "from pathlib import Path; import sys; from ax_broker import Channel, serve;"
            " serve(Channel(Path(sys.argv[1]), profiles=Path(sys.argv[2])), '/usr/bin/true', lifetime=8)"
        )
        cwd = Path(__file__).resolve().parent
        with subprocess.Popen([sys.executable, "-B", "-c", commands, str(channel.run), str(channel.profile.parent)],
                              cwd=cwd, stdout=subprocess.PIPE, text=True) as process:
            try:
                self.assertEqual(channel.request("preflight", wait=3), "")
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    channel.request("press", pid=1)
                channel.finish()
                self.assertEqual(process.wait(timeout=3), 0)
                self.assertFalse((channel.directory / "ax.sock").exists())
            finally:
                if process.poll() is None:
                    process.terminate()


def png_chunk(kind, content):
    return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))


def encoded_png(width, height, color=2, marker=0, encoded=None):
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color]
    header = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    if encoded is None:
        raster = (b"\x00" + bytes([marker]) * width * channels) * height
        encoded = zlib.compress(raster)
    mid = len(encoded) // 2
    return (PNG_SIGNATURE + png_chunk(b"IHDR", header) + png_chunk(b"IDAT", encoded[:mid]) +
            png_chunk(b"IDAT", encoded[mid:]) + png_chunk(b"IEND", b""))


class DiagnosticTransport(unittest.TestCase):
    def test_valid_pngs_include_grayscale_and_alpha_masks(self):
        for color in (0, 2, 4, 6):
            with self.subTest(color=color):
                self.assertEqual(png_dimensions(encoded_png(3, 4, color)), [3, 4])

    def test_rejects_bad_crc_truncation_and_wrong_scanline_length(self):
        png = encoded_png(3, 4)
        damaged = png[:-1] + bytes([png[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "CRC"):
            png_dimensions(damaged)
        with self.assertRaisesRegex(ValueError, "truncated|Truncated"):
            png_dimensions(png[:-3])
        complete = zlib.compress(b"\x00" * 40)
        for invalid in (complete[:-1], complete + complete, zlib.compress(b"\x00" * 39),
                        zlib.compress(b"\x00" * 41)):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "scanlines"):
                    png_dimensions(encoded_png(3, 4, encoded=invalid))

    def test_local_http_rejects_redirects_including_same_origin(self):
        observed = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                observed.append(self.path)
                self.send_response(302 if self.path == "/api/v1/redirect" else 200)
                if self.path == "/api/v1/redirect":
                    self.send_header("Location", "/api/v1/next")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            origin = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with open_local(origin, "/api/v1/health") as response:
                    self.assertEqual(response.read(), b"{}")
                with self.assertRaises(HTTPError) as caught:
                    open_local(origin, "/api/v1/redirect")
                self.assertEqual(caught.exception.code, 302)
                caught.exception.close()
                self.assertEqual(observed, ["/api/v1/health", "/api/v1/redirect"])
                for bad in (origin + "@other.test", origin + "/extra", origin.replace("127.0.0.1", "localhost")):
                    with self.assertRaisesRegex(ValueError, "exact IPv4 loopback origin"):
                        open_local(bad, "/api/v1/health")
                with self.assertRaisesRegex(ValueError, "local SceneWorks API route"):
                    open_local(origin, "/api/v1/../extra")
            finally:
                server.shutdown()
                thread.join(timeout=2)


class ScoreProbe(unittest.TestCase):
    def test_diagnostic_records_both_scores_even_on_parity_failure(self):
        self.rehearse(bad_digest=False)

    def test_diagnostic_rejects_an_unexpected_source_and_retains_the_raw_result(self):
        self.rehearse(bad_digest=True)

    def rehearse(self, bad_digest):
        project_name, worker, detector = "fixture-project", "cpu-workers", "frozen-detector"
        project = f"/api/v1/projects/{project_name}/ai-analysis/jobs"
        names = ("original", "upscaled")
        kinds = {"original": ("base", "residual", "spectrum", "ela"),
                 "upscaled": ("base", "residual", "spectrum")}
        dimensions = {"original": [1024, 512], "upscaled": [512, 512]}
        score = {"original": 99.1534, "upscaled": 90.273}
        expected = {"original": 99.1532, "upscaled": 90.268}
        band = {"original": "strong", "upscaled": "inconclusive"}
        digest = {"original": "a" * 64, "upscaled": "b" * 64}
        spec = {"detectorVersion": detector, "models": []}
        for key in names:
            spec[key] = {"sha256": digest[key], "expectedScore": expected[key], "scoreTolerance": 0.001,
                         "interpretation": band[key], "regionalExpected": False, "diagnosticSize": dimensions[key]}
        order = []
        with tempfile.TemporaryDirectory() as scratch, closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE jobs(id,status,requested_gpu,assigned_gpu,worker_id,result_json,payload_json,type,project_id)")
            evidence = Path(scratch)

            def request(route, body=None, headers=None, png=False, expected_status=None):
                if png:
                    _, key, _, kind = route.rsplit("/", 3)
                    assert kind in kinds[key]
                    color = 2 if kind == "base" else 6 if kind == "residual" else 0
                    return encoded_png(*dimensions[key], color, marker=names.index(key))
                self.assertTrue(route.startswith(project + "?requestId="))
                self.assertEqual(expected_status, 201)
                self.assertEqual(body.count(b"Content-Disposition"), 1)
                self.assertIn(b'name="assetId"', body)
                self.assertTrue(headers["Content-Type"].startswith("multipart/form-data; boundary="))
                key = names[len(order)]
                self.assertIn(f"\r\n\r\nasset-{key}\r\n".encode(), body)
                order.append(key)
                result = {"score": score[key], "interpretation": band[key], "detectorVersion": detector,
                          "diagnostics": {kind: f"{project}/{key}/diagnostics/{kind}" for kind in kinds[key]}}
                raw_sha = "bad" if bad_digest else digest[key]
                db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
                           (key, "completed", "cpu", "cpu", worker, json.dumps(result),
                            json.dumps({"analysisOriginalSha256": raw_sha}), "image_ai_analysis", project_name))
                return {"id": key, "type": "image_ai_analysis"}

            args = (request, lambda check, *_: check(), db, evidence, project_name,
                    {key: {"id": f"asset-{key}"} for key in names}, spec, worker)
            if bad_digest:
                with self.assertRaises(AssertionError):
                    score_probe(*args)
                raw = json.loads((evidence / "score-probe-original.json").read_text())
                self.assertEqual(raw["sourceSha256"], "bad")
                self.assertEqual(raw["rawResult"]["score"], score["original"])
                self.assertFalse((evidence / "macos-score-probe.json").exists())
                return
            score_probe(*args)
            report = json.loads((evidence / "macos-score-probe.json").read_text())
            self.assertEqual(order, list(names))
            self.assertFalse(report["uiAcceptance"])
            self.assertFalse(report["allFixtureParity"])
            self.assertTrue(report["runs"]["original"]["scoreParity"]["passed"])
            self.assertAlmostEqual(report["runs"]["upscaled"]["scoreParity"]["signedDelta"], 0.005)
            self.assertTrue(report["diagnosticDifferences"]["base"]["sha256Differs"])
            self.assertTrue((evidence / "score-probe-diagnostics/original/ela.png").is_file())
            self.assertFalse((evidence / "score-probe-diagnostics/upscaled/ela.png").exists())
            self.assertFalse((evidence / "image-analysis.json").exists())


class MissingDetector(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.hf = self.root / "hf"
        self.relative = Path("hub/models--fixture--detector/snapshots/revision/model.onnx")
        self.checkpoint = self.hf / self.relative
        self.checkpoint.parent.mkdir(parents=True)
        self.original = b"exact test checkpoint bytes"
        self.checkpoint.write_bytes(self.original)
        self.model = {"repo": "fixture/detector", "path": f"cache/huggingface/{self.relative}",
                      "sha256": hashlib.sha256(self.original).hexdigest()}
        self.detail = f"{INSTALL_GUIDANCE} fixture/detector/model.onnx: file missing"
        self.tree = ("AXGroup | Analyze for AI\n  AXButton | Close\n  AXAlert\n"
                     f"    AXStaticText | Analysis failed\n    AXStaticText | {self.detail}\n"
                     "  AXButton | Try again\n")
        self.post = {"event": "api_request_duration", "method": "POST", "route": ANALYSIS_ROUTE, "status": 409}

    @staticmethod
    def record(*records):
        return b"".join(json.dumps(event).encode() + b"\n" for event in records)

    def test_withheld_checkpoint_is_restored_on_timeout(self):
        def wait_for_operator():
            with missing_checkpoint(self.hf, self.model):
                self.assertFalse(self.checkpoint.exists())
                raise TimeoutError("operator mock timeout")
        self.assertRaises(TimeoutError, wait_for_operator)
        self.assertEqual(self.checkpoint.read_bytes(), self.original)
        self.assertEqual(list(self.hf.glob(".withheld-detector-*")), [])

    def test_excludes_old_requests_and_refuses_ambiguous_status(self):
        prior = self.record({**self.post, "status": 201})
        log = io.BytesIO(prior + self.record(self.post, self.post))
        with self.assertRaisesRegex(AssertionError, "one rejected"):
            read_analysis_conflict(log, len(prior), self.detail)
        log = io.BytesIO(prior + self.record({**self.post, "status": 401}))
        with self.assertRaisesRegex(AssertionError, "one rejected"):
            read_analysis_conflict(log, len(prior), self.detail)

    def test_records_visible_failure_and_the_single_ui_409_without_an_extra_job(self):
        log = self.root / "api.log"
        log.write_bytes(self.record({**self.post, "status": 201}))
        jobs = lambda: [{"id": "prior-ui-job", "status": "completed"}]
        point = {"checkpoint": "5-source"}

        def ready(observed):
            self.assertFalse(self.checkpoint.exists())
            self.assertEqual(observed, point)
            error = {"event": "api_error", "status": 409, "detail": self.detail}
            with log.open("ab") as stream:
                stream.write(self.record(error, self.post))

        result = observe_missing_detector(self.hf, self.model, log, jobs, lambda: self.tree,
                                          lambda check, *_: check(), self.root, point, ready)
        self.assertEqual(self.checkpoint.read_bytes(), self.original)
        self.assertEqual(result["api"]["request"], self.post)
        self.assertEqual(result["api"]["matchingError"]["detail"], self.detail)
        self.assertEqual(result["api"]["expectedResponseCode"], "model_artifact_incomplete")
        self.assertEqual(result["analysisJobsBefore"], result["analysisJobsAfter"])
        self.assertFalse(result["ui"]["scoreVisible"])
        self.assertEqual(json.loads((self.root / "missing-detector.json").read_text()), result)

    def test_unexpected_enqueue_fails_and_still_restores_the_model(self):
        log = self.root / "api.log"
        log.touch()
        rows = []

        def ready(_):
            self.assertFalse(self.checkpoint.exists())
            rows.append({"id": "unexpected", "status": "queued"})

        with self.assertRaisesRegex(AssertionError, "enqueued"):
            observe_missing_detector(self.hf, self.model, log, lambda: rows, lambda: self.tree,
                                     lambda check, *_: check(), self.root, {"checkpoint": "5-source"}, ready)
        self.assertEqual(self.checkpoint.read_bytes(), self.original)
        self.assertFalse((self.root / "missing-detector.json").exists())

    def test_refuses_a_score_or_generic_failure_in_the_dialog(self):
        repo_and_file = "fixture/detector/model.onnx"
        with self.assertRaises(AssertionError):
            missing_detector_detail(self.tree + "  AXStaticText | AI evidence score\n", repo_and_file)
        with self.assertRaisesRegex(AssertionError, "missing detector"):
            missing_detector_detail(self.tree.replace(self.detail, "Could not open image"), repo_and_file)


if __name__ == "__main__":
    unittest.main()
