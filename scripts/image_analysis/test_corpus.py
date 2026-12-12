import copy
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch
from urllib.error import HTTPError

import corpus


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = json.loads(corpus.PILOT.read_text(encoding="utf-8"))
        cls.qualification = json.loads(corpus.QUALIFICATION.read_text(encoding="utf-8"))

    def test_checked_in_manifests_validate(self):
        corpus.validate(self.pilot, False)
        corpus.validate(self.qualification, True)
        corpus.validate_pilot_separation(self.qualification, self.pilot)
        with self.assertRaisesRegex(ValueError, "qualification source manifest"):
            corpus.validate(self.pilot, True)

    def test_held_out_family_cannot_appear_in_calibration(self):
        manifest = copy.deepcopy(self.qualification)
        test_family = next(row["family"] for row in manifest["images"]
                           if row["category"] == "generated" and row["split"] == "test")
        example = next(row for row in manifest["images"]
                       if row["category"] == "generated" and row["split"] == "calibration")
        example["family"] = test_family
        with self.assertRaisesRegex(ValueError, "family crosses calibration and test"):
            corpus.validate(manifest, True)

    def test_test_split_rejects_pilot_group_and_source_bytes(self):
        pilot_source = next(row for row in self.pilot["images"] if row["category"] == "camera")
        for overlap in ("group", "sha256"):
            with self.subTest(overlap=overlap):
                manifest = copy.deepcopy(self.qualification)
                example = next(row for row in manifest["images"]
                               if row["category"] == "camera" and row["split"] == "test")
                example[overlap] = pilot_source[overlap]
                with self.assertRaisesRegex(ValueError, "overlaps the pilot"):
                    corpus.validate_pilot_separation(manifest, self.pilot)

    def test_confirmation_manifest_has_only_new_held_out_sources(self):
        path = Path(__file__).with_name("corpus-confirmation.json")
        confirmation = json.loads(path.read_text(encoding="utf-8"))
        corpus.validate(confirmation, True)
        prior = (self.pilot, self.qualification)
        corpus.validate_confirmation_separation(confirmation, prior)
        existing = next(row for row in self.qualification["images"] if row["category"] == "generated")
        candidate = next(row for row in confirmation["images"] if row["category"] == "generated")
        for field in ("id", "group", "sha256", "family"):
            with self.subTest(field=field):
                changed = {**confirmation, "images": [{**candidate, field: existing[field]}]}
                with self.assertRaisesRegex(ValueError, f"overlaps prior data by {field}"):
                    corpus.validate_confirmation_separation(changed, prior)
        candidate["split"] = "calibration"
        with self.assertRaisesRegex(ValueError, "invalid category, split or SHA-256"):
            corpus.validate(confirmation, True)

    def test_robust_confirmation_uses_all_prior_manifests_and_rejects_known_prompt_overlap(self):
        path = Path(__file__).with_name("corpus-robust-confirmation.json")
        confirmation = json.loads(path.read_text(encoding="utf-8"))
        previous = json.loads(corpus.CONFIRMATION.read_text(encoding="utf-8"))
        prior = (self.pilot, self.qualification, previous)
        corpus.validate(confirmation, True)
        corpus.validate_confirmation_separation(confirmation, prior)
        corpus.validate_prompt_separation(confirmation, prior)

        missing_record = copy.deepcopy(confirmation)
        _, existing_hash = missing_record["prior_prompt_sha256"].popitem()
        with self.assertRaisesRegex(ValueError, "prior prompt registry must cover all"):
            corpus.validate_prompt_separation(missing_record, prior)

        published = next(row for row in confirmation["images"] if row["source"].get("prompt_sha256"))
        published["source"]["prompt_sha256"] = existing_hash
        with self.assertRaisesRegex(ValueError, "overlapping known prompt"):
            corpus.validate_prompt_separation(confirmation, prior)

    def test_source_hash_is_checked_before_writing_output(self):
        entry = copy.deepcopy(next(row for row in self.pilot["images"] if row["category"] == "sceneworks"))
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory).resolve()
            (workdir / "images").mkdir()
            result = corpus.materialize_image(entry, workdir, workdir)
            self.assertEqual(result["sha256"], entry["sha256"])
            self.assertEqual(corpus.digest((workdir / result["path"]).read_bytes()), entry["sha256"])
            entry["id"] = "should-fail"
            entry["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "source SHA-256 mismatch"):
                corpus.materialize_image(entry, workdir, workdir)
            self.assertEqual(len(list((workdir / "images").iterdir())), 1)

    def test_forbidden_can_retry_same_source_with_server_delay(self):
        url = "https://publisher.example/archive.zip"
        for header in ("7", "Thu, 01 Jan 1970 00:01:47 GMT"):
            with self.subTest(header=header), patch.object(corpus.time, "time", return_value=100), \
                 patch.object(corpus.time, "sleep") as sleep:
                headers = Message()
                headers["Retry-After"] = header
                failure = HTTPError(url, 403, "Forbidden", headers, BytesIO())
                with patch.object(corpus, "fetch_bytes", side_effect=[failure, b"bytes"]) as fetch:
                    self.assertEqual(corpus.get_bytes(url, (10, 14)), b"bytes")
                self.assertEqual(fetch.call_args_list, [call(url, (10, 14)), call(url, (10, 14))])
                sleep.assert_called_once_with(7)

    def test_transient_fetch_raises_the_third_error_without_sleeping_again(self):
        url = "https://publisher.example/archive.zip"
        final = TimeoutError("third request")
        with patch.object(corpus.time, "sleep") as sleep, patch.object(
            corpus, "fetch_bytes", side_effect=[TimeoutError(), TimeoutError(), final],
        ) as fetch:
            with self.assertRaises(TimeoutError) as caught:
                corpus.get_bytes(url, (10, 14))
        self.assertIs(caught.exception, final)
        self.assertEqual(fetch.call_args_list, [call(url, (10, 14))] * 3)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    def test_forbidden_reports_image_and_hosts_without_retrying_or_exposing_urls(self):
        url = "https://publisher.example/image.png?token=private-value"
        redirected = "https://edge.example/blob?signature=private-signature"
        for header in (None, "invalid", "60"):
            with self.subTest(header=header), patch.object(corpus.time, "sleep") as sleep:
                headers = Message()
                if header:
                    headers["Retry-After"] = header
                failure = HTTPError(redirected, 403, "Forbidden", headers, BytesIO())
                with patch.object(corpus, "fetch_bytes", side_effect=failure) as fetch:
                    with self.assertRaises(RuntimeError) as caught:
                        corpus.download_source({"uri": url, "transport": "https"}, "image-id")
                self.assertEqual(str(caught.exception),
                                 "image-id: HTTPS source publisher.example via edge.example returned HTTP 403")
                self.assertTrue(caught.exception.__suppress_context__)
                fetch.assert_called_once_with(url, None)
                sleep.assert_not_called()

    def test_iiif_requests_hold_the_shared_lock_through_the_delay(self):
        url = corpus.artic_entries(self.qualification)[0]["source"]["uri"]

        def request(*_args):
            self.assertTrue(corpus.ARTIC_REQUEST.locked())
            return b"image"

        def delay(seconds):
            self.assertTrue(corpus.ARTIC_REQUEST.locked())
            self.assertEqual(seconds, 1)

        with patch.object(corpus, "request_bytes", side_effect=request) as download, \
             patch.object(corpus.time, "sleep", side_effect=delay) as sleep:
            self.assertEqual(corpus.fetch_bytes(url, None), b"image")
            download.assert_called_once_with(url, None)
            sleep.assert_called_once_with(1)
        self.assertFalse(corpus.ARTIC_REQUEST.locked())

    def test_artic_subset_accepts_only_the_pinned_cc0_843_route(self):
        self.assertEqual(len(corpus.artic_entries(self.qualification)), 100)
        blocked = copy.deepcopy(self.qualification)
        corpus.artic_entries(blocked)[0]["source"]["rights"] = "restricted"
        with self.assertRaisesRegex(ValueError, "pinned ArtIC CC0 843 JPEG"):
            corpus.artic_entries(blocked)

    def test_only_illustration_cache_bytes_are_staged_and_verified_offline(self):
        entry = copy.deepcopy(corpus.artic_entries(self.qualification)[0])
        data = b"\xff\xd8\xff" + b"test-image"
        entry["sha256"] = corpus.digest(data)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            cache = root / "cache"
            cache.mkdir()
            filename = f"{entry['id']}.jpg"
            (cache / filename).write_bytes(data)
            (cache / "unrelated.jpg").write_bytes(data)
            stage = root / "stage"
            with patch.object(corpus, "download_source") as download:
                corpus.stage_artic([entry], stage, cache)
                self.assertEqual([file.name for file in stage.iterdir()], [filename])
                (root / "images").mkdir()
                row = corpus.materialize_image(entry, root, root, stage)
                self.assertEqual((root / row["path"]).read_bytes(), data)
                (stage / filename).write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "source SHA-256 mismatch"):
                    corpus.materialize_image(entry, root, root, stage)
                (stage / filename).unlink()
                with self.assertRaises(FileNotFoundError):
                    corpus.materialize_image(entry, root, root, stage)
                download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
