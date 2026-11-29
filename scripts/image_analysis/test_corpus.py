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
        path = Path(__file__).with_name("corpus-qualification.json")
        cls.qualification = json.loads(path.read_text(encoding="utf-8"))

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


if __name__ == "__main__":
    unittest.main()
