import copy
import json
from pathlib import Path
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
