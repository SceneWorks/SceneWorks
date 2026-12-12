import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import fixtures


class FixtureTest(unittest.TestCase):
    def test_native_jpeg_reference(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "original.jpg"
            fixtures.jpeg_fixture(fixtures.repo_images()["sceneworks-sdxl-endpoints"][0], path)
            with Image.open(path) as src:
                self.assertEqual(src.size, (4608, 2304))
                self.assertEqual(src.getexif()[274], 6)
            self.assertEqual(hashlib.sha256(fixtures.rgb(path).tobytes()).hexdigest(), fixtures.JPEG_NATIVE_RGB)

    def test_parity_uses_identical_original_samples_in_every_band(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "source").mkdir()
            output = root / "out"
            output.mkdir()
            lookup, originals = {}, []
            for index, (label, score) in enumerate((("low", 10), ("inconclusive", 85), ("strong", 99.9))):
                path = root / "source" / f"{label}.png"
                Image.new("RGB", (3, 5), (index, 128, 255)).save(path)
                lookup[label] = {"id": label, "path": str(path.relative_to(root)), "sha256": fixtures.sha256(path),
                                 "source": {"uri": "https://example.test/" + path.name,
                                            "transport": "https", "rights": "CC0"}}
                originals.append({"id": label, "score": score, "sha256": fixtures.sha256(path)})
            def materialized(entry, work, manifest_root):
                return entry
            with patch.object(fixtures, "materialize_image", materialized):
                fixtures.parity_cases(output, root, lookup, originals, {"frozenSha256": "abc"})
            cases = fixtures.read_json(output / "parity.json")["cases"]
            self.assertEqual([r["interpretation"] for r in cases], ["low", "inconclusive", "strong"])
            for case in cases:
                expected = (root / lookup[case["id"]]["path"])
                self.assertEqual(case["png_sha256"], fixtures.sha256(output / case["png"]))
                self.assertEqual((case["width"], case["height"]), (3, 5))
                self.assertEqual(case["rgb_sha256"], hashlib.sha256(fixtures.rgb(expected).tobytes()).hexdigest())
                self.assertEqual(fixtures.rgb(output / case["png"]).tobytes(), fixtures.rgb(expected).tobytes())

    def test_recompute_independent_counts_and_reject_missing_pass(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            rows = [{"id": c, "category": c, "split": "test", "sha256": hashlib.sha256(c.encode()).hexdigest()}
                    for c in (*fixtures.HUMAN, "generated")]
            def encoded(document):
                return json.dumps(document).encode()
            def digest(document):
                return hashlib.sha256(encoded(document)).hexdigest()
            manifest = {"images": rows}
            path = root / "manifest.json"
            path.write_bytes(encoded(manifest))
            models = {name: {"asset": fixtures.ASSETS[name]["model.onnx"][0],
                             "revision": fixtures.CANDIDATES[name]["revision"],
                             "sha256": fixtures.ASSETS[name]["model.onnx"][1]} for name in fixtures.NAMES}
            selected = {"bands": fixtures.BANDS, "frontier_weight": fixtures.WEIGHT}
            frozen = {"models": models, "confirmation_manifest_sha256": digest(manifest),
                      "profile": fixtures.PROFILE, "selected": selected}
            predictions = []
            categories = {}
            for row in rows:
                positive = row["category"] == "generated"
                components = {name: 99.99 if positive else 10 for name in fixtures.NAMES}
                predictions.append({**row, "view": "original", "components": components,
                                    "score": fixtures.blend(components, fixtures.WEIGHT)})
                categories[row["category"]] = {"strong": {"total": 1, "count": int(positive)}}
            source = {"sourceSha": "test", "runId": "12", "attempt": "1"}
            (root/"source.json").write_bytes(encoded(source))
            report = {"launch_target_status":"met", "providers":["CPUExecutionProvider"], "profile":fixtures.PROFILE,
                      "source_sha":"test", "frozen_sha256":digest(frozen), "corpus_sha256":digest(rows),
                      "selected":selected, "results":{"mixture":{"original":{
                          "meets_point_targets":True,"categories":categories}}}}
            contents = {"global-report.json":report, "frozen-mixture.json":frozen, "corpus.json":rows,
                        "corpus-provenance.json":{"corpus_sha256":digest(rows),"manifest_sha256":digest(manifest)},
                        "dispatch.json":{"profile":fixtures.PROFILE, "source_sha":"test","run_id":"12",
                                         "run_attempt":"1","candidates":"mixture","execution":"cpu"},
                        "mixture-test.json":{"predictions":predictions}}
            def archive():
                with ZipFile(root/"e4.zip", "w") as out:
                    for name, doc in contents.items():
                        out.writestr("image-analysis-report/"+name, encoded(doc))
            with patch.object(fixtures, "MANIFEST", path):
                archive()
                self.assertEqual(len(fixtures.read_gate(root)[3]), 6)
                categories["generated"]["strong"]["count"] = 0
                archive()
                with self.assertRaisesRegex(ValueError, "target missed"):
                    fixtures.read_gate(root)
                report["launch_target_status"] = "missed"
                archive()
                with self.assertRaisesRegex(ValueError, "Independent E4 pass"):
                    fixtures.read_gate(root)


if __name__ == "__main__":
    unittest.main()
