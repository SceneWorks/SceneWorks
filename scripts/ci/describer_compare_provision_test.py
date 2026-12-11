"""Offline checks of describer_compare_provision.py (SW-F394): no network, no model."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import describer_compare_provision as provision  # noqa: E402

SPECS = json.loads(provision.SPECS.read_text(encoding="utf-8"))


class RowsTest(unittest.TestCase):
    def test_each_tier_and_platform_names_both_describers_and_their_drafts(self):
        for tier in provision.TIERS:
            for platform in ("macos", "windows"):
                rows = provision.rows_for(SPECS, tier, platform)
                labels = [label for _, label, _ in rows]
                for entry in provision.ENTRIES:
                    self.assertIn(f"{entry} {tier}", labels)
                    self.assertTrue(any(label.startswith(f"{entry} block draft") for label in labels))
                repos = {row["repo"] for _, _, row in rows}
                self.assertIn("SceneWorks/qwen4-35b-a3b-dflash2-domain", repos)
                if tier != "bf16":
                    suffix = "mlx" if platform == "macos" else "candle"
                    self.assertIn(f"SceneWorks/qwen4-35b-a3b-heretic-{suffix}", repos)

    def test_the_qwen4_tiers_are_the_published_revisions(self):
        revisions = {(row["repo"], row["revision"]) for _, _, row in provision.rows_for(SPECS, "q8", "macos")}
        revisions |= {(row["repo"], row["revision"]) for _, _, row in provision.rows_for(SPECS, "q8", "windows")}
        self.assertIn(("SceneWorks/qwen4-35b-a3b-heretic-mlx", "ab4cede2ea28e899e0f369c916dbda8ebebee290"), revisions)
        self.assertIn(("SceneWorks/qwen4-35b-a3b-heretic-candle", "9a1d3dffbce02341d25fde2cd36f4ce930945864"), revisions)

    def test_gemma4_suite_covers_all_models_optional_drafts_and_google_original_at_bf16(self):
        for tier in provision.TIERS:
            for platform in ("macos", "windows"):
                rows = provision.rows_for(SPECS, tier, platform, suite="gemma4")
                labels = [label for _, label, _ in rows]
                repos = {row["repo"] for _, _, row in rows}
                suffix = "mlx" if platform == "macos" else "candle"
                for entry in provision.GEMMA4_ENTRIES:
                    self.assertIn(f"{entry} {tier}", labels)
                # 31B ships Google's assistant co-requisite; 26B-A4B intentionally ships no draft.
                self.assertIn("google/gemma-4-31B-it-assistant", repos)
                self.assertIn(f"SceneWorks/gemma-4-31b-it-abliterated-v2-{suffix}", repos)
                self.assertIn(f"SceneWorks/gemma-4-26b-a4b-it-abliterated-{suffix}", repos)
                self.assertFalse(any(label.startswith("vision_describe_gemma4_26b_a4b block draft") for label in labels))
                self.assertIn("SceneWorks/qwen4-35b-a3b-dflash2-domain", repos)
                google_rows = [row for entry, _, row in rows if entry == provision.GOOGLE_GEMMA4_31B_ENTRY]
                if tier == "bf16":
                    self.assertEqual(len(google_rows), 1)
                    self.assertEqual(google_rows[0]["repo"], "google/gemma-4-31B-it")
                    self.assertEqual(google_rows[0]["revision"], "842da3794eaa0b77d5f08bae87a17459d91ff475")
                    self.assertEqual(google_rows[0]["files"], [
                        "config.json",
                        "chat_template.jinja",
                        "generation_config.json",
                        "processor_config.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "model.safetensors.index.json",
                        "model-*.safetensors",
                    ])
                else:
                    self.assertEqual(google_rows, [])

    def test_unknown_suite_is_refused(self):
        with self.assertRaises(RuntimeError):
            provision.rows_for(SPECS, "q4", "macos", suite="unknown")


class FilesTest(unittest.TestCase):
    ROW = {"repo": "a/b", "revision": "r", "files": ["q4/config.json", "q4/model-*.safetensors"],
           "footprint": {"diskSizeBytes": 30}}

    def test_selected_files_must_total_the_catalog_size(self):
        listing = [("q4/config.json", 10), ("q4/model-1.safetensors", 20), ("q8/config.json", 99)]
        self.assertEqual(provision.expected_files(self.ROW, listing),
                         {"q4/config.json": 10, "q4/model-1.safetensors": 20})
        with self.assertRaises(RuntimeError):
            provision.expected_files(self.ROW, listing[:1] + [("q4/model-1.safetensors", 21)])
        with self.assertRaises(RuntimeError):
            provision.expected_files(self.ROW, listing[:1])

    def test_a_file_of_the_wrong_size_is_missing(self):
        with tempfile.TemporaryDirectory() as hub:
            snapshot = provision.snapshot_dir(Path(hub), self.ROW)
            (snapshot / "q4").mkdir(parents=True)
            (snapshot / "q4" / "config.json").write_bytes(b"x" * 10)
            (snapshot / "q4" / "model-1.safetensors").write_bytes(b"x" * 19)
            files = {"q4/config.json": 10, "q4/model-1.safetensors": 20}
            self.assertEqual(provision.mismatched(snapshot, files), ["q4/model-1.safetensors"])


if __name__ == "__main__":
    unittest.main()
