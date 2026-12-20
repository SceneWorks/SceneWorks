"""clone_hub.py copies only the pinned snapshots, their blobs and refs, as files of its own."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clone_hub  # noqa: E402

PINNED, OTHER = "1" * 40, "2" * 40


class CloneHub(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.repo = self.root / "hub" / "models--org--name"
        blobs = self.repo / "blobs"
        blobs.mkdir(parents=True)
        for name, data in {"aaa": b"config", "bbb": b"weights", "ddd": b"other revision", "eee.incomplete": b"half"}.items():
            (blobs / name).write_bytes(data)
        (self.repo / "refs").mkdir()
        (self.repo / "refs" / "main").write_text(PINNED)
        pinned = self.repo / "snapshots" / PINNED
        (pinned / "sub").mkdir(parents=True)
        os.symlink("../../blobs/aaa", pinned / "config.json")
        os.symlink("../../../blobs/bbb", pinned / "sub" / "model.safetensors")
        os.symlink("../../blobs/aaa", pinned / "config-copy.json")
        os.symlink("../../blobs/eee.incomplete", pinned / "partial.incomplete")
        other = self.repo / "snapshots" / OTHER
        other.mkdir()
        os.symlink("../../blobs/ddd", other / "other.bin")
        self.dest = self.root / "dest"

    def tearDown(self):
        self._tmp.cleanup()

    def files(self):
        base = self.dest / self.repo.name
        return sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())

    def test_copies_only_the_pinned_snapshot_its_blobs_and_refs(self):
        self.assertEqual(clone_hub.main([str(self.dest), f"{self.repo}@{PINNED}"]), 0)
        self.assertEqual(self.files(), [
            "blobs/aaa", "blobs/bbb", "refs/main",
            f"snapshots/{PINNED}/config-copy.json", f"snapshots/{PINNED}/config.json",
            f"snapshots/{PINNED}/sub/model.safetensors",
        ])
        base = self.dest / self.repo.name
        for rel, blob in [(f"snapshots/{PINNED}/config.json", "aaa"), (f"snapshots/{PINNED}/sub/model.safetensors", "bbb")]:
            made, shared = os.stat(base / rel), os.stat(self.repo / "blobs" / blob)
            self.assertFalse((base / rel).is_symlink())
            self.assertNotEqual((made.st_dev, made.st_ino), (shared.st_dev, shared.st_ino))
            self.assertEqual((base / rel).read_bytes(), (self.repo / "blobs" / blob).read_bytes())
        # A blob reached twice is one copy, hard-linked inside the destination only.
        self.assertEqual(os.stat(base / "blobs" / "aaa").st_ino, os.stat(base / "snapshots" / PINNED / "config.json").st_ino)
        self.assertEqual(os.stat(self.repo / "blobs" / "aaa").st_nlink, 1)

    def test_a_missing_pinned_snapshot_or_unpinned_argument_fails(self):
        with self.assertRaisesRegex(SystemExit, "no pinned snapshot"):
            clone_hub.main([str(self.dest), f"{self.repo}@{'3' * 40}"])
        with self.assertRaisesRegex(SystemExit, "name the pinned revision"):
            clone_hub.main([str(self.dest), str(self.repo)])
        with self.assertRaisesRegex(SystemExit, "exact 40-character revision"):
            clone_hub.main([str(self.dest), f"{self.repo}@main"])
        self.assertFalse(self.dest.exists())

    def test_too_little_free_space_fails_before_copying(self):
        needed = len(b"config") + len(b"weights") + len(PINNED)
        free = needed + clone_hub.MARGIN_BYTES - 1
        usage = type("Usage", (), {"free": free})
        with patch.object(clone_hub.shutil, "disk_usage", return_value=usage):
            with self.assertRaisesRegex(SystemExit, "not enough free space"):
                clone_hub.main([str(self.dest), f"{self.repo}@{PINNED}"])
        self.assertEqual(list(self.dest.iterdir()), [])
        usage.free = needed + clone_hub.MARGIN_BYTES
        with patch.object(clone_hub.shutil, "disk_usage", return_value=usage):
            self.assertEqual(clone_hub.main([str(self.dest), f"{self.repo}@{PINNED}"]), 0)


if __name__ == "__main__":
    unittest.main()
