import hashlib
from pathlib import Path
import stat
import struct
import tempfile
import unittest
import zipfile

import seal


class SealTests(unittest.TestCase):
    def test_sign_rejects_wrong_archive_before_extracting_or_publishing(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            package = root / "macos-package"
            package.mkdir()
            (package / seal.ZIP).write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "archive SHA-256 mismatch"):
                seal.sign(root, hashlib.sha256(b"expected").hexdigest())
            self.assertFalse((root / "macos-team-app").exists())

    def test_archive_rejects_traversal_symlinks_and_case_collisions(self):
        regular = stat.S_IFREG | 0o644
        for members in [[("../outside", regular)], [(seal.APP + "/link", stat.S_IFLNK | 0o777)],
                        [(seal.APP + "/name", regular), (seal.APP + "/NAME", regular)]]:
            with self.subTest(members=members), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                archive = root / "app.zip"
                with zipfile.ZipFile(archive, "w") as z:
                    for name, mode in members:
                        entry = zipfile.ZipInfo(name)
                        entry.external_attr = mode << 16
                        z.writestr(entry, b"x")
                with self.assertRaises(ValueError):
                    seal.extract_archive(archive, root / "out")

    def test_macho_ignores_only_signature_and_derived_lengths(self):
        def macho(signature, header_flags=0, body=b"x" * 8):
            offset = 32 + 72 + 16
            size = len(body) + len(signature)
            header = struct.pack("<8I", 0xFEEDFACF, 0x0100000C, 0, 2, 2, 88, header_flags, 0)
            segment = struct.pack("<II16sQQQQ4I", 0x19, 72, b"__LINKEDIT", offset,
                                  (size + 16383) // 16384 * 16384, offset, size, 1, 1, 0, 0)
            sig_cmd = struct.pack("<4I", 0x1d, 16, offset + len(body), len(signature))
            return header + segment + sig_cmd + body + signature

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "macho"
            path.write_bytes(macho(b"old"))
            baseline = seal.payload_sha(path)
            path.write_bytes(macho(b"new signature" * 2048))
            self.assertEqual(seal.payload_sha(path), baseline)
            for changed in (macho(b"old", header_flags=1), macho(b"old", body=b"y" * 8)):
                path.write_bytes(changed)
                self.assertNotEqual(seal.payload_sha(path), baseline)
            path.write_bytes(macho(b"old") + b"unsigned trailing bytes")
            with self.assertRaisesRegex(ValueError, "extent"):
                seal.payload_sha(path)


if __name__ == "__main__":
    unittest.main()
