"""Reseal an independently authenticated macOS package for installed acceptance."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile

APP = "SceneWorks.app"
ZIP = "SceneWorks-macos-arm64.zip"
IDENTITY = "Developer ID Application: Michael Trefry (R2526H7YN9)"
TEAM = "R2526H7YN9"
REQUIREMENT = (
    '=anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] exists'
    f' and certificate leaf[subject.OU] = "{TEAM}"'
)
DESKTOP = "Contents/MacOS/sceneworks-desktop"
API = "Contents/MacOS/sceneworks-api"
ORT = "Contents/Resources/onnxruntime/libonnxruntime.dylib"
FFMPEG = "Contents/Resources/ffmpeg/ffmpeg"
CODE = (API, FFMPEG, ORT, DESKTOP)
SEAL = "Contents/_CodeSignature/CodeResources"
ENTITLEMENTS = {"com.apple.security.network.client": True, "com.apple.security.network.server": True}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return digest(stream)


def codesign(*args):
    p = subprocess.run(["/usr/bin/codesign", *args], capture_output=True, timeout=30)
    require(p.returncode == 0, p.stderr.decode(errors="replace").strip())
    return p


def extract_archive(archive, dest):
    # Only regular Unix files and directories from the single bundle. Darwin
    # metadata sidecars are never passed to an extractor or used for signing.
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = info.filename.rstrip("/")
            path = PurePosixPath(name)
            require(name and path.as_posix() == name and not path.is_absolute()
                    and ".." not in path.parts and "\\" not in name
                    and path.parts[0] in (APP, "__MACOSX"), f"invalid ZIP path {name!r}")
            key = name.casefold()
            require(key not in seen, f"duplicate ZIP member {name!r}")
            seen.add(key)
            mode = info.external_attr >> 16
            require(stat.S_ISDIR(mode) if info.is_dir() else stat.S_ISREG(mode),
                    f"unsupported ZIP member {name!r}")
            if path.parts[0] == "__MACOSX":
                continue
            require(not mode & 0o7000, f"privileged ZIP mode on {name}")
            output = dest / path
            if info.is_dir():
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, output.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            output.chmod(stat.S_IMODE(mode))
    return dest / APP


def payload_sha(path):
    # Check every byte up to the signature, including every load command and
    # all link-edit data. codesign updates exactly three size fields when its
    # trailing signature changes size; validate those values before normalizing.
    with path.open("rb") as f:
        header = f.read(32)
        magic, cpu, _, _, ncmds, size, _, _ = struct.unpack("<8I", header)
        require((magic, cpu) == (0xFEEDFACF, 0x0100000C) and size <= 1024 * 1024,
                f"expected a thin arm64 Mach-O in {path.name}")
        cmds = bytearray(f.read(size))
        pos = 0
        linkedit = signature = None
        for _ in range(ncmds):
            kind, length = struct.unpack_from("<II", cmds, pos)
            require(length >= 8 and pos + length <= size, "invalid Mach-O load command")
            if kind == 0x19 and cmds[pos + 8:pos + 24].rstrip(b"\0") == b"__LINKEDIT":
                require(linkedit is None and length >= 72, "invalid __LINKEDIT")
                linkedit = pos
            if kind == 0x1D:
                require(signature is None and length == 16, "invalid LC_CODE_SIGNATURE")
                signature = pos
            pos += length
        require(pos == size and signature is not None and linkedit is not None, "invalid signed Mach-O")
        sigoff, sigsize = struct.unpack_from("<II", cmds, signature + 8)
        vm_size, off, file_size = struct.unpack_from("<QQQ", cmds, linkedit + 32)
        end = os.fstat(f.fileno()).st_size
        require(32 + size <= off <= sigoff and sigsize and sigoff + sigsize == off + file_size == end
                and vm_size == (file_size + 16383) // 16384 * 16384, "invalid signed Mach-O extent")
        struct.pack_into("<I", cmds, signature + 12, 0)
        struct.pack_into("<Q", cmds, linkedit + 32, 0)
        struct.pack_into("<Q", cmds, linkedit + 48, 0)
        h = hashlib.sha256(header + cmds)
        remaining = sigoff - f.tell()
        while remaining:
            chunk = f.read(min(remaining, 1024 * 1024))
            require(chunk, "short Mach-O")
            h.update(chunk)
            remaining -= len(chunk)
        return h.hexdigest()


def signature_info(path, signed, expected_entitlements):
    opts = ["--verify", "--strict"]
    if signed:
        opts += ["-R" + REQUIREMENT]
    codesign(*opts, path)
    output = codesign("-d", "--verbose=4", path).stderr.decode()
    fields = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    flags = re.search(r"^CodeDirectory .*?flags=(0x[0-9a-f]+)\(", output, re.M)
    require(flags and int(flags[1], 16) == (0x10000 if signed else 0x10002), "wrong runtime flags")
    require(fields["TeamIdentifier"] == (TEAM if signed else "not set"), "wrong signing team")
    if signed:
        require("Authority=" + IDENTITY in output.splitlines() and "Timestamp" in fields,
                "wrong Developer ID or missing secure timestamp")
    else:
        require(fields.get("Signature") == "adhoc", "expected an ad-hoc input")
    xml = codesign("-d", "--entitlements", "-", "--xml", path).stdout
    ents = plistlib.loads(xml) if xml else {}
    require(ents == expected_entitlements and all(value is True for value in ents.values()),
            f"unexpected entitlements on {path.name}")
    return {"cdhash": fields["CDHash"], "identifier": fields["Identifier"],
            "runtime": fields["Runtime Version"], "entitlements": ents}


def inventory(app):
    require(app.is_dir() and not app.is_symlink(), "missing or linked SceneWorks.app")
    rows = {}
    for p in (app, *sorted(app.rglob("*"))):
        s = p.lstat()
        name = p.relative_to(app).as_posix()
        require(stat.S_ISDIR(s.st_mode) or (stat.S_ISREG(s.st_mode) and s.st_nlink == 1),
                f"unexpected object {name}")
        row = {"mode": s.st_mode}
        if p.is_file():
            require(not (p / "..namedfork" / "rsrc").exists(), f"unexpected resource fork {name}")
            require(name in CODE or not s.st_mode & 0o111, f"unexpected executable {name}")
            row["sha256"] = file_sha(p)
        rows[name] = row
    require(set((*CODE, SEAL)) <= rows.keys(), "incomplete macOS package")
    return rows


def tree_sha(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compare(original, signed, archive_sha):
    codesign("--verify", "--deep", "--strict", original)
    codesign("--verify", "--deep", "--strict", "-R" + REQUIREMENT, signed)
    before, after = inventory(original), inventory(signed)
    require(before.keys() == after.keys(), "bundle member list changed")
    report = {}
    for name, old in before.items():
        new = after[name]
        require(old["mode"] == new["mode"], f"mode changed for {name}")
        if name in CODE:
            entitlements = ENTITLEMENTS if name in (API, DESKTOP) else {}
            a = signature_info(original if name == DESKTOP else original / name, False, entitlements)
            b = signature_info(signed if name == DESKTOP else signed / name, True, entitlements)
            for key in ("identifier", "runtime", "entitlements"):
                require(a[key] == b[key], f"{key} changed for {name}")
            payload = payload_sha(original / name)
            require(payload == payload_sha(signed / name), f"Mach-O payload changed for {name}")
            report[name] = {"originalSha256": old["sha256"], "signedSha256": new["sha256"],
                            "payloadSha256": payload, "originalSignature": a, "signedSignature": b}
        elif name != SEAL:
            require(old == new, f"resource changed for {name}")
    return {"schemaVersion": 1, "archiveSha256": archive_sha, "identity": IDENTITY, "teamId": TEAM,
            "originalTreeSha256": tree_sha(before), "signedTreeSha256": tree_sha(after), "code": report}


def sign(root, archive_sha):
    require(re.fullmatch(r"[0-9a-f]{64}", archive_sha), "expected independently verified ZIP SHA-256")
    destination = root / "macos-team-app"
    require(not os.path.lexists(destination), "macos-team-app already exists")
    # No runner-controlled bundle, path, executable or metadata may be passed to
    # the private-key operation. Sign only the snapshot inside our private temp.
    with tempfile.TemporaryDirectory(prefix="sceneworks-acceptance-seal-") as work:
        private = Path(work)
        archive = private / ZIP
        shutil.copyfile(root / "macos-package" / ZIP, archive)
        require(file_sha(archive) == archive_sha, "authenticated archive SHA-256 mismatch")
        original = extract_archive(archive, private / "source")
        codesign("--verify", "--deep", "--strict", original)
        source_rows = inventory(original)
        require(source_rows == inventory(root / "macos-app" / APP), "prepared app differs from archive")
        staged = private / "signed" / APP
        shutil.copytree(original, staged)
        for name in CODE:
            entitlements = ENTITLEMENTS if name in (API, DESKTOP) else {}
            signature_info(original if name == DESKTOP else original / name, False, entitlements)
        for name in CODE:
            target = staged if name == DESKTOP else staged / name
            codesign("--force", "--sign", IDENTITY, "--timestamp", "--options", "runtime",
                     "--preserve-metadata=identifier,entitlements,runtime", target)
        receipt = compare(original, staged, archive_sha)
        # Publish both the app and the completion marker in one final rename.
        # A failed copy or verification leaves the run ready for a safe retry.
        with tempfile.TemporaryDirectory(prefix=".macos-team-app-", dir=root) as staging:
            ready = Path(staging) / "ready"
            ready.mkdir(mode=0o700)
            shutil.copytree(staged, ready / APP)
            require(inventory(ready / APP) == inventory(staged), "failed to copy the signed app")
            (ready / "seal.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
            ready.rename(destination)
        return receipt


def verify(root):
    package = root / "macos-package"
    parts = (package / "SHA256SUMS").read_text().split()
    require(len(parts) == 2 and parts[1] == ZIP and re.fullmatch("[0-9a-f]{64}", parts[0]),
            "invalid prepared package checksum")
    with tempfile.TemporaryDirectory(prefix="sceneworks-acceptance-verify-") as work:
        private = Path(work)
        archive = private / ZIP
        shutil.copyfile(package / ZIP, archive)
        require(file_sha(archive) == parts[0], "prepared package checksum differs from archive")
        original = extract_archive(archive, private / "source")
        require(inventory(original) == inventory(root / "macos-app" / APP), "prepared app differs from archive")
        destination = root / "macos-team-app"
        receipt = compare(original, destination / APP, parts[0])
        require(receipt == json.loads((destination / "seal.json").read_text()), "seal receipt mismatch")
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    signer = commands.add_parser("sign")
    signer.add_argument("root", type=Path)
    signer.add_argument("--archive-sha256", required=True)
    commands.add_parser("verify").add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        receipt = sign(args.root, args.archive_sha256) if args.command == "sign" else verify(args.root)
        print(json.dumps(receipt, sort_keys=True))
    except (OSError, ValueError, KeyError, struct.error, subprocess.SubprocessError, zipfile.BadZipFile) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
