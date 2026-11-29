#!/usr/bin/env python3
"""Stage the pinned native ONNX Runtime from a checksum-verified upstream wheel.

Usage: python stage-onnxruntime.py <rust-host-triple> <resource-directory>
       python stage-onnxruntime.py --verify-bundle <macOS-app-path>
Only the native libraries and notices enter the desktop bundle. Python is a
build-time ZIP reader. CPU scoring works offline on every desktop target.
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

# The `ort` crate requests ONNX Runtime API 26 (its `api-26` feature, pinned in the
# workspace Cargo.toml), so the dylib staged here must be >= 1.26; 1.26.0 is also the
# version validated in the sc-3487 spike. The floor comes from that api-N FEATURE, not
# from ort's rc version — rc.13's DEFAULTS ask for API 27, which no runtime we ship
# satisfies, and `ort` reports that only at dlopen time as `BadVersion`. Bump in
# lockstep with the crate and the two Rust provisioners; the pairing is a COMPILE-time
# assertion beside `PROVISIONED_ONNXRUNTIME_MINOR` in
# crates/sceneworks-worker/src/pose_jobs.rs.
ONNXRUNTIME_VERSION = "1.26.0"

# Only native libraries enter the bundle. One checksum-verified carrier per
# target suffices, independently of the build interpreter's CPython ABI.
WHEELS = {
    "aarch64-apple-darwin": {
        "url": (
            "https://files.pythonhosted.org/packages/40/89/"
            "17546c1c20f6bfc3ae41c22152378a26edfea918af3129e2139dcd7c99f3/"
            "onnxruntime-1.26.0-cp314-cp314-macosx_14_0_arm64.whl"
        ),
        "sha256": "33a791f31432a3af1a96db5e54818b37aba5e5eefc2e6af5794c10a9118a9993",
    },
    "x86_64-pc-windows-msvc": {
        "url": (
            "https://files.pythonhosted.org/packages/9c/21/"
            "9f041de20787cd85498bd48e0ec4d098bf2a6c486e25b24b8dae1bf492b2/"
            "onnxruntime-1.26.0-cp311-cp311-win_amd64.whl"
        ),
        "sha256": "e6456718125fd777c673f3b78d4a9ab58d6adea641e9afae85ee6444f0e0e9a9",
    },
    "x86_64-unknown-linux-gnu": {
        "url": (
            "https://files.pythonhosted.org/packages/b6/3f/"
            "8de630f595daf6ce884d4dd95afd2a60e70ec6572e52bfee3aa2229befab/"
            "onnxruntime-1.26.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
        ),
        "sha256": "11a8df4dcfe9ad5ff0bd71a7571dbed019fabc7594676c89fe8b86ea029c246f",
    },
}


def stage(triple: str, dest: Path) -> Path:
    if triple == "aarch64-apple-darwin":
        libraries = {f"libonnxruntime.{ONNXRUNTIME_VERSION}.dylib": "libonnxruntime.dylib"}
    elif triple == "x86_64-pc-windows-msvc":
        libraries = {name: name for name in ("onnxruntime.dll", "onnxruntime_providers_shared.dll")}
    elif triple == "x86_64-unknown-linux-gnu":
        libraries = {
            f"libonnxruntime.so.{ONNXRUNTIME_VERSION}": "libonnxruntime.so",
            "libonnxruntime_providers_shared.so": "libonnxruntime_providers_shared.so",
        }
    else:
        raise ValueError(f"no pinned desktop ONNX Runtime for {triple}")

    wheel = WHEELS[triple]
    with urllib.request.urlopen(wheel["url"], timeout=120) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != wheel["sha256"]:
        raise ValueError(f"sha256 mismatch for {wheel['url']}: got {digest}, expected {wheel['sha256']}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name, installed_name in libraries.items():
            output = dest / installed_name
            output.write_bytes(archive.read(f"onnxruntime/capi/{name}"))
            output.chmod(0o755)
        (dest / "ThirdPartyNotices.txt").write_bytes(archive.read("onnxruntime/ThirdPartyNotices.txt"))
    # stage-test-sidecars and previous desktop releases wrote this placeholder.
    (dest / "README.txt").unlink(missing_ok=True)
    return dest / next(iter(libraries.values()))


def stage_windows_crt(dest: Path) -> None:
    # The upstream CPU DLL imports these redistributables. Place the signed
    # x64 CRT files alongside the installed EXEs (tauri.windows.conf.json).
    configured = os.environ.get("VCToolsRedistDir")
    candidates = list(Path(configured).glob("x64/Microsoft.VC*.CRT/msvcp140.dll")) if configured else []
    if not candidates:
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        matches = subprocess.check_output([
            str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-find", r"VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT\msvcp140.dll", "-utf8",
        ], encoding="utf-8")
        candidates = [Path(entry) for entry in matches.splitlines() if entry.strip()]

    def tool_version(path: Path) -> tuple[int, ...]:
        version = path.parents[2].name.split(".")
        return tuple(int(part) for part in version) if all(part.isdigit() for part in version) else ()

    if not candidates:
        raise ValueError("cannot locate the x64 Microsoft Visual C++ redistributables in Visual Studio")
    source = max(candidates, key=tool_version).parent
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copyfile(source / name, dest / name)


def verify_library(path: Path) -> None:
    # Read the actual staged library's OrtApiBase and API table, without
    # creating a session or running a model. The packager targets its own host.
    class OrtApiBase(ctypes.Structure):
        _fields_ = [
            ("get_api", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint32)),
            ("get_version", ctypes.CFUNCTYPE(ctypes.c_char_p)),
        ]

    library = ctypes.CDLL(str(path.resolve()))
    library.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)
    base = library.OrtGetApiBase().contents
    if base.get_version().decode() != ONNXRUNTIME_VERSION or not base.get_api(26):
        raise ValueError(f"{path} does not provide ONNX Runtime {ONNXRUNTIME_VERSION} API 26")


def verify_bundle(app: Path) -> dict[str, str]:
    """Verify the macOS resource and return its bundle-relative receipt."""
    resource = Path("Contents/Resources/onnxruntime/libonnxruntime.dylib")
    app = app.resolve(strict=True)
    dylib = (app / resource).resolve(strict=True)
    if not dylib.is_file() or not dylib.is_relative_to(app):
        raise ValueError("Bundled ONNX Runtime must resolve to a file inside the app")
    verify_library(dylib)
    with dylib.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": resource.as_posix(), "version": ONNXRUNTIME_VERSION, "sha256": digest}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify-bundle":
        print(json.dumps(verify_bundle(Path(sys.argv[2]))))
        sys.exit(0)

    triple, resource_dir = sys.argv[1:]
    library = stage(triple, Path(resource_dir))
    if triple == "x86_64-pc-windows-msvc":
        crt = Path(resource_dir).parent / "binaries/msvc-runtime"
        stage_windows_crt(crt)
        with os.add_dll_directory(str(crt.resolve())):
            verify_library(library)
    else:
        verify_library(library)
    print(f"staged {library} (ONNX Runtime {ONNXRUNTIME_VERSION}, {triple})")
