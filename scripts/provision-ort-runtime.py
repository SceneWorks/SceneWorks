#!/usr/bin/env python3
"""Stage the pinned Windows ONNX Runtime into run-owned scratch for the load-progress ORT smoke.

SW-7130 (E10): CI never reads the installed app's runtime under %APPDATA%\\SceneWorks. This
downloads the same onnxruntime-gpu wheel the CV proofs use (scripts/cv-fixture-manifest.json,
size and SHA-256 pinned, kept equal to the product provisioner by test_cv_provision), extracts its
three DLLs and exports ORT_DYLIB_PATH. Stdlib only; never imports or starts a runtime.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_provision import ROOT, acquire, extract_runtime, load_manifest


def provision(output, manifest=None, opener=None):
    manifest = load_manifest() if manifest is None else manifest
    output = Path(output).resolve()
    if ROOT == output or ROOT in output.parents:
        raise ValueError("ONNX Runtime staging must be outside the checkout")
    output.mkdir(parents=True, exist_ok=False)
    (asset,) = [item for item in manifest["runtime"]["cuda"] if item["kind"] == "ort"]
    receipt = {"status": "provisioning", "downloadBytes": 0, "assets": [], "runtime": []}
    try:
        wheel = output / "downloads" / asset["name"]
        options = {} if opener is None else {"opener": opener}
        acquire(asset, wheel, receipt, manifest["budgets"]["assetDownloadBytes"], use_cache=False, **options)
        receipt["runtime"] = extract_runtime(wheel, output / "runtime" / "ort", "ort", "cuda", manifest["budgets"]["extractedRuntimeBytes"])
        wheel.unlink()
        receipt["ortDylib"] = str(output / "runtime" / "ort" / "onnxruntime.dll")
        receipt["status"] = "passed"
        return receipt
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = str(error)
        raise
    finally:
        (output / "provisioning.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("the pinned ONNX Runtime wheel is the Windows build")
    receipt = provision(args.output)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        env.write(f"ORT_DYLIB_PATH={receipt['ortDylib']}\n")
    print(json.dumps({"ortDylib": receipt["ortDylib"], "runtime": receipt["runtime"]}), flush=True)


if __name__ == "__main__":
    main()
