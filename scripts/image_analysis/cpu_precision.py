"""Compare the two frozen installed fixtures on x64 and arm64 in a CPU validation dispatch."""
import argparse
from collections import Counter
import hashlib
import math
import platform
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

from confirm import blend
from fixtures import BANDS, TOLERANCE, WEIGHT
from metrics import interpretation, read_json, write_json
from models import ASSETS, input_array, sha256
from qualify import assert_dispatch, rgb

FIXTURE_SHA = "9ebf144054dbfd57c8fe7a916e55ab8f69bc9de97d79e04bd52317cf5ce6101c"
# Independently matched every f32 against image_analysis_model::prepare on arm64.
INPUT_SHA = {
    "original": "13e01039e014bd58f91b080d8cd05477cbb7b3fa731ae33f7797c1103d879085",
    "upscaled": "1dad4a3ed53c6a37d6989eb38c701fc38f5e818ca94f236a38b19fcf76108193",
}


def widen(model):
    """Promote floating-point computation without changing a stored weight's numeric value."""
    import numpy as np
    from onnx import AttributeProto, TensorProto, checker, numpy_helper

    half, single = TensorProto.FLOAT16, TensorProto.FLOAT
    counts = Counter()

    def tensor(t):
        if t.data_location == TensorProto.EXTERNAL:
            raise ValueError("Expected a single-file model")
        if t.data_type == half:
            arr = numpy_helper.to_array(t)
            t.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name=t.name))
            counts["tensors"] += 1

    if model.functions or model.graph.sparse_initializer:
        raise ValueError("Unexpected graph in pinned detector")
    for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
        if not value.type.HasField("tensor_type"):
            raise ValueError("Expected tensor type")
        if value.type.tensor_type.elem_type == half:
            value.type.tensor_type.elem_type = single
            counts["valueTypes"] += 1
    for t in model.graph.initializer:
        tensor(t)
    for node in model.graph.node:
        for a in node.attribute:
            if a.type == AttributeProto.TENSOR:
                tensor(a.t)
            elif a.type == AttributeProto.TENSORS:
                for t in a.tensors:
                    tensor(t)
            elif a.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS, AttributeProto.SPARSE_TENSOR,
                            AttributeProto.SPARSE_TENSORS, AttributeProto.TYPE_PROTO, AttributeProto.TYPE_PROTOS):
                raise ValueError(f"Unexpected attribute {node.op_type}.{a.name}")
            elif a.type == AttributeProto.INT and a.name in ("to", "dtype", "stash_type") and a.i == half:
                a.i = single
                counts["dtypeAttributes"] += 1
    if not counts["tensors"] or not counts["dtypeAttributes"]:
        raise ValueError("Expected FP16 tensors and an explicit FP16 cast")
    checker.check_model(model)
    return dict(counts)


def verified_inputs(fixtures):
    manifest = fixtures / "fixture.json"
    if sha256(manifest) != FIXTURE_SHA:
        raise ValueError("Expected the frozen installed fixture manifest")
    spec = read_json(manifest)
    inputs = {}
    for case, wanted in INPUT_SHA.items():
        ref = spec[case]
        file = fixtures / ref["path"]
        if sha256(file) != ref["sha256"]:
            raise ValueError("Encoded fixture digest mismatch")
        pixels = rgb(file)
        if list(pixels.size) != ref["stored_size"] or hashlib.sha256(pixels.tobytes()).hexdigest() != ref["rgb_sha256"]:
            raise ValueError("Decoded fixture mismatch")
        for candidate in ("frontier-2026-08", "detectra-v3"):
            arr = input_array(pixels, candidate)
            if (arr.shape != (1, 3, 384, 384)
                    or hashlib.sha256(arr.astype("<f4", copy=False).tobytes()).hexdigest() != wanted):
                raise ValueError(f"{candidate} transform differs from the pinned native tensor")
        inputs[case] = arr
    return spec, inputs


def kernels(profile_path):
    counts = Counter()
    for event in read_json(profile_path):
        a = event.get("args", {})
        if event.get("cat") != "Node" or not a.get("provider"):
            continue
        if a["provider"] != "CPUExecutionProvider":
            raise ValueError("Unexpected execution provider in runtime profile")
        input_types = sorted({t for shape in a["input_type_shape"] for t in shape})
        output_types = sorted({t for shape in a["output_type_shape"] for t in shape})
        counts[(a["op_name"], ",".join(input_types), ",".join(output_types))] += 1
    if not counts:
        raise ValueError("Empty ORT kernel profile")
    return [{"op": op, "inputs": i, "outputs": o, "calls": n} for (op, i, o), n in sorted(counts.items())]


def run_model(blob, inputs, case_refs, model_name, recipe):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    # Keep the original graph and initializer bytes in both controls. ORT's
    # mandatory kernel assignment and FP16 cast insertion still run with
    # optional graph optimization disabled.
    if recipe == "no_graph_optimization":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_profiling = True
    with tempfile.TemporaryDirectory() as tmp:
        options.profile_file_prefix = str(Path(tmp) / "ort")
        session = ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("Expected explicit CPU execution only")
        input_name = session.get_inputs()[0].name
        cases = {}
        for case, pixels in inputs.items():
            margin = float(session.run(None, {input_name: pixels})[0].item())
            reference = case_refs[case]["components"][model_name] / 100
            # Stable sigmoid is the same operation used by models.load_detector.
            exp = math.exp(-abs(margin))
            score = 100 * ((1 if margin >= 0 else exp) / (1 + exp))
            if not math.isfinite(margin):
                raise ValueError("Nonfinite component margin")
            cases[case] = {"margin": margin, "referenceMargin": math.log(reference / (1 - reference)),
                           "score": score, "referenceScore": 100 * reference}
        return {"cases": cases, "kernels": kernels(Path(session.end_profiling()))}


def measure(args):
    import onnx
    import onnxruntime as ort
    from onnxruntime.capi import onnxruntime_pybind11_state

    versions = {d: version(d) for d in ("onnx", "onnxruntime", "numpy", "Pillow")}
    if versions != {"onnx": "1.19.1", "onnxruntime": "1.26.0", "numpy": "1.26.4", "Pillow": "11.3.0"}:
        raise ValueError(f"Unexpected dependency versions: {versions}")
    spec, inputs = verified_inputs(args.fixtures)
    capi = Path(onnxruntime_pybind11_state.__file__).resolve()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    else:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    report = {"cpu": cpu, "pythonOrtNativeModule": {"path": str(capi), "sha256": sha256(capi)},
              "fixtureSha256": FIXTURE_SHA, "tensorSha256": INPUT_SHA, "detectorVersion": spec["detectorVersion"],
              "versions": versions, "ortBuildInfo": ort.get_build_info(), "architecture": platform.machine(),
              "platform": platform.platform(), "intraOpThreads": 2, "interOpThreads": 1,
              "provider": "CPUExecutionProvider", "scoreTolerance": TOLERANCE, "recipes": {}}
    try:
        for recipe in ("unchanged", "no_graph_optimization", "fp32"):
            result = {"models": {}, "graphOptimization": ("ORT_DISABLE_ALL" if recipe == "no_graph_optimization"
                                                           else "ORT_ENABLE_ALL")}
            report["recipes"][recipe] = result
            for name, file in (("frontier-2026-08", args.frontier), ("detectra-v3", args.detectra)):
                original = file.read_bytes()
                source = hashlib.sha256(original).hexdigest()
                if source != ASSETS[name]["model.onnx"][1]:
                    raise ValueError(f"Unverified source model {name}")
                model_report = {"sourceSha256": source, "sourceUrl": ASSETS[name]["model.onnx"][0]}
                result["models"][name] = model_report
                if recipe == "fp32":
                    graph = onnx.load_model_from_string(original)
                    del original
                    model_report["widened"] = widen(graph)
                    blob = graph.SerializeToString()
                    del graph
                else:
                    blob = original
                    del original
                model_report["executedSha256"] = hashlib.sha256(blob).hexdigest()
                model_report.update(run_model(blob, inputs, spec, name, recipe))
                if recipe == "fp32" and any("float16" in row[key] for row in model_report["kernels"]
                                             for key in ("inputs", "outputs")):
                    raise ValueError("Widened execution retained FP16 kernel inputs or outputs")
                del blob
                write_json(args.output, report)
            result["cases"] = {}
            for case in inputs:
                score = blend({n: d["cases"][case]["score"] for n, d in result["models"].items()}, WEIGHT)
                error = abs(score - spec[case]["expectedScore"])
                band = interpretation(score, BANDS)
                result["cases"][case] = {"score": score, "referenceScore": spec[case]["expectedScore"],
                                         "absoluteError": error, "interpretation": band,
                                         "referenceInterpretation": spec[case]["interpretation"],
                                         "withinFrozenTolerance": error <= TOLERANCE and band == spec[case]["interpretation"]}
        report["complete"] = True
    except Exception as exc:
        report.update(complete=False, error=str(exc))
        raise
    finally:
        write_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixtures", "frontier", "detectra", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    assert_dispatch()
    measure(args)
