"""Structural controls for the manual CPU precision experiment. No ORT execution."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from cpu_precision import arm_libraries, component, kernels, widen
from metrics import write_json


class CpuPrecisionTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("onnx"), "uses qualification environment ONNX schema")
    def test_widen_exactly_preserves_raw_and_typed_half_values(self):
        import numpy as np
        import onnx
        from onnx import TensorProto as T, helper as h

        data = np.array([-0., np.nextafter(np.float16(0), np.float16(1)), .33325], dtype=np.float16)
        raw = onnx.numpy_helper.from_array(data, name="weight")
        scalar = h.make_tensor("scalar", T.FLOAT16, [1], [2.5])
        typed = h.make_node("Constant", [], ["c"], value=scalar)
        nodes = [typed, h.make_node("Cast", ["x"], ["half"], to=T.FLOAT16),
                 h.make_node("Add", ["half", "weight"], ["sum"]),
                 h.make_node("Mul", ["sum", "c"], ["scaled"]),
                 h.make_node("Cast", ["scaled"], ["y"], to=T.FLOAT)]
        graph = h.make_graph(nodes, "pure", [h.make_tensor_value_info("x", T.FLOAT, [3])],
                             [h.make_tensor_value_info("y", T.FLOAT, [3])], [raw],
                             value_info=[h.make_tensor_value_info("half", T.FLOAT16, [3])])
        model = h.make_model(graph)
        self.assertEqual(widen(model), {"tensors": 2, "valueTypes": 1, "dtypeAttributes": 1})
        after = onnx.numpy_helper.to_array(model.graph.initializer[0])
        self.assertEqual(after.dtype, np.float32)
        self.assertEqual(after.astype(np.float16).tobytes(), data.tobytes())
        self.assertEqual(model.graph.node[0].attribute[0].t.data_type, T.FLOAT)
        self.assertEqual(model.graph.node[1].attribute[0].i, T.FLOAT)
        self.assertEqual(model.graph.node[4].attribute[0].i, T.FLOAT)

    def test_kernel_control_rejects_unpinned_archive_before_extracting(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "other.zip"
            archive.write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "authenticated installed package"):
                arm_libraries(archive, Path(tmp) / "unused", Path(tmp))

    def test_native_and_pybind_use_identical_score_units(self):
        margin = 2.1103575229644775
        case = component(margin, 89.19058067992034)
        self.assertAlmostEqual(case["score"], case["referenceScore"], places=12)
        self.assertAlmostEqual(case["referenceMargin"], margin, places=12)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            component(float("nan"), 50)

    def test_profile_requires_the_actual_cpu_kernels(self):
        def event(provider):
            return {"cat": "Node", "args": {"provider": provider, "op_name": "Cast",
                    "input_type_shape": [{"float": [1, 3]}], "output_type_shape": [{"float16": [1, 3]}]}}

        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "profile.json"
            write_json(profile, [event("CPUExecutionProvider")] * 2)
            self.assertEqual(kernels(profile), [{"calls": 2, "inputs": "float", "op": "Cast", "outputs": "float16"}])
            write_json(profile, [event("CoreMLExecutionProvider")])
            with self.assertRaisesRegex(ValueError, "provider"):
                kernels(profile)
            write_json(profile, [])
            with self.assertRaisesRegex(ValueError, "Empty"):
                kernels(profile)
