"""
Miscellaneous unit tests
"""

import unittest
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import turnkeyml.common.filesystem as filesystem
import turnkeyml.common.build as build
import turnkeyml.common.onnx_helpers as onnx_helpers
import turnkeyml.common.tensor_helpers as tensor_helpers
from turnkeyml.cli.parser_helpers import decode_args, encode_args
from turnkeyml.tools.export import (
    ExportPytorchModel,
    VerifyOnnxExporter,
    _ModelInputs,
    _exporter_call,
    _export_matches_pytorch,
    _flatten_onnx_inputs,
    _outputs_match,
    _prepare_model_inputs,
    _to_numpy,
)
from turnkeyml.tools.discovery.discover import _bind_model_inputs


class _IntegerScalarModel(torch.nn.Module):
    def forward(self, x: torch.Tensor, offset: int = 2) -> torch.Tensor:
        return x + offset


class Testing(unittest.TestCase):
    def test_000_models_dir(self):
        """
        Make sure that filesystem.MODELS_DIR points to turnkey_install/models
        """

        # Make sure the path is valid
        assert os.path.isdir(filesystem.MODELS_DIR)

        # Make sure the readme and a couple of corpora are in the directory
        models = os.listdir(filesystem.MODELS_DIR)
        assert "selftest" in models
        assert "transformers" in models
        assert "readme.md" in models

    def test_001_logger(self):
        """
        Ensure the logger stores both stdout and stderr and is also fail-safe
        """

        # Initialize messages used in the test
        logfile_path = "unit_log.txt"
        inside_stdout_msg = "This stdout should be inside the log file"
        inside_sterr_msg = "This stderr should be inside the log file"
        outside_stdout_msg = "This stdout should be outside the log file"
        outside_stderr_msg = "This stderr should be outside the log file"
        traceback_error_msg = "Tracebacks should be inside the log file"

        # Perform basic test (no exceptions inside logger)
        with build.Logger("", logfile_path):
            print(inside_stdout_msg, file=sys.stdout)
            print(inside_sterr_msg, file=sys.stderr)
        print(outside_stdout_msg, file=sys.stdout)
        print(outside_stderr_msg, file=sys.stderr)

        # Make sure we captured everything we intended to capture
        with open(logfile_path, "r", encoding="utf-8") as file:
            log_contents = file.read()
        assert inside_stdout_msg in log_contents
        assert inside_sterr_msg in log_contents
        assert outside_stdout_msg not in log_contents
        assert outside_stderr_msg not in log_contents

        # Perform test with exceptions inside the logger
        with self.assertRaises(ValueError):
            with build.Logger("", logfile_path):
                print(inside_stdout_msg, file=sys.stdout)
                print(inside_sterr_msg, file=sys.stderr)
                raise ValueError(traceback_error_msg)
        print(outside_stdout_msg, file=sys.stdout)
        print(outside_stderr_msg, file=sys.stderr)

        # Make sure we captured everything we intended to capture
        with open(logfile_path, "r", encoding="utf-8") as file:
            log_contents = file.read()
        assert inside_stdout_msg in log_contents
        assert inside_sterr_msg in log_contents
        assert traceback_error_msg in log_contents
        assert outside_stdout_msg not in log_contents
        assert outside_stderr_msg not in log_contents

    def test_002_args_encode_decode(self):
        """
        Test the encoding and decoding of arguments that follow the
        ["arg1::[value1,value2]","arg2::value1","flag_arg"]' format
        """
        encoded_value = ["arg1::[value1,value2]", "arg2::value1", "flag_arg"]
        decoded_value = decode_args(encoded_value)
        reencoded_value = encode_args(decoded_value)
        assert reencoded_value == encoded_value, (
            f"input: {encoded_value}, decoded: {decoded_value}, reencoded_value: {reencoded_value}"
        )


class ExportVerificationTesting(unittest.TestCase):
    def test_scriptmodule_bypasses_eager_export_wrapper(self):
        class DifferenceModel(torch.nn.Module):
            def forward(self, x, y):
                return x - y

        model = torch.jit.trace(
            DifferenceModel(),
            (torch.tensor([1.0]), torch.tensor([2.0])),
        )
        model_inputs = _prepare_model_inputs(
            model,
            {"y": torch.tensor([10.0]), "x": torch.tensor([3.0])},
        )

        exporter_model, _ = _exporter_call(model, model_inputs)
        self.assertIs(exporter_model, model)
        self.assertEqual(model_inputs.arg_names, ("x", "y"))
        torch.testing.assert_close(model_inputs.args[0], torch.tensor([3.0]))
        torch.testing.assert_close(model_inputs.args[1], torch.tensor([10.0]))
        torch.testing.assert_close(model(*model_inputs.args), torch.tensor([-7.0]))
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_scriptmodule_integer_scalar_uses_int64_runtime_feed(self):
        model = torch.jit.script(_IntegerScalarModel())
        model_inputs = _prepare_model_inputs(
            model,
            {"x": torch.tensor([1.0, 2.0])},
        )

        self.assertEqual(model_inputs.arg_names, ("x", "offset"))
        self.assertEqual(model_inputs.args[1], 2)
        self.assertEqual(_to_numpy(2).dtype, np.dtype(np.int64))
        self.assertEqual(_to_numpy(True).dtype, np.dtype(np.bool_))
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_opset_8_export_cache_excludes_parameter_initializers(self):
        class ParameterizedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)

            def forward(self, x):
                return self.linear(x)

        class RecordingState:
            def __init__(self, cache_dir):
                self.results = ParameterizedModel()
                self.inputs = {"x": torch.tensor([[1.0, 2.0]])}
                self.cache_dir = cache_dir
                self.build_name = "opset-8-parameter-cache"
                self.stats = {}

            def save_stat(self, key, value):
                self.stats[key] = value

        with tempfile.TemporaryDirectory() as cache_dir:
            state = RecordingState(cache_dir)
            ExportPytorchModel().run(state, opset=8)

            self.assertEqual(list(state.inputs), ["x"])
            self.assertEqual(onnx_helpers.get_input_names(state.results), ["x"])
            self.assertEqual(state.expected_input_shapes, {"x": (1, 2)})
            self.assertEqual(state.expected_input_dtypes, {"x": "float32"})

    def test_cloned_inputs_preserve_aliases_inside_each_isolated_copy(self):
        leaf = torch.arange(4.0, requires_grad=True)
        tensor = leaf * 2
        view = tensor[1:]
        model_inputs = _ModelInputs(
            args=([tensor, tensor, view],),
            kwargs={"same_tensor": tensor},
            arg_names=("values",),
        )

        cloned = model_inputs.clone()

        self.assertIs(cloned.args[0][0], cloned.args[0][1])
        self.assertIs(cloned.args[0][0], cloned.kwargs["same_tensor"])
        self.assertEqual(
            cloned.args[0][0].untyped_storage().data_ptr(),
            cloned.args[0][2].untyped_storage().data_ptr(),
        )
        self.assertNotEqual(
            tensor.untyped_storage().data_ptr(),
            cloned.args[0][0].untyped_storage().data_ptr(),
        )
        self.assertFalse(cloned.args[0][0].requires_grad)

        class IdentityModel(torch.nn.Module):
            def forward(self, x):
                return x

        discovered = _bind_model_inputs(IdentityModel(), (tensor,), {})
        self.assertFalse(discovered["x"].requires_grad)

    def test_variadic_keywords_keep_their_own_namespace(self):
        class VariadicKeywordModel(torch.nn.Module):
            def forward(self, x, /, **extras):
                return x + extras["x"]

        model = VariadicKeywordModel()
        inputs = _bind_model_inputs(
            model,
            (torch.tensor([1.0]),),
            {"x": torch.tensor([2.0])},
        )

        self.assertEqual(list(inputs), ["x", "extras"])
        self.assertEqual(list(inputs["extras"]), ["x"])
        self.assertIn("extras[x]", build.get_shapes_and_dtypes(inputs)[0])
        model_inputs = _prepare_model_inputs(model, inputs)
        self.assertEqual(list(model_inputs.kwargs), ["x"])
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_final_positional_dict_is_not_treated_as_exporter_kwargs(self):
        class DictBatchModel(torch.nn.Module):
            def forward(self, batch):
                return batch["x"] * 2

        model = DictBatchModel()
        model_inputs = _prepare_model_inputs(
            model, {"batch": {"x": torch.tensor([1.0, 2.0])}}
        )

        self.assertEqual(model_inputs.export_args()[-1], {})
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_discovery_preserves_single_list_as_one_variadic_argument(self):
        class VariadicModel(torch.nn.Module):
            def forward(self, *xs):
                return xs[0][0] + xs[0][1]

        model = VariadicModel()
        inputs = _bind_model_inputs(
            model,
            ([torch.tensor([1.0]), torch.tensor([2.0])],),
            {},
        )
        self.assertIsInstance(inputs["xs"], tuple)
        self.assertEqual(len(inputs["xs"]), 1)
        self.assertIsInstance(inputs["xs"][0], list)

        model_inputs = _prepare_model_inputs(model, inputs)
        self.assertEqual(len(model_inputs.args), 1)
        self.assertIsInstance(model_inputs.args[0], list)
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_export_caches_flattened_onnx_inputs_and_metadata(self):
        class VariadicModel(torch.nn.Module):
            def forward(self, *xs):
                return xs[0] * 2

        class RecordingState:
            def __init__(self, cache_dir):
                self.results = VariadicModel()
                self.inputs = _bind_model_inputs(
                    self.results, (torch.tensor([1.0], dtype=torch.float32),), {}
                )
                self.cache_dir = cache_dir
                self.build_name = "variadic-input-cache"
                self.stats = {}

            def save_stat(self, key, value):
                self.stats[key] = value

        with tempfile.TemporaryDirectory() as cache_dir:
            state = RecordingState(cache_dir)
            ExportPytorchModel().run(state)

            self.assertEqual(list(state.inputs), ["xs_0"])
            self.assertEqual(state.expected_input_shapes, {"xs_0": (1,)})
            self.assertEqual(state.expected_input_dtypes, {"xs_0": "float32"})

            inputs_file = onnx_helpers.original_inputs_file(
                state.cache_dir, state.build_name
            )
            saved_inputs = np.load(inputs_file, allow_pickle=True)
            self.assertEqual(list(saved_inputs[0]), ["xs_0"])
            self.assertEqual(saved_inputs[0]["xs_0"].dtype, np.float32)

            converted = tensor_helpers.save_inputs(
                saved_inputs, inputs_file, downcast=True
            )
            self.assertEqual(converted[0]["xs_0"].dtype, np.float16)

    def test_flattened_onnx_input_names_are_unique(self):
        class CollidingNamesModel(torch.nn.Module):
            def forward(self, x, x_0):
                return x[0] + x_0

        model = CollidingNamesModel()
        model_inputs = _prepare_model_inputs(
            model,
            {
                "x": [torch.tensor([1.0])],
                "x_0": torch.tensor([2.0]),
            },
        )

        flattened = _flatten_onnx_inputs(model_inputs)
        names = [name for name, _ in flattened]
        self.assertEqual(names, ["x_0", "x_0_1"])
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_isolates_inputs_preserves_binding_and_restores_module_modes(self):
        class InPlaceModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = torch.nn.BatchNorm1d(2)

            def forward(self, x, y):
                x.add_(1)
                return x - y

        model = InPlaceModel()
        model.train()
        model.child.eval()
        x = torch.tensor([1.0, 2.0])
        y = torch.tensor([0.25, 0.5])

        # Discovery historically inserted keyword arguments before positional
        # arguments. Binding must follow the forward signature, not dict order.
        model_inputs = _prepare_model_inputs(model, {"y": y, "x": x})
        self.assertIs(model_inputs.args[0], x)
        self.assertIs(model_inputs.args[1], y)

        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )
        torch.testing.assert_close(x, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(y, torch.tensor([0.25, 0.5]))
        self.assertTrue(model.training)
        self.assertFalse(model.child.training)

    def test_verifies_numeric_scalar_inputs(self):
        class ScalarModel(torch.nn.Module):
            def forward(self, x, scale=2.5):
                return x * scale

        model = ScalarModel()
        model_inputs = _prepare_model_inputs(model, {"x": torch.tensor([1.0, 2.0])})
        self.assertEqual(model_inputs.arg_names, ("x", "scale"))
        self.assertTrue(
            _export_matches_pytorch(
                model,
                model_inputs,
                opset=build.DEFAULT_ONNX_OPSET,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_output_contract_mismatches_are_invalid(self):
        expected = [torch.ones(3, dtype=torch.float32)]
        self.assertFalse(
            _outputs_match(
                [np.ones(3, dtype=np.float32), np.ones(1, dtype=np.float32)],
                expected,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )
        self.assertFalse(
            _outputs_match(
                [np.array(1.0, dtype=np.float32)],
                expected,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )
        self.assertFalse(
            _outputs_match(
                [np.ones(3, dtype=np.float64)],
                expected,
                rtol=1.3e-6,
                atol=1e-5,
            )
        )

    def test_verification_uses_export_command_opset(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x

        class RecordingState:
            def __init__(self):
                self.results = Model()
                self.inputs = {"x": torch.ones(1)}
                self.sequence_info = {
                    VerifyOnnxExporter.unique_name: [],
                    ExportPytorchModel.unique_name: ["--opset", "15"],
                }
                self.stats = {}

            def save_stat(self, key, value):
                self.stats[key] = value

        state = RecordingState()
        with patch(
            "turnkeyml.tools.export._export_matches_pytorch", return_value=True
        ) as export_matches:
            VerifyOnnxExporter().run(state)

        self.assertEqual(export_matches.call_args.kwargs["opset"], 15)
        self.assertEqual(
            state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY], "valid"
        )


if __name__ == "__main__":
    unittest.main()
