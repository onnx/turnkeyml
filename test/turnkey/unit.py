"""
Miscellaneous unit tests
"""

import unittest
import os
import sys
from unittest.mock import patch

import numpy as np
import torch
import turnkeyml.common.filesystem as filesystem
import turnkeyml.common.build as build
from turnkeyml.cli.parser_helpers import decode_args, encode_args
from turnkeyml.tools.export import (
    ExportPytorchModel,
    VerifyOnnxExporter,
    _export_matches_pytorch,
    _outputs_match,
    _prepare_model_inputs,
)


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
            def forward(self, x, scale):
                return x * scale

        model = ScalarModel()
        self.assertTrue(
            _export_matches_pytorch(
                model,
                _prepare_model_inputs(
                    model, {"x": torch.tensor([1.0, 2.0]), "scale": 2.5}
                ),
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
