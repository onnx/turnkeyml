"""
Miscellaneous unit tests
"""

import os
import sys
import warnings
from typing import Dict, List
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime
import pytest
import torch

import turnkeyml.common.filesystem as filesystem
import turnkeyml.common.build as build
import turnkeyml.common.exceptions as exceptions
import turnkeyml.common.onnx_helpers as onnx_helpers
import turnkeyml.common.tensor_helpers as tensor_helpers
from turnkeyml.common.model_inputs import ModelInputs, prepare_model_inputs
from turnkeyml.cli.parser_helpers import decode_args, encode_args
from turnkeyml.tools.export import (
    ExportPytorchModel,
    VerifyOnnxExporter,
    _exporter_call,
    _export_matches_pytorch,
    _flatten_onnx_inputs,
    _outputs_match,
    _to_numpy,
)
from turnkeyml.tools.discovery.discover import _bind_model_inputs

RTOL = 1.3e-6
ATOL = 1e-5


def export_matches(model, model_inputs) -> bool:
    return _export_matches_pytorch(
        model,
        model_inputs,
        opset=build.DEFAULT_ONNX_OPSET,
        rtol=RTOL,
        atol=ATOL,
    )


class _IntegerScalarModel(torch.nn.Module):
    def forward(self, x: torch.Tensor, offset: int = 2) -> torch.Tensor:
        return x + offset


class _FloatScalarOutputModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> float:
        return float(x.sum())


class _SequenceInputModel(torch.nn.Module):
    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        return xs[0] + xs[-1]


class _SequenceOutputModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [x, x + 1]


class RecordingState:
    """Minimal stand-in for State that records saved stats."""

    def __init__(self, results, inputs, cache_dir=None, build_name=None):
        self.results = results
        self.inputs = inputs
        self.cache_dir = cache_dir
        self.build_name = build_name
        self.sequence_info = None
        self.stats = {}

    def save_stat(self, key, value):
        self.stats[key] = value


class TestUnit:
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

    def test_001_logger(self, tmp_path):
        """
        Ensure the logger stores both stdout and stderr and is also fail-safe
        """

        # Initialize messages used in the test
        logfile_path = str(tmp_path / "unit_log.txt")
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
        def log_and_raise():
            with build.Logger("", logfile_path):
                print(inside_stdout_msg, file=sys.stdout)
                print(inside_sterr_msg, file=sys.stderr)
                raise ValueError(traceback_error_msg)

        exc_info = pytest.raises(ValueError, log_and_raise)
        assert str(exc_info.value) == traceback_error_msg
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


class TestExportVerification:
    @pytest.mark.parametrize("input_dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
    def test_python_float_output_preserves_values(self, input_dtype, default_dtype):
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(default_dtype)
            state = RecordingState(
                torch.jit.script(_FloatScalarOutputModel()),
                {"x": torch.tensor([2.0], dtype=input_dtype)},
            )
            VerifyOnnxExporter().run(state)
            assert state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY] == "valid"
        finally:
            torch.set_default_dtype(previous_dtype)

    @pytest.mark.parametrize(
        "actual, expected, matches",
        [
            (np.array(2.0, dtype=np.float32), 2.0, True),
            (np.array(2.0, dtype=np.float64), 2.0, True),
            (np.array(3.0), 2.0, False),
            (np.array(2, dtype=np.int64), 2.0, False),
            (np.array(True), 1.0, False),
            (np.array([2.0]), 2.0, False),
            (np.array(2.0, dtype=np.float64), np.float32(2.0), False),
            (np.array(2.0, dtype=np.float32), np.float64(2.0), False),
        ],
    )
    def test_scalar_output_comparison_checks_kind_shape_and_value(
        self, actual, expected, matches
    ):
        assert _outputs_match([actual], [expected], rtol=RTOL, atol=ATOL) == matches

    @pytest.mark.parametrize("input_name", ["model.x", "/model/x"])
    @pytest.mark.parametrize("opset", [8, build.DEFAULT_ONNX_OPSET])
    def test_wrapper_cleanup_preserves_runtime_input_names(
        self, tmp_path, input_name, opset
    ):
        class NamedInputModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 1)

            def forward(self, **kw):
                return self.linear(kw[input_name])

        model = NamedInputModel()
        inputs = {input_name: torch.tensor([[2.0, 3.0]])}
        expected = model(**inputs).detach().numpy()
        state = RecordingState(
            model, inputs, cache_dir=str(tmp_path), build_name="named-input"
        )
        VerifyOnnxExporter().run(state)
        assert state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY] == "valid"
        ExportPytorchModel().run(state, opset=opset)
        assert list(state.inputs) == [input_name]
        assert onnx_helpers.get_input_names(state.results) == [input_name]
        assert {
            tensor.name for tensor in onnx.load(state.results).graph.initializer
        } == set(model.state_dict())
        inputs_file = onnx_helpers.original_inputs_file(
            state.cache_dir, state.build_name
        )
        cached = np.load(inputs_file, allow_pickle=True)[0]
        assert list(cached) == [input_name]
        session = onnxruntime.InferenceSession(
            state.results, providers=["CPUExecutionProvider"]
        )
        np.testing.assert_allclose(
            session.run(None, cached)[0], expected, rtol=RTOL, atol=ATOL
        )

    def test_scripted_sequence_verification(self):
        model = torch.jit.script(_SequenceInputModel())
        state = RecordingState(
            model,
            {"xs": [torch.tensor([1.0]), torch.tensor([2.0, 3.0])]},
        )
        VerifyOnnxExporter().run(state)
        assert state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY] == "valid"

    def test_scripted_sequence_export_and_cache(self, tmp_path):
        state = RecordingState(
            torch.jit.script(_SequenceInputModel()),
            {"xs": [torch.tensor([1.0]), torch.tensor([2.0, 3.0])]},
            cache_dir=str(tmp_path),
            build_name="scripted-sequence",
        )
        ExportPytorchModel().run(state)
        graph = onnx.load(state.results).graph
        assert [value.name for value in graph.input] == ["xs"]
        assert graph.input[0].type.HasField("sequence_type")
        assert state.expected_input_shapes == {"xs[0]": (1,), "xs[1]": (2,)}
        assert state.expected_input_dtypes == {"xs[0]": "float32", "xs[1]": "float32"}
        inputs_file = onnx_helpers.original_inputs_file(
            state.cache_dir, state.build_name
        )
        cached = np.load(inputs_file, allow_pickle=True)[0]
        assert isinstance(cached["xs"], list)
        session = onnxruntime.InferenceSession(
            state.results, providers=["CPUExecutionProvider"]
        )
        np.testing.assert_array_equal(session.run(None, cached)[0], [3.0, 4.0])
        # A sequence must remain a list, including when its tensor elements are downcast.
        converted = tensor_helpers.save_inputs([cached], inputs_file, downcast=True)[0]
        assert isinstance(converted["xs"], list)
        assert [value.dtype for value in converted["xs"]] == [np.float16, np.float16]
        assert cached["xs"][0].dtype == np.float32

    def test_scripted_sequence_output_verification(self):
        model = torch.jit.script(_SequenceOutputModel())
        assert export_matches(
            model, prepare_model_inputs(model, {"x": torch.tensor([1.0, 2.0])})
        )

    @pytest.mark.parametrize(
        "actual",
        [
            [[np.zeros(2, dtype=np.float32)]],
            [[np.ones(2, dtype=np.float64)]],
            [[np.ones(3, dtype=np.float32)]],
            [[]],
            [np.ones(2, dtype=np.float32)],
        ],
        ids=["values", "dtype", "shape", "length", "tensor-instead-of-sequence"],
    )
    def test_sequence_output_mismatches_are_invalid(self, actual):
        assert not _outputs_match(actual, [[torch.ones(2)]], rtol=RTOL, atol=ATOL)

    def test_sequence_instead_of_tensor_output_is_invalid(self):
        assert not _outputs_match(
            [[np.ones(2, dtype=np.float32)]], [torch.ones(2)], rtol=RTOL, atol=ATOL
        )

    def test_export_failure_restores_warning_handler(self, tmp_path):
        state = RecordingState(
            torch.nn.Identity(),
            {"input": torch.ones(1)},
            cache_dir=str(tmp_path),
            build_name="failed-export",
        )
        original_handler = warnings.showwarning
        try:
            with patch("torch.onnx.export", side_effect=RuntimeError("export failed")):
                with pytest.raises(RuntimeError, match="export failed"):
                    ExportPytorchModel().run(state)
            assert warnings.showwarning is original_handler
        finally:
            warnings.showwarning = original_handler

    def test_scriptmodule_bypasses_eager_export_wrapper(self):
        class DifferenceModel(torch.nn.Module):
            def forward(self, x, y):
                return x - y

        model = torch.jit.trace(
            DifferenceModel(),
            (torch.tensor([1.0]), torch.tensor([2.0])),
        )
        model_inputs = prepare_model_inputs(
            model,
            {"y": torch.tensor([10.0]), "x": torch.tensor([3.0])},
        )

        exporter_model, _ = _exporter_call(model, model_inputs)
        assert exporter_model is model
        assert model_inputs.arg_names == ("x", "y")
        torch.testing.assert_close(model_inputs.args[0], torch.tensor([3.0]))
        torch.testing.assert_close(model_inputs.args[1], torch.tensor([10.0]))
        torch.testing.assert_close(model(*model_inputs.args), torch.tensor([-7.0]))
        assert export_matches(model, model_inputs)

    def test_scriptmodule_integer_scalar_uses_int64_runtime_feed(self):
        model = torch.jit.script(_IntegerScalarModel())
        model_inputs = prepare_model_inputs(model, {"x": torch.tensor([1.0, 2.0])})

        assert model_inputs.arg_names == ("x", "offset")
        assert model_inputs.args[1] == 2
        assert _to_numpy(2).dtype == np.dtype(np.int64)
        assert _to_numpy(True).dtype == np.dtype(np.bool_)
        assert export_matches(model, model_inputs)

    def test_opset_8_export_cache_excludes_parameter_initializers(self, tmp_path):
        class ParameterizedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)

            def forward(self, x):
                return self.linear(x)

        state = RecordingState(
            ParameterizedModel(),
            {"x": torch.tensor([[1.0, 2.0]])},
            cache_dir=str(tmp_path),
            build_name="opset-8-parameter-cache",
        )
        ExportPytorchModel().run(state, opset=8)

        assert list(state.inputs) == ["x"]
        assert onnx_helpers.get_input_names(state.results) == ["x"]
        assert state.expected_input_shapes == {"x": (1, 2)}
        assert state.expected_input_dtypes == {"x": "float32"}

    def test_cloned_inputs_preserve_aliases_inside_each_isolated_copy(self):
        leaf = torch.arange(4.0, requires_grad=True)
        tensor = leaf * 2
        view = tensor[1:]
        model_inputs = ModelInputs(
            args=([tensor, tensor, view],),
            kwargs={"same_tensor": tensor},
            arg_names=("values",),
        )

        cloned = model_inputs.clone()

        assert cloned.args[0][0] is cloned.args[0][1]
        assert cloned.args[0][0] is cloned.kwargs["same_tensor"]
        assert (
            cloned.args[0][0].untyped_storage().data_ptr()
            == cloned.args[0][2].untyped_storage().data_ptr()
        )
        assert (
            tensor.untyped_storage().data_ptr()
            != cloned.args[0][0].untyped_storage().data_ptr()
        )
        assert not cloned.args[0][0].requires_grad

        class IdentityModel(torch.nn.Module):
            def forward(self, x):
                return x

        discovered = _bind_model_inputs(IdentityModel(), (tensor,), {})
        assert not discovered["x"].requires_grad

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

        assert list(inputs) == ["x", "extras"]
        assert list(inputs["extras"]) == ["x"]
        assert "extras[x]" in build.get_shapes_and_dtypes(inputs)[0]
        model_inputs = prepare_model_inputs(model, inputs)
        assert list(model_inputs.kwargs) == ["x"]
        assert export_matches(model, model_inputs)

    def test_final_positional_dict_is_not_treated_as_exporter_kwargs(self):
        class DictBatchModel(torch.nn.Module):
            def forward(self, batch):
                return batch["x"] * 2

        model = DictBatchModel()
        model_inputs = prepare_model_inputs(
            model, {"batch": {"x": torch.tensor([1.0, 2.0])}}
        )

        _, exporter_args = _exporter_call(model, model_inputs)
        assert exporter_args[-1] == {}
        assert export_matches(model, model_inputs)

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
        assert isinstance(inputs["xs"], tuple)
        assert len(inputs["xs"]) == 1
        assert isinstance(inputs["xs"][0], list)

        model_inputs = prepare_model_inputs(model, inputs)
        assert len(model_inputs.args) == 1
        assert isinstance(model_inputs.args[0], list)
        assert export_matches(model, model_inputs)

    def test_export_caches_flattened_onnx_inputs_and_metadata(self, tmp_path):
        class VariadicModel(torch.nn.Module):
            def forward(self, *xs):
                return xs[0] * 2

        model = VariadicModel()
        state = RecordingState(
            model,
            _bind_model_inputs(model, (torch.tensor([1.0], dtype=torch.float32),), {}),
            cache_dir=str(tmp_path),
            build_name="variadic-input-cache",
        )
        ExportPytorchModel().run(state)

        assert list(state.inputs) == ["xs_0"]
        assert state.expected_input_shapes == {"xs_0": (1,)}
        assert state.expected_input_dtypes == {"xs_0": "float32"}

        inputs_file = onnx_helpers.original_inputs_file(
            state.cache_dir, state.build_name
        )
        saved_inputs = np.load(inputs_file, allow_pickle=True)
        assert list(saved_inputs[0]) == ["xs_0"]
        assert saved_inputs[0]["xs_0"].dtype == np.float32

        converted = tensor_helpers.save_inputs(saved_inputs, inputs_file, downcast=True)
        assert converted[0]["xs_0"].dtype == np.float16

    def test_flattened_onnx_input_names_are_unique(self):
        class CollidingNamesModel(torch.nn.Module):
            def forward(self, x, x_0):
                return x[0] + x_0

        model = CollidingNamesModel()
        model_inputs = prepare_model_inputs(
            model,
            {
                "x": [torch.tensor([1.0])],
                "x_0": torch.tensor([2.0]),
            },
        )

        names = [name for name, _ in _flatten_onnx_inputs(model_inputs)]
        assert names == ["x_0", "x_0_1"]
        assert len(names) == len(set(names))
        assert export_matches(model, model_inputs)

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
        model_inputs = prepare_model_inputs(model, {"y": y, "x": x})
        assert model_inputs.args[0] is x
        assert model_inputs.args[1] is y

        assert export_matches(model, model_inputs)
        torch.testing.assert_close(x, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(y, torch.tensor([0.25, 0.5]))
        assert model.training
        assert not model.child.training

    def test_verifies_numeric_scalar_inputs(self):
        class ScalarModel(torch.nn.Module):
            def forward(self, x, scale=2.5):
                return x * scale

        model = ScalarModel()
        model_inputs = prepare_model_inputs(model, {"x": torch.tensor([1.0, 2.0])})
        assert model_inputs.arg_names == ("x", "scale")
        assert export_matches(model, model_inputs)

    @pytest.mark.parametrize(
        "actual",
        [
            [np.array(1.0, dtype=np.float32)],
            [np.ones(3, dtype=np.float64)],
        ],
        ids=["shape", "dtype"],
    )
    def test_output_contract_mismatches_are_invalid(self, actual):
        expected = [torch.ones(3, dtype=torch.float32)]
        assert not _outputs_match(actual, expected, rtol=RTOL, atol=ATOL)

    def test_output_count_mismatch_is_unverified(self):
        # Unpaired outputs allow no numerical comparison, so verification
        # raises (reported as "unverified") instead of returning "invalid".
        expected = [torch.ones(3, dtype=torch.float32)]
        actual = [np.ones(3, dtype=np.float32), np.ones(1, dtype=np.float32)]
        with pytest.raises(ValueError, match="2 outputs"):
            _outputs_match(actual, expected, rtol=RTOL, atol=ATOL)

    def test_python_number_outputs_are_verified(self):
        class ShapeAndValueModel(torch.nn.Module):
            def forward(self, x):
                return x.shape[0], x * 2

        model = ShapeAndValueModel()
        model_inputs = prepare_model_inputs(model, {"x": torch.ones(3)})
        assert export_matches(model, model_inputs)

        state = RecordingState(model, {"x": torch.ones(3)})
        VerifyOnnxExporter().run(state)
        assert state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY] == "valid"

    def test_discovery_keeps_extra_keywords_at_top_level(self):
        class ExtraKeywordModel(torch.nn.Module):
            def forward(self, x, **kw):
                return x + kw.get("a", 0)

        model = ExtraKeywordModel()
        t = torch.tensor([1.0])
        inputs = _bind_model_inputs(model, (t,), {"a": t})

        # Tools such as the torch runtime call model(**state.inputs).
        assert list(inputs) == ["x", "a"]
        torch.testing.assert_close(model(**inputs), torch.tensor([2.0]))
        model_inputs = prepare_model_inputs(model, inputs)
        assert list(model_inputs.kwargs) == ["a"]
        assert export_matches(model, model_inputs)

    def test_discovery_nests_extra_keyword_named_like_var_keyword(self):
        class ExtraKeywordModel(torch.nn.Module):
            def forward(self, x, **kw):
                return x + kw["kw"]

        model = ExtraKeywordModel()
        t = torch.tensor([1.0])
        inputs = _bind_model_inputs(model, (t,), {"kw": t})

        assert list(inputs) == ["x", "kw"]
        assert list(inputs["kw"]) == ["kw"]
        model_inputs = prepare_model_inputs(model, inputs)
        assert list(model_inputs.kwargs) == ["kw"]
        torch.testing.assert_close(
            model(*model_inputs.args, **model_inputs.kwargs), torch.tensor([2.0])
        )

    @pytest.mark.parametrize("compile_model", [torch.jit.trace, torch.jit.script])
    def test_discovery_binds_scriptmodule_inputs_by_schema(self, compile_model):
        class DifferenceModel(torch.nn.Module):
            def forward(self, x, y):
                return x - y

        x = torch.tensor([3.0])
        y = torch.tensor([1.0])
        if compile_model is torch.jit.trace:
            model = torch.jit.trace(DifferenceModel(), (x, y))
        else:
            model = torch.jit.script(DifferenceModel())

        keyword_inputs = _bind_model_inputs(model, (), {"x": x, "y": y})
        mixed_inputs = _bind_model_inputs(model, (x,), {"y": y})
        assert list(keyword_inputs) == ["x", "y"]
        assert list(mixed_inputs) == ["x", "y"]
        torch.testing.assert_close(model(**mixed_inputs), torch.tensor([2.0]))
        assert export_matches(model, prepare_model_inputs(model, mixed_inputs))

    def test_input_shapes_accept_non_numeric_container_values(self):
        shapes, dtypes = build.get_shapes_and_dtypes(
            {"x": torch.ones(2), "labels": ["cat", "dog"]}
        )
        assert shapes["x"] == (2,)
        assert shapes["labels[0]"] == ()
        assert dtypes["labels[1]"].startswith("str")

        with pytest.raises(exceptions.Error, match="unsupported"):
            build.get_shapes_and_dtypes({"label": "cat"})

    def test_scriptmodule_keyword_only_and_dict_inputs_are_rejected(self):
        class KeywordOnlyModel(torch.nn.Module):
            def forward(self, x, *, y):
                return x + y

        class DictModel(torch.nn.Module):
            def forward(self, x, d: Dict[str, torch.Tensor]):
                return x + d["y"]

        x = torch.tensor([1.0])
        keyword_only = torch.jit.script(KeywordOnlyModel())
        dict_model = torch.jit.script(DictModel())
        cases = [
            (keyword_only, {"x": x, "y": x}),
            (dict_model, {"x": x, "d": {"y": x}}),
        ]
        for model, inputs in cases:
            model_inputs = prepare_model_inputs(model, inputs)
            with pytest.raises(exceptions.ToolError, match="eager"):
                _exporter_call(model, model_inputs)

            state = RecordingState(model, inputs)
            VerifyOnnxExporter().run(state)
            assert (
                state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY] == "unverified"
            )

    @pytest.mark.parametrize("opset", [8, build.DEFAULT_ONNX_OPSET])
    def test_export_names_match_the_state_dict(self, tmp_path, opset):
        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        class Outer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # A child named "model" must keep its own name.
                self.model = Inner()
                self.head = torch.nn.Linear(4, 2)

            def forward(self, x):
                return self.head(self.model(x))

        model = Outer()
        state = RecordingState(
            model,
            {"x": torch.ones(1, 4)},
            cache_dir=str(tmp_path),
            build_name=f"state-dict-names-{opset}",
        )
        ExportPytorchModel().run(state, opset=opset)

        onnx_model = onnx.load(state.results)
        initializers = {tensor.name for tensor in onnx_model.graph.initializer}
        assert set(model.state_dict()) <= initializers
        assert not any(
            node.name.startswith("/model/model/") for node in onnx_model.graph.node
        )
        assert any(
            node.name.startswith("/model/linear/") for node in onnx_model.graph.node
        )
        assert onnx_helpers.get_input_names(onnx_model) == ["x"]
        onnx.checker.check_model(onnx_model)

    def test_verification_uses_export_command_opset(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x

        state = RecordingState(Model(), {"x": torch.ones(1)})
        state.sequence_info = {
            VerifyOnnxExporter.unique_name: [],
            ExportPytorchModel.unique_name: ["--opset", "15"],
        }
        with patch(
            "turnkeyml.tools.export._export_matches_pytorch", return_value=True
        ) as export_matches_mock:
            VerifyOnnxExporter().run(state)

        assert export_matches_mock.call_args.kwargs["opset"] == 15
        assert state.stats[filesystem.Keys.TORCH_ONNX_EXPORT_VALIDITY] == "valid"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
