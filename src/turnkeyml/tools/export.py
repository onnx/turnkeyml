import os
import inspect
import warnings
import sys
import argparse
import tempfile
import traceback
from dataclasses import dataclass
from numbers import Number

import numpy as np
import onnxruntime
import torch
from turnkeyml.tools import Tool
import turnkeyml.common.exceptions as exp
import turnkeyml.common.build as build
import turnkeyml.common.tensor_helpers as tensor_helpers
import turnkeyml.common.onnx_helpers as onnx_helpers
import turnkeyml.common.filesystem as fs
from turnkeyml.state import State


def _warn_to_stdout(message, category, filename, line_number, _, line):
    sys.stdout.write(
        warnings.formatwarning(message, category, filename, line_number, line)
    )


def torchscript_exporter_kwargs() -> dict:
    """
    Select the TorchScript-based ONNX exporter.

    PyTorch 2.9 made the torch.export-based exporter the default. The
    TorchScript exporter is still available through dynamo=False, an argument
    that PyTorch 2.5 introduced; older releases always use TorchScript.
    """
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        return {"dynamo": False}
    return {}


def _flatten_tensors(values) -> list:
    """Return the tensors in nested model inputs or outputs, in order."""
    if isinstance(values, torch.Tensor):
        return [values]
    if isinstance(values, dict):
        values = list(values.values())
    if isinstance(values, (list, tuple)):
        return [tensor for value in values for tensor in _flatten_tensors(value)]
    return []


@dataclass(frozen=True)
class _ModelInputs:
    args: tuple
    kwargs: dict
    arg_names: tuple

    def clone(self):
        # One deepcopy call shares a memo across args and kwargs, preserving
        # repeated tensor identities and storage aliases within this clone.
        args, kwargs = tensor_helpers.deepcopy_inputs((self.args, self.kwargs))
        return __class__(
            args=args,
            kwargs=kwargs,
            arg_names=self.arg_names,
        )

    def export_args(self) -> tuple:
        """Encode keyword arguments as required by the TorchScript exporter."""
        # The legacy exporter interprets a final dict as keyword arguments.
        # Append an explicit kwargs dict when the model's final positional
        # argument is itself a dict so it remains positional.
        if self.kwargs or (self.args and isinstance(self.args[-1], dict)):
            return (*self.args, self.kwargs)
        return self.args

    def named_values(self):
        return [*zip(self.arg_names, self.args), *self.kwargs.items()]


class _ExporterModel(torch.nn.Module):
    """Expose every bound model input positionally to the legacy exporter."""

    def __init__(self, model, model_inputs: _ModelInputs):
        super().__init__()
        self.model = model
        self.positional_count = len(model_inputs.args)
        self.keyword_names = tuple(model_inputs.kwargs)
        self.training = model.training

    def forward(self, *values):
        args = values[: self.positional_count]
        kwargs = dict(zip(self.keyword_names, values[self.positional_count :]))
        return self.model(*args, **kwargs)


def _exporter_call(model, model_inputs: _ModelInputs):
    """Return a wrapper and args that bypass legacy keyword normalization."""
    # ScriptModules already have a fixed scripted call schema. Wrapping one in
    # an eager nn.Module makes the legacy exporter try to trace the scripted
    # child as part of a new active trace, which PyTorch does not support.
    if isinstance(model, torch.jit.ScriptModule):
        return model, model_inputs.export_args()

    values = (*model_inputs.args, *model_inputs.kwargs.values())
    # The final empty dict is consumed as the legacy exporter's kwargs marker.
    # Actual dict inputs remain positional values passed through the wrapper.
    return _ExporterModel(model, model_inputs), (*values, {})


def _prepare_model_inputs(model, inputs: dict) -> _ModelInputs:
    """Bind named discovered inputs to a model call in signature order."""
    if isinstance(model, torch.jit.ScriptModule):
        schema_arguments = [
            argument
            for argument in model.forward.schema.arguments
            if argument.name != "self"
        ]
        schema_names = [argument.name for argument in schema_arguments]
        unknown_inputs = [name for name in inputs if name not in schema_names]
        if unknown_inputs:
            raise ValueError(
                f"Input names {unknown_inputs} not found in the scripted model's "
                f"forward schema. Available input names are: {schema_names}"
            )

        args = []
        arg_names = []
        kwargs = {}
        for argument in schema_arguments:
            if argument.name in inputs:
                value = inputs[argument.name]
            elif argument.has_default_value():
                value = argument.default_value
            else:
                raise ValueError(
                    f"Required input {argument.name} is missing from the scripted "
                    "model inputs"
                )

            if argument.kwarg_only:
                kwargs[argument.name] = value
            else:
                args.append(value)
                arg_names.append(argument.name)

        return _ModelInputs(
            args=tuple(args),
            kwargs=kwargs,
            arg_names=tuple(arg_names),
        )

    parameters = inspect.signature(model.forward).parameters
    accepts_extra_keywords = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    unknown_inputs = [name for name in inputs if name not in parameters]
    if unknown_inputs and not accepts_extra_keywords:
        raise ValueError(
            f"Input names {unknown_inputs} not found in the model's forward method. "
            f"Available input names are: {list(parameters)}"
        )

    args = []
    arg_names = []
    kwargs = {}
    positional_open = True

    for parameter in parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            if parameter.name in inputs:
                values = inputs[parameter.name]
                if isinstance(values, dict):
                    kwargs.update(values)
                else:
                    # Compatibility with the previously flattened discovery
                    # representation for `model(extras=value)`.
                    kwargs[parameter.name] = values
            continue
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            if parameter.name in inputs:
                values = inputs[parameter.name]
                # Discovery uses a tuple for the *args boundary. A list can be
                # one argument to *args and must not be expanded implicitly.
                if not isinstance(values, tuple):
                    values = (values,)
                for index, value in enumerate(values):
                    args.append(value)
                    arg_names.append(f"{parameter.name}_{index}")
            continue

        if parameter.name not in inputs:
            if parameter.default is not inspect.Parameter.empty:
                if (
                    parameter.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                    and positional_open
                ):
                    args.append(parameter.default)
                    arg_names.append(parameter.name)
                else:
                    kwargs[parameter.name] = parameter.default
                continue
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                positional_open = False
            continue

        value = inputs[parameter.name]
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
            if not positional_open:
                raise ValueError(
                    f"Cannot bind positional-only input {parameter.name} after an "
                    "omitted positional parameter"
                )
            args.append(value)
            arg_names.append(parameter.name)
        elif (
            parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            and positional_open
        ):
            args.append(value)
            arg_names.append(parameter.name)
        else:
            kwargs[parameter.name] = value

    for name in unknown_inputs:
        kwargs[name] = inputs[name]

    return _ModelInputs(tuple(args), kwargs, tuple(arg_names))


def _flatten_onnx_inputs(model_inputs: _ModelInputs) -> list:
    """Return named tensor and numeric inputs in TorchScript flattening order."""

    def flatten(name, value):
        if isinstance(value, (torch.Tensor, Number, np.generic)):
            return [(name, value)]
        if isinstance(value, dict):
            return [
                item
                for key, child in value.items()
                for item in flatten(f"{name}_{key}", child)
            ]
        if isinstance(value, (list, tuple)):
            return [
                item
                for index, child in enumerate(value)
                for item in flatten(f"{name}_{index}", child)
            ]
        return []

    flattened = [
        item
        for name, value in model_inputs.named_values()
        for item in flatten(name, value)
    ]

    # Nested paths can collide with real parameter names (for example, x[0]
    # and x_0). The names must be unique because they are also runtime-feed keys.
    unique = []
    used_names = set()
    for suggested_name, value in flattened:
        name = suggested_name
        suffix = 1
        while name in used_names:
            name = f"{suggested_name}_{suffix}"
            suffix += 1
        used_names.add(name)
        unique.append((name, value))

    return unique


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    # TorchScript represents Python integers as int64. NumPy 1.x instead uses
    # the platform C long for np.asarray(int), which is int32 on Windows.
    if isinstance(value, int) and not isinstance(value, bool):
        return np.asarray(value, dtype=np.int64)
    return np.asarray(value)


def _outputs_match(actual: list, expected: list, rtol: float, atol: float) -> bool:
    if len(actual) != len(expected):
        print(
            f"The ONNX model has {len(actual)} outputs, "
            f"but the PyTorch model has {len(expected)}"
        )
        return False

    for actual_output, expected_output in zip(actual, expected):
        expected_array = expected_output.detach().cpu().numpy()
        if actual_output.shape != expected_array.shape:
            print(
                "ONNX Runtime and PyTorch output shapes differ: "
                f"{actual_output.shape} != {expected_array.shape}"
            )
            return False
        if actual_output.dtype != expected_array.dtype:
            print(
                "ONNX Runtime and PyTorch output dtypes differ: "
                f"{actual_output.dtype} != {expected_array.dtype}"
            )
            return False
        try:
            np.testing.assert_allclose(
                actual_output,
                expected_array,
                rtol=rtol,
                atol=atol,
            )
        except AssertionError as error:
            print(f"ONNX Runtime and PyTorch outputs differ:{error}")
            return False

    return True


def _export_matches_pytorch(
    model, model_inputs: _ModelInputs, opset: int, rtol: float, atol: float
) -> bool:
    """
    Export the model with the TorchScript exporter, run the ONNX file with
    ONNX Runtime, and compare its outputs with the PyTorch model's outputs.
    """
    reference_inputs = model_inputs.clone()
    export_inputs = model_inputs.clone()
    runtime_inputs = model_inputs.clone()
    flattened_inputs = _flatten_onnx_inputs(runtime_inputs)
    input_names = [name for name, _ in flattened_inputs]
    input_values = {name: value for name, value in flattened_inputs}

    # The exporter traces in eval mode. Preserve mixed per-submodule modes so
    # verification does not alter the model used by later tools.
    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            expected = _flatten_tensors(
                model(*reference_inputs.args, **reference_inputs.kwargs)
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            onnx_file = os.path.join(temp_dir, "verify.onnx")
            exporter_model, exporter_args = _exporter_call(model, export_inputs)
            torch.onnx.export(
                exporter_model,
                exporter_args,
                onnx_file,
                input_names=input_names,
                do_constant_folding=True,
                opset_version=opset,
                verbose=False,
                **torchscript_exporter_kwargs(),
            )

            session = onnxruntime.InferenceSession(
                onnx_file, providers=["CPUExecutionProvider"]
            )
            # The exporter drops inputs that the graph does not use.
            actual = session.run(
                None,
                {
                    graph_input.name: _to_numpy(input_values[graph_input.name])
                    for graph_input in session.get_inputs()
                },
            )
    finally:
        for module, training in training_modes:
            module.training = training

    return _outputs_match(actual, expected, rtol, atol)


def base_onnx_file(state: State):
    return os.path.join(
        onnx_helpers.onnx_dir(state),
        f"{state.build_name}-op{state.onnx_opset}-base.onnx",
    )


class ExportPytorchModel(Tool):
    """
    Tool that takes a PyTorch model instance, from the state of the previous
    tool in the sequence, and exports it to an ONNX file.

    Expected inputs:
     - state.results: torch.nn.Module or torch.jit.ScriptModule
     - state.inputs: dict that represents valid kwargs to the forward
        function of state.results

    Outputs:
     - state.results: a *-base.onnx file that implements state.results
        given state.inputs
    """

    unique_name = "export-pytorch"

    def __init__(self):
        super().__init__(monitor_message="Exporting PyTorch to ONNX")

    @staticmethod
    def parser(add_help: bool = True) -> argparse.ArgumentParser:
        parser = __class__.helpful_parser(
            short_description="Export a PyTorch model to ONNX",
            add_help=add_help,
        )

        parser.add_argument(
            "--opset",
            type=int,
            default=build.DEFAULT_ONNX_OPSET,
            help=f"ONNX opset to export into (default: {build.DEFAULT_ONNX_OPSET})",
        )

        return parser

    def run(self, state: State, opset: int = build.DEFAULT_ONNX_OPSET):
        if not isinstance(state.results, (torch.nn.Module, torch.jit.ScriptModule)):
            msg = f"""
            The current tool (ExportPytorchModel) is only compatible with
            models of type torch.nn.Module or torch.jit.ScriptModule, however
            the tool received a model of type {type(state.results)}.
            """
            raise exp.ToolError(msg)

        state.onnx_opset = opset

        model_inputs = _prepare_model_inputs(state.results, state.inputs).clone()
        flattened_inputs = _flatten_onnx_inputs(model_inputs)
        dummy_input_names = tuple(name for name, _ in flattened_inputs)
        cached_input_values = {
            name: np.array(_to_numpy(value), copy=True)
            for name, value in flattened_inputs
        }

        # Send torch export warnings to stdout (and therefore the log file)
        # so that they don't fill up the command line
        default_warnings = warnings.showwarning
        warnings.showwarning = _warn_to_stdout

        # Export the model to ONNX
        output_path = base_onnx_file(state)
        os.makedirs(onnx_helpers.onnx_dir(state), exist_ok=True)
        exporter_model, exporter_args = _exporter_call(state.results, model_inputs)

        torch.onnx.export(
            exporter_model,
            exporter_args,
            output_path,
            input_names=dummy_input_names,
            do_constant_folding=True,
            opset_version=opset,
            verbose=False,
            **torchscript_exporter_kwargs(),
        )

        # Save output names to ensure we are preserving the order of the outputs
        state.expected_output_names = onnx_helpers.get_output_names(output_path)

        # Downstream tools consume ONNX inputs, not the signature-bound PyTorch
        # representation. Keep the cached values, names, and metadata aligned
        # with the graph (which may omit unused model arguments).
        state.inputs = {
            name: cached_input_values[name]
            for name in onnx_helpers.get_input_names(output_path)
        }
        state.expected_input_shapes, state.expected_input_dtypes = (
            build.get_shapes_and_dtypes(state.inputs)
        )

        # Restore default warnings behavior
        warnings.showwarning = default_warnings

        tensor_helpers.save_inputs(
            [state.inputs],
            onnx_helpers.original_inputs_file(state.cache_dir, state.build_name),
            downcast=False,
        )

        # Check the if the base mode has been exported successfully
        success_msg = "\tSuccess exporting model to ONNX"
        fail_msg = "\tFailed exporting model to ONNX"

        if onnx_helpers.check_model(output_path, success_msg, fail_msg):
            state.results = output_path

            state.save_stat(
                fs.Keys.ONNX_FILE,
                output_path,
            )
        else:
            msg = f"""
            Unable to export model to ONNX using Torch's ONNX exporter.
            We recommend that you modify your model until it is
            compatible with this third party software, then re-run.
            More information may be available in the log file at **{self.logfile_path}**
            """
            raise exp.ToolError(msg)

        return state


class VerifyOnnxExporter(Tool):
    """
    Tool that runs a parity test on an input PyTorch model and an ONNX
    file derived from that model.

    Note that the derived ONNX file is discarded after verification,
    so we can't use it in downstream Tools. To use this tool in the same sequence
    as other build tools, we recommend:
        discover -> verify-exporter -> export-pytorch -> other tools

    Expected inputs:
     - state.results: torch.nn.Module or torch.jit.ScriptModule
     - state.inputs: dict that represents valid kwargs to the forward
        function of state.results

    Outputs: No change to state
    """

    unique_name = "verify-exporter"

    def __init__(self):
        super().__init__(monitor_message="Verifying ONNX exporter")

    @staticmethod
    def parser(add_help: bool = True) -> argparse.ArgumentParser:
        parser = __class__.helpful_parser(
            short_description="Verify if model can be exported to ONNX without major "
            "numerical discrepancies",
            add_help=add_help,
        )

        return parser

    def run(self, state: State):

        # Verify if the exported model matches the input torch model
        try:
            # Tolerance levels for the torch export are recommended by Pytorch here:
            # https://pytorch.org/docs/stable/testing.html#module-torch.testing
            # This tool normally runs before export-pytorch, so resolve that
            # tool's requested opset from the recorded sequence arguments.
            opset = getattr(state, "onnx_opset", None)
            if opset is None:
                export_args = (state.sequence_info or {}).get(
                    ExportPytorchModel.unique_name
                )
                if export_args is None:
                    opset = build.DEFAULT_ONNX_OPSET
                else:
                    opset = ExportPytorchModel.parser().parse_args(export_args).opset

            if _export_matches_pytorch(
                state.results,
                _prepare_model_inputs(state.results, state.inputs),
                opset=opset,
                rtol=1.3e-6,
                atol=1e-5,
            ):
                is_export_valid = "valid"
            else:
                is_export_valid = "invalid"

        # The except block catches any type of exception that might occur during the
        # verification process. If any exception occurs,`is_export_valid` is set to
        # "Unverified", indicating that the verification process could not be completed,
        # and therefore the model's export status is unverified.
        except Exception:  # pylint: disable=broad-except
            # Record the reason in the tool's log file
            traceback.print_exc(file=sys.stdout)
            is_export_valid = "unverified"

        state.save_stat(
            fs.Keys.TORCH_ONNX_EXPORT_VALIDITY,
            is_export_valid,
        )

        return state
