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
import onnx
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


def _flatten_outputs(values, output_type=None) -> list:
    """
    Return nested model outputs as tensors, in ONNX graph output order.

    The exporter also turns Python numbers in the outputs (for example
    `x.shape[0]`) into graph outputs, so they are converted to tensors here.
    """
    if output_type is not None and output_type.kind() == "OptionalType":
        output_type = output_type.getElementType()
    if output_type is not None and output_type.kind() == "ListType":
        # A scripted list is one ONNX sequence output, not several outputs.
        return [values]
    if isinstance(values, torch.Tensor):
        return [values]
    if isinstance(values, (Number, np.generic)):
        return [torch.tensor(values)]
    if isinstance(values, dict):
        values = list(values.values())
    if isinstance(values, (list, tuple)):
        types = (
            output_type.elements()
            if output_type is not None and output_type.kind() == "TupleType"
            else [None] * len(values)
        )
        return [
            output
            for value, value_type in zip(values, types)
            for output in _flatten_outputs(value, value_type)
        ]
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


def _graphs(graph):
    """Yield a graph and all of its subgraphs (If, Loop and Scan bodies)."""
    yield graph
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                yield from _graphs(attribute.g)
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attribute.graphs:
                    yield from _graphs(subgraph)


def _strip_wrapper_scope(onnx_file: str):
    """
    Remove the scope that _ExporterModel adds to exported names.

    The wrapper holds the model as its `model` attribute, so the exporter
    names parameters `model.linear.weight` and nodes `/model/linear/Gemm`.
    Rename them to `linear.weight` and `/linear/Gemm`, the names a direct
    export produces and that match the PyTorch state_dict keys. The file is
    left unchanged if a renamed value would collide with an existing name.
    """

    def unscoped(name):
        if name.startswith("model."):
            return name[len("model.") :]
        if name.startswith("/model/"):
            return name[len("/model") :]
        return name

    # External weight files keep their locations, so they need not be loaded.
    model = onnx.load(onnx_file, load_external_data=False)
    graphs = list(_graphs(model.graph))

    value_names = set()
    for graph in graphs:
        value_names.update(value.name for value in graph.input)
        value_names.update(value.name for value in graph.output)
        value_names.update(value.name for value in graph.value_info)
        value_names.update(tensor.name for tensor in graph.initializer)
        for node in graph.node:
            value_names.update(node.input)
            value_names.update(node.output)
    value_names.discard("")

    renames = {name: unscoped(name) for name in value_names if unscoped(name) != name}
    if not renames:
        return
    kept_names = value_names - renames.keys()
    new_names = set(renames.values())
    if len(new_names) != len(renames) or new_names & kept_names:
        return

    for graph in graphs:
        for value in [*graph.input, *graph.output, *graph.value_info]:
            value.name = renames.get(value.name, value.name)
        for tensor in graph.initializer:
            tensor.name = renames.get(tensor.name, tensor.name)
        for node in graph.node:
            node.name = unscoped(node.name)
            node.input[:] = [renames.get(name, name) for name in node.input]
            node.output[:] = [renames.get(name, name) for name in node.output]

    onnx.save(model, onnx_file)


def _exporter_call(model, model_inputs: _ModelInputs):
    """Return a wrapper and args that bypass legacy keyword normalization."""
    # ScriptModules already have a fixed scripted call schema. Wrapping one in
    # an eager nn.Module makes the legacy exporter try to trace the scripted
    # child as part of a new active trace, which PyTorch does not support.
    if isinstance(model, torch.jit.ScriptModule):
        # The legacy exporter does not apply keyword handling to ScriptModules:
        # it feeds every argument, including a final dict, to the scripted
        # graph positionally. Keyword-only arguments and a final dict argument
        # therefore cannot be exported, so fail with a clear message.
        if model_inputs.kwargs or (
            model_inputs.args and isinstance(model_inputs.args[-1], dict)
        ):
            raise exp.ToolError(
                "The TorchScript ONNX exporter cannot export a scripted model "
                "whose forward takes keyword-only arguments or a dict as its "
                "last argument. Export the eager (non-scripted) model instead."
            )
        return model, model_inputs.args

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


def _flatten_onnx_inputs(model_inputs: _ModelInputs, model=None) -> list:
    """Name ONNX inputs, preserving lists in scripted schemas as sequences."""
    schema_types = (
        {argument.name: argument.type for argument in model.forward.schema.arguments}
        if isinstance(model, torch.jit.ScriptModule)
        else {}
    )

    def flatten(name, value, value_type=None):
        if value is None:
            return []
        if value_type is not None and value_type.kind() == "OptionalType":
            value_type = value_type.getElementType()
        if value_type is not None and value_type.kind() == "ListType":
            return [(name, value)]
        if isinstance(value, (torch.Tensor, Number, np.generic)):
            return [(name, value)]
        if isinstance(value, dict):
            return [
                item
                for key, child in value.items()
                for item in flatten(f"{name}_{key}", child)
            ]
        if isinstance(value, (list, tuple)):
            types = (
                value_type.elements()
                if value_type is not None and value_type.kind() == "TupleType"
                else [None] * len(value)
            )
            return [
                item
                for index, (child, child_type) in enumerate(zip(value, types))
                for item in flatten(f"{name}_{index}", child, child_type)
            ]
        return []

    flattened = [
        item
        for name, value in model_inputs.named_values()
        for item in flatten(name, value, schema_types.get(name))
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
    if isinstance(value, (list, tuple)):
        # ORT sequence feeds are lists of arrays, including ragged sequences.
        return [_to_numpy(child) for child in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    # TorchScript represents Python integers as int64. NumPy 1.x instead uses
    # the platform C long for np.asarray(int), which is int32 on Windows.
    if isinstance(value, int) and not isinstance(value, bool):
        return np.asarray(value, dtype=np.int64)
    return np.asarray(value)


def _outputs_match(actual: list, expected: list, rtol: float, atol: float) -> bool:
    if len(actual) != len(expected):
        # The outputs cannot be paired, so no numerical comparison is possible.
        # Raising makes verify-exporter report the export as unverified.
        raise ValueError(
            f"The ONNX model has {len(actual)} outputs, "
            f"but the PyTorch model has {len(expected)}"
        )

    for actual_output, expected_output in zip(actual, expected):
        if isinstance(expected_output, (list, tuple)):
            if not isinstance(actual_output, (list, tuple)) or len(
                actual_output
            ) != len(expected_output):
                print(
                    "ONNX Runtime and PyTorch sequence output lengths or types differ"
                )
                return False
            if not _outputs_match(actual_output, expected_output, rtol, atol):
                return False
            continue
        if isinstance(actual_output, (list, tuple)):
            print("ONNX Runtime returned a sequence for a PyTorch tensor output")
            return False
        expected_array = _to_numpy(expected_output)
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
    flattened_inputs = _flatten_onnx_inputs(runtime_inputs, model)
    input_names = [name for name, _ in flattened_inputs]
    input_values = {name: value for name, value in flattened_inputs}

    # The exporter traces in eval mode. Preserve mixed per-submodule modes so
    # verification does not alter the model used by later tools.
    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            output_type = (
                model.forward.schema.returns[0].type
                if isinstance(model, torch.jit.ScriptModule)
                else None
            )
            expected = _flatten_outputs(
                model(*reference_inputs.args, **reference_inputs.kwargs), output_type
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
        flattened_inputs = _flatten_onnx_inputs(model_inputs, state.results)
        dummy_input_names = tuple(name for name, _ in flattened_inputs)
        cached_input_values = tensor_helpers.deepcopy_inputs(
            {name: _to_numpy(value) for name, value in flattened_inputs}
        )

        # Export the model to ONNX
        output_path = base_onnx_file(state)
        os.makedirs(onnx_helpers.onnx_dir(state), exist_ok=True)
        exporter_model, exporter_args = _exporter_call(state.results, model_inputs)

        # Restore warning handling even when the exporter raises an exception.
        with warnings.catch_warnings():
            warnings.showwarning = _warn_to_stdout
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
        if isinstance(exporter_model, _ExporterModel):
            _strip_wrapper_scope(output_path)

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
