"""Reconstruct model calls from the inputs recorded by discovery."""

import inspect
from dataclasses import dataclass

import torch

import turnkeyml.common.tensor_helpers as tensor_helpers


@dataclass(frozen=True)
class ModelInputs:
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


def prepare_model_inputs(model, inputs: dict) -> ModelInputs:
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

        return ModelInputs(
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

    return ModelInputs(tuple(args), kwargs, tuple(arg_names))
