"""
Helper functions for dealing with tensors
"""

import os
import copy
import torch
import numpy as np
import turnkeyml.common.exceptions as exp
import turnkeyml.common.build as build


def deepcopy_inputs(value):
    """Copy model inputs while preserving tensor identities and storage aliases."""
    tensor_memo = {}
    visited = set()

    def collect_tensors(item):
        item_id = id(item)
        if item_id in visited:
            return
        visited.add(item_id)

        if torch.is_tensor(item):
            # Detaching first makes non-leaf tensors safe for deepcopy. Distinct
            # views remain backed by the same storage, and repeated tensors use
            # the same detached object through deepcopy's memo.
            tensor_memo[item_id] = item.detach()
        elif isinstance(item, dict):
            for key, child in item.items():
                collect_tensors(key)
                collect_tensors(child)
        elif isinstance(item, (list, tuple, set)):
            for child in item:
                collect_tensors(child)

    collect_tensors(value)
    detached = copy.deepcopy(value, tensor_memo)
    return copy.deepcopy(detached)


# Checks whether a given input has the expected shape
def check_shapes_and_dtypes(
    inputs, expected_shapes, expected_dtypes, expect_downcast=False, raise_error=True
):
    current_shapes, current_dtypes = build.get_shapes_and_dtypes(inputs)

    # If we are modifying the data type of inputs on a later tool we
    # verify input type based on the future data type conversion
    if expect_downcast:
        for key, value in current_dtypes.items():
            if value == "float32":
                current_dtypes[key] = "float16"
            elif value == "int64":
                current_dtypes[key] = "int32"

    input_shapes_changed = expected_shapes != current_shapes
    input_dtypes_changed = expected_dtypes != current_dtypes

    if input_shapes_changed and raise_error:
        msg = f"""
        Model built to always take input of shape
        {expected_shapes} but got {current_shapes}
        """
        raise exp.Error(msg)
    elif input_dtypes_changed and raise_error:
        msg = f"""
        Model built to always take input of types
        {expected_dtypes} but got {current_dtypes}
        """
        raise exp.Error(msg)

    return input_shapes_changed, input_dtypes_changed


def save_inputs(inputs, inputs_file, input_dtypes=None, downcast=True):

    def convert(value, name):
        if isinstance(value, dict):
            return {
                key: convert(child, f"{name}[{key}]") for key, child in value.items()
            }
        if isinstance(value, (list, tuple)):
            children = [
                convert(child, f"{name}[{index}]") for index, child in enumerate(value)
            ]
            return tuple(children) if isinstance(value, tuple) else children
        if torch.is_tensor(value):
            value = value.cpu().detach().numpy()
        if not downcast or not hasattr(value, "dtype"):
            return value
        if input_dtypes is not None and input_dtypes.get(name) is not None:
            return value.astype(input_dtypes[name])
        if value.dtype in (np.float32, np.float64):
            return value.astype("float16")
        if value.dtype == np.int64:
            return value.astype("int32")
        return value

    # Detach and downcast inputs
    inputs_converted = deepcopy_inputs(inputs)
    for i in range(len(inputs_converted)):
        inputs_converted[i] = {
            k: convert(v, k) for k, v in inputs_converted[i].items() if v is not None
        }

    # Save models inputs to file for later profiling
    if os.path.isfile(inputs_file):
        os.remove(inputs_file)
    np.save(inputs_file, inputs_converted)

    return inputs_converted
