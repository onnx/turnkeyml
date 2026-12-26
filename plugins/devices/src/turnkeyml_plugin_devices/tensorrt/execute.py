"""
The following script is used to get the latency and outputs of a given run on the NVIDIA GPU.
"""

# pylint: disable = no-name-in-module
# pylint: disable = import-error
import subprocess
import logging
import json
import time
import threading
from uuid import uuid4

# Set a 15 minutes timeout for all docker commands
TIMEOUT = 900

TRT_VERSION = "23.09-py3"


def run(
    output_dir: str,
    onnx_file: str,
    outputs_file: str,
    errors_file: str,
    iterations: int,
    start_event: threading.Event,
    stop_event: threading.Event,
):
    # Latest docker image can be found here:
    # https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt/tags
    # TurnkeyML maintainers to keep this up to date with the latest version of release container
    latest_trt_docker = f"nvcr.io/nvidia/tensorrt:{TRT_VERSION}"
    docker_name = f"tensorrt-{uuid4().hex}"
    run_command = [
        "docker",
        "run",
        "--name",
        docker_name,
        "--gpus",
        "all",
        "-v",
        f"{output_dir}:/app",
        "-itd",
        "--rm",
        latest_trt_docker,
    ]
    exec_command = [
        "docker",
        "exec",
        docker_name,
        "trtexec",
        f"--onnx={onnx_file}",
        "--fp16",
        f"--iterations={iterations}",
    ]

    try:
        with open(errors_file, "wb") as error_log:
            subprocess.run(
                run_command,
                check=True,
                timeout=TIMEOUT,
                stdout=subprocess.DEVNULL,
                stderr=error_log,
            )
            start_event.set()
            result = subprocess.run(
                exec_command,
                check=True,
                timeout=TIMEOUT,
                stdout=subprocess.PIPE,
                stderr=error_log,
            )
    finally:
        stop_event.set()
        # Wake the sampler even if Docker failed before measurement started.
        start_event.set()
        try:
            subprocess.run(
                ["docker", "stop", docker_name],
                check=True,
                timeout=TIMEOUT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logging.warning("Could not stop container %s: %s", docker_name, exc)

    decoded_output = result.stdout.decode("utf-8", errors="replace")

    field_mapping = {
        "Selected Device": "Selected Device",
        "TensorRT version": "TensorRT version",
        "H2D Latency:": "Host to Device Latency",
        "GPU Compute Time:": "GPU Compute Time:",
        "D2H Latency:": "Device to Host Latency",
        "Throughput": "Throughput",
        "Latency:": "Total Latency",
    }

    def format_field(line: str):
        all_metrics = line.split(":")[-1].strip()
        if "," not in all_metrics:
            return all_metrics
        metrics = {
            k: v for k, v in (m.strip().split("=") for m in all_metrics.split(","))
        }
        return metrics

    gpu_performance = {}
    for line in decoded_output.splitlines():
        for field, key in field_mapping.items():
            if field in line:
                gpu_performance[key] = format_field(line)
                break
    with open(outputs_file, "w", encoding="utf-8") as out_file:
        json.dump(gpu_performance, out_file, ensure_ascii=False, indent=4)


class NvidiaSmiError(Exception):
    """An exception class for errors related to nvidia-smi."""


# In the average_power_and_utilization function, we eliminate the values below
# the idle_threshold at the beginning and end of the list because we want to
# exclude the idle periods before and after the actual workload execution. By
# doing this, we can get a more accurate representation of the average power
# consumption and GPU utilization during the execution of the workload.
# We set the Idle threshold to 3% utilization based on heuristics.

IDLE_THRESHOLD = 3


def average_power_and_utilization(power_readings):
    if not power_readings:
        return 0, 0

    # Remove readings below the threshold from the beginning of the list
    while power_readings and power_readings[0][0] <= IDLE_THRESHOLD:
        power_readings.pop(0)

    # Remove readings below the threshold from the end of the list
    while power_readings and power_readings[-1][0] <= IDLE_THRESHOLD:
        power_readings.pop()

    if not power_readings:
        return 0, 0

    average_power = sum(power_draw for _, power_draw in power_readings) / len(
        power_readings
    )
    average_utilization = sum(utilization for utilization, _ in power_readings) / len(
        power_readings
    )

    return average_power, average_utilization


def get_gpu_power_and_utilization():
    try:
        query = "nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits"
        output = subprocess.check_output(query.split())
        output = output.decode("utf-8").strip()

        utilization, power_draw = output.split(", ")
        return int(utilization), float(power_draw)

    except subprocess.CalledProcessError as e:
        raise NvidiaSmiError(f"nvidia-smi failed with return code {e.returncode}")


def measure_power(start_event, stop_event, power_readings, sample_rate=0.01):
    start_event.wait()  # Wait for the start event to be set

    while not stop_event.is_set():
        gpu_utilization, power_draw = get_gpu_power_and_utilization()
        power_readings.append((gpu_utilization, power_draw))
        time.sleep(sample_rate)
