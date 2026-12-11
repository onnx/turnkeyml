"""Exercise the TensorRT Docker lifecycle without a GPU or Docker daemon."""

import json
import subprocess
from threading import Event
from unittest.mock import patch

import pytest

from turnkeyml_plugin_devices.tensorrt.execute import run


@pytest.mark.parametrize(
    ("failed_step", "failure"),
    [
        ("run", subprocess.CalledProcessError(1, "docker run")),
        ("exec", subprocess.CalledProcessError(1, "docker exec")),
        ("exec", subprocess.TimeoutExpired("docker exec", 900)),
        (None, None),
    ],
)
def test_trtexec_lifecycle(tmp_path, failed_step, failure):
    started, stopped = Event(), Event()
    commands = []
    output = tmp_path / "metrics.json"
    errors = tmp_path / "errors.txt"

    def docker(command, **kwargs):
        commands.append(command)
        step = command[1]
        assert kwargs["check"]
        if step == "exec":
            assert started.is_set() and not stopped.is_set()
            kwargs["stderr"].write(b"trtexec diagnostic\n")
        if step == "stop":
            assert stopped.is_set()
        if step == failed_step:
            raise failure
        return subprocess.CompletedProcess(command, 0, stdout=b"Throughput: 12 qps\n")

    args = (str(tmp_path), "model file.onnx", output, errors, 5, started, stopped)
    with patch("subprocess.run", side_effect=docker):
        if failure is None:
            run(*args)
            assert json.loads(output.read_text()) == {"Throughput": "12 qps"}
        else:
            with pytest.raises(type(failure)) as caught:
                run(*args)
            assert caught.value is failure
            assert not output.exists()
    assert started.is_set() and stopped.is_set()
    steps = [cmd[1] for cmd in commands]
    assert steps == (
        ["run", "stop"] if failed_step == "run" else ["run", "exec", "stop"]
    )
    name = commands[0][commands[0].index("--name") + 1]
    assert commands[-1] == ["docker", "stop", name]
    if "exec" in steps:
        assert commands[1][2] == name
        assert "--onnx=model file.onnx" in commands[1]
        assert errors.read_text() == "trtexec diagnostic\n"
