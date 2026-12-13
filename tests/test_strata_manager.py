"""Unit tests for Strata launch command generation and server health checks."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from strata_ocr.config import build_strata_launch_command
from strata_ocr.strata_manager import (
    StrataLaunchError,
    StrataServerManager,
    is_mismatched_model_ids,
)


class _FakeProcess:
    def __init__(self, poll_results: list[int | None] | None = None) -> None:
        self._poll_results = list(poll_results or [0])
        self._idx = 0
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self._idx < len(self._poll_results):
            val = self._poll_results[self._idx]
            self._idx += 1
            return val
        return self._poll_results[-1]

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


class _Clock:
    def __init__(self, step: float = 0.5) -> None:
        self.now = 0.0
        self.step = step

    def monotonic(self) -> float:
        val = self.now
        self.now += self.step
        return val

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize("model", ["ud-iq3_xxs", "iq3_xxs"])
def test_build_strata_launch_command_exact_flags(model: str) -> None:
    cmd = build_strata_launch_command(model=model)
    assert cmd == [
        "strata",
        "launch",
        "--family",
        "qwen4-35b-a3b",
        "--model",
        model,
        "--drafting",
        "dflash2",
        "--kv",
        "int8",
        "--parallel",
        "1",
        "--context",
        "16384",
        "--vision",
        "cpu",
        "--set",
        "thinking=off",
        "--set",
        "conversation-cache-mib=256",
        "--set",
        "prefill=auto",
        "--set",
        "draft-conf=0.5",
        "--set",
        "STRATA_RESIDENT_HEADROOM_GIB=2.5",
        "--set",
        "STRATA_ARENA_RAM_WAIT_S=0",
        "--tune",
        "skip",
        "--restart",
    ]


def test_build_strata_launch_command_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unsupported model"):
        build_strata_launch_command("unknown-model")


def test_launch_and_wait_retries_healthcheck_and_passes_no_strata_env(
    tmp_path: Path,
) -> None:
    captured_calls: list[tuple[list[str], dict[str, object]]] = []
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise httpx.ConnectError("not ready yet", request=request)
        if attempts["count"] == 3:
            return httpx.Response(503, json={"error": "loading"})
        return httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "qwen4-35b-a3b-ud-iq3_xxs"}]},
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    clock = _Clock(step=0.2)

    def fake_popen(cmd: list[str], **kwargs: object) -> _FakeProcess:
        captured_calls.append((cmd, kwargs))
        assert "env" not in kwargs
        return _FakeProcess(poll_results=[None, 0])

    # Ensure test environment isn't altered with STRATA_* vars either
    assert "STRATA_RESIDENT_HEADROOM_GIB" not in os.environ
    assert "STRATA_ARENA_RAM_WAIT_S" not in os.environ

    manager = StrataServerManager(
        api_base="http://127.0.0.1:8080/v1",
        startup_timeout=30.0,
        poll_interval=0.1,
        log_dir=tmp_path,
        popen_factory=fake_popen,
        http_client=http_client,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )

    served = manager.launch_and_wait("ud-iq3_xxs")
    assert served == "qwen4-35b-a3b-ud-iq3_xxs"
    assert len(captured_calls) == 1
    assert captured_calls[0][0] == build_strata_launch_command("ud-iq3_xxs")
    assert attempts["count"] == 4  # 1 pre-check + 3 wait checks


def test_launch_and_wait_waits_past_stale_opposite_model(tmp_path: Path) -> None:
    responses = [
        # Pre-check before launch sees old ud-iq3_xxs still running
        httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-ud-iq3_xxs"}]}),
        # First poll after launch still sees old ud-iq3_xxs
        httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-ud-iq3_xxs"}]}),
        # Second poll sees server restarting (503)
        httpx.Response(503, json={"error": "restarting"}),
        # Third poll sees new iq3_xxs ready
        httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-iq3_xxs"}]}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    clock = _Clock(step=0.1)

    manager = StrataServerManager(
        startup_timeout=30.0,
        poll_interval=0.1,
        log_dir=tmp_path,
        popen_factory=lambda cmd, **kw: _FakeProcess([0]),
        http_client=http_client,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )

    served = manager.launch_and_wait("iq3_xxs")
    assert served == "qwen4-35b-a3b-iq3_xxs"
    assert responses == []


def test_is_mismatched_model_ids() -> None:
    assert is_mismatched_model_ids(["qwen4-35b-a3b-ud-iq3_xxs"], "iq3_xxs") is True
    assert is_mismatched_model_ids(["qwen4-35b-a3b-iq3_xxs"], "ud-iq3_xxs") is True
    assert is_mismatched_model_ids(["qwen4-35b-a3b-iq3_xxs"], "iq3_xxs") is False
    assert is_mismatched_model_ids(["ISTA-DASLab/GSQ-RCO-IQ3_XXS"], "iq3_xxs") is False
    assert is_mismatched_model_ids(["qwen4-35b-a3b"], "iq3_xxs") is False


def test_launch_and_wait_nonzero_exit_raises(tmp_path: Path) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(503))
    )

    def failing_popen(cmd: list[str], **kwargs: object) -> _FakeProcess:
        stdout = kwargs.get("stdout")
        if hasattr(stdout, "write"):
            stdout.write("fatal: GPU memory allocation failed\n")
            stdout.flush()
        return _FakeProcess([2])

    manager = StrataServerManager(
        startup_timeout=10.0,
        poll_interval=0.1,
        log_dir=tmp_path,
        popen_factory=failing_popen,
        http_client=http_client,
    )

    with pytest.raises(StrataLaunchError, match="終了コード 2"):
        manager.launch_and_wait("ud-iq3_xxs")


def test_check_existing_server_for_no_launch() -> None:
    http_ok = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [{"id": "existing-model"}]})
        )
    )
    mgr_ok = StrataServerManager(http_client=http_ok)
    assert mgr_ok.check_existing_server(timeout=1.0) == "existing-model"

    http_down = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused", request=req))
        )
    )
    clock = _Clock(step=1.0)
    mgr_down = StrataServerManager(
        http_client=http_down,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )
    with pytest.raises(StrataLaunchError, match="--no-launch"):
        mgr_down.check_existing_server(timeout=2.0)
