"""Unit tests for the serial OCR pipeline, skipping, merging, and 1-time retry."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from strata_ocr.ocr_client import (
    INITIAL_SAMPLING,
    OcrCompletionResult,
    OpenAICompatibleOcrClient,
    RETRY_SAMPLING,
)
from strata_ocr.pipeline import OcrRunConfig, run_ocr_pipeline
from strata_ocr.strata_manager import StrataServerManager


def _make_test_image(path: Path, size: tuple[int, int] = (200, 100)) -> None:
    Image.new("RGB", size, color=(250, 250, 250)).save(path)


class _StubServerManager:
    def __init__(self, served_model: str = "qwen4-35b-a3b-ud-iq3_xxs") -> None:
        self.served_model = served_model
        self.launched_models: list[str] = []
        self.checked_existing = 0

    def launch_and_wait(self, model: str) -> str | None:
        self.launched_models.append(model)
        return self.served_model

    def check_existing_server(self, timeout: float = 10.0) -> str | None:
        self.checked_existing += 1
        return self.served_model

    def stop_managed_process(self) -> None:
        pass

    def close(self) -> None:
        pass


class _RecordingOcrClient:
    def __init__(self, responses_by_call: list[OcrCompletionResult]) -> None:
        self.responses = list(responses_by_call)
        self.calls: list[dict[str, Any]] = []

    def ocr_image(
        self,
        data_url: str,
        model: str,
        user_prompt: str,
        sampling: dict[str, Any] | None = None,
        max_tokens: int = 4096,
    ) -> OcrCompletionResult:
        self.calls.append(
            {
                "data_url": data_url,
                "model": model,
                "user_prompt": user_prompt,
                "sampling": dict(sampling or {}),
                "max_tokens": max_tokens,
            }
        )
        return self.responses.pop(0)

    def close(self) -> None:
        pass


def test_pipeline_skip_existing_overwrite_and_natural_merged_md(tmp_path: Path) -> None:
    _make_test_image(tmp_path / "page1.png")
    _make_test_image(tmp_path / "page2.png")
    _make_test_image(tmp_path / "page10.png")

    # Pre-create page2.txt so it gets skipped when overwrite=False
    (tmp_path / "page2.txt").write_text("既存の2ページ目テキスト\n", encoding="utf-8")

    stub_mgr = _StubServerManager()
    client = _RecordingOcrClient(
        [
            OcrCompletionResult(
                text="1ページ目の简体字说明",
                model="ud-iq3_xxs",
                prompt_tokens=100,
                completion_tokens=40,
                total_tokens=140,
                finish_reason="stop",
                elapsed_seconds=1.0,
            ),
            OcrCompletionResult(
                text="10ページ目の本文",
                model="ud-iq3_xxs",
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                finish_reason="stop",
                elapsed_seconds=0.5,
            ),
        ]
    )

    cfg = OcrRunConfig(input_dir=tmp_path, overwrite=False, no_merge=False)
    report = run_ocr_pipeline(cfg, server_manager=stub_mgr, ocr_client=client)

    assert stub_mgr.launched_models == ["ud-iq3_xxs"]
    assert len(client.calls) == 2
    assert (tmp_path / "page1.txt").read_text(encoding="utf-8") == "1ページ目の簡体字説明\n"
    assert (tmp_path / "page2.txt").read_text(encoding="utf-8") == "既存の2ページ目テキスト\n"
    assert (tmp_path / "page10.txt").read_text(encoding="utf-8") == "10ページ目の本文\n"

    merged = (tmp_path / "merged.md").read_text(encoding="utf-8")
    idx1 = merged.index("## page1")
    idx2 = merged.index("## page2")
    idx10 = merged.index("## page10")
    assert idx1 < idx2 < idx10
    assert "既存の2ページ目テキスト" in merged

    assert report["summary"]["total_images"] == 3
    assert report["summary"]["processed_count"] == 2
    assert report["summary"]["skipped_count"] == 1
    assert report["summary"]["avg_tokens_per_second"] == 40.0

    # Overwrite run with --no-merge and --no-launch
    client2 = _RecordingOcrClient(
        [
            OcrCompletionResult("上書き1", "m", 10, 10, 20, "stop", 0.5),
            OcrCompletionResult("上書き2", "m", 10, 10, 20, "stop", 0.5),
            OcrCompletionResult("上書き10", "m", 10, 10, 20, "stop", 0.5),
        ]
    )
    stub_mgr2 = _StubServerManager()
    (tmp_path / "merged.md").unlink()
    cfg2 = OcrRunConfig(
        input_dir=tmp_path,
        overwrite=True,
        no_merge=True,
        no_launch=True,
    )
    report2 = run_ocr_pipeline(cfg2, server_manager=stub_mgr2, ocr_client=client2)
    assert stub_mgr2.launched_models == []
    assert stub_mgr2.checked_existing == 1
    assert len(client2.calls) == 3
    assert not (tmp_path / "merged.md").exists()
    assert (tmp_path / "page2.txt").read_text(encoding="utf-8") == "上書き2\n"
    assert report2["summary"]["processed_count"] == 3


def test_pipeline_anomaly_triggers_exact_single_retry_and_logs_resolution(
    tmp_path: Path,
    caplog: Any,
) -> None:
    _make_test_image(tmp_path / "page1.jpg")
    _make_test_image(tmp_path / "page2.jpg")

    stub_mgr = _StubServerManager()
    client = _RecordingOcrClient(
        [
            # page1 attempt 1 -> repetition collapse
            OcrCompletionResult(
                text="同じ文言の繰り返し崩壊です。" * 8,
                model="ud-iq3_xxs",
                prompt_tokens=100,
                completion_tokens=120,
                total_tokens=220,
                finish_reason="length",
                elapsed_seconds=1.5,
            ),
            # page1 attempt 2 (retry) -> clean Japanese
            OcrCompletionResult(
                text="正常に文字起こしされたページ1の本文。",
                model="ud-iq3_xxs",
                prompt_tokens=110,
                completion_tokens=30,
                total_tokens=140,
                finish_reason="stop",
                elapsed_seconds=1.0,
            ),
            # page2 attempt 1 -> persistent non-JIS simplified chars (偷)
            OcrCompletionResult(
                text="この文章には偷が含まれる。",
                model="ud-iq3_xxs",
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                finish_reason="stop",
                elapsed_seconds=0.8,
            ),
            # page2 attempt 2 (retry) -> still empty (unresolved! Must NOT retry a 2nd time)
            OcrCompletionResult(
                text="   ",
                model="ud-iq3_xxs",
                prompt_tokens=100,
                completion_tokens=1,
                total_tokens=101,
                finish_reason="stop",
                elapsed_seconds=0.2,
            ),
        ]
    )

    test_logger = logging.getLogger("test_pipeline_retry")
    test_logger.setLevel(logging.INFO)
    caplog.set_level(logging.INFO, logger="test_pipeline_retry")

    cfg = OcrRunConfig(input_dir=tmp_path)
    report = run_ocr_pipeline(
        cfg,
        server_manager=stub_mgr,
        ocr_client=client,
        logger=test_logger,
    )

    # Exactly 2 calls per anomalous image = 4 calls total (never > 1 retry)
    assert len(client.calls) == 4
    assert client.calls[0]["sampling"] == INITIAL_SAMPLING
    assert client.calls[1]["sampling"] == RETRY_SAMPLING
    assert "無限繰り返し" in client.calls[1]["user_prompt"]
    assert client.calls[2]["sampling"] == INITIAL_SAMPLING
    assert client.calls[3]["sampling"] == RETRY_SAMPLING
    assert "簡体字" in client.calls[3]["user_prompt"]

    # page1 resolved to clean text; page2 kept attempt 1 because attempt 2 was empty
    assert (tmp_path / "page1.txt").read_text(encoding="utf-8") == "正常に文字起こしされたページ1の本文。\n"
    assert (tmp_path / "page2.txt").read_text(encoding="utf-8") == "この文章には偷が含まれる。\n"

    report_disk = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report_disk["summary"]["anomaly_detected_count"] == 2
    assert report_disk["summary"]["retried_count"] == 2
    assert report_disk["summary"]["retry_resolved_count"] == 1
    assert report_disk["summary"]["unresolved_after_retry_count"] == 1

    r1, r2 = report_disk["results"]
    assert r1["anomaly_detected"] is True
    assert r1["detected_anomalies"] == ["repetition_collapse"]
    assert r1["retried"] is True
    assert r1["retry_resolved"] is True
    assert r1["remaining_anomalies"] == []
    assert r1["selected_attempt"] == 2

    assert r2["anomaly_detected"] is True
    assert r2["detected_anomalies"] == ["remaining_simplified_chinese"]
    assert r2["retried"] is True
    assert r2["retry_resolved"] is False
    assert r2["remaining_anomalies"] == ["remaining_simplified_chinese"]
    assert r2["selected_attempt"] == 1

    log_text = caplog.text
    assert "repetition_collapse" in log_text
    assert "remaining_simplified_chinese" in log_text
    assert "リトライ解消=YES" in log_text
    assert "リトライ解消=NO" in log_text
    assert report["summary"] == report_disk["summary"]


def test_pipeline_with_mock_http_strata_and_openai_client(tmp_path: Path) -> None:
    _make_test_image(tmp_path / "page1.jpg")
    launched_cmds: list[list[str]] = []

    class FakeProc:
        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "qwen4-35b-a3b-ud-iq3_xxs"}]}
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            assert body["messages"][1]["content"][1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "読書記録テスト"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 12,
                        "total_tokens": 62,
                    },
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    manager = StrataServerManager(
        log_dir=tmp_path,
        popen_factory=lambda cmd, **kw: launched_cmds.append(cmd) or FakeProc(),
        http_client=http_client,
    )
    ocr_client = OpenAICompatibleOcrClient(http_client=http_client)

    report = run_ocr_pipeline(
        OcrRunConfig(input_dir=tmp_path),
        server_manager=manager,
        ocr_client=ocr_client,
    )
    assert len(launched_cmds) == 1
    assert "--restart" in launched_cmds[0]
    assert (tmp_path / "page1.txt").read_text(encoding="utf-8") == "読書記録テスト\n"
    assert report["summary"]["processed_count"] == 1
