"""Unit tests for 2-model comparison runner and Markdown/JSON report output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from strata_ocr.compare import (
    CompareRunConfig,
    compute_text_diff_summary,
    run_compare_pipeline,
)
from strata_ocr.ocr_client import OpenAICompatibleOcrClient
from strata_ocr.strata_manager import StrataServerManager


def _make_image(path: Path) -> None:
    Image.new("RGB", (160, 120), color=(240, 240, 240)).save(path)


def test_compute_text_diff_summary_identical_and_different() -> None:
    same = compute_text_diff_summary("一行目\n二行目", "一行目\n二行目")
    assert same["identical"] is True
    assert same["similarity_ratio"] == 1.0
    assert same["added_lines"] == 0
    assert same["removed_lines"] == 0

    diff = compute_text_diff_summary(
        "第一章 はじめに\n本文テストA",
        "第一章 はじめに\n本文テストB",
        label_a="ud-iq3_xxs",
        label_b="iq3_xxs",
    )
    assert diff["identical"] is False
    assert 0.0 < diff["similarity_ratio"] < 1.0
    assert diff["added_lines"] == 1
    assert diff["removed_lines"] == 1
    assert "-本文テストA" in diff["diff_excerpt"]
    assert "+本文テストB" in diff["diff_excerpt"]


def test_run_compare_pipeline_switches_models_and_generates_reports(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "books"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    _make_image(input_dir / "page1.jpg")
    _make_image(input_dir / "page2.png")

    launched_cmds: list[list[str]] = []
    state: dict[str, Any] = {"active_model": None, "calls": []}

    class FakeProc:
        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def fake_popen(cmd: list[str], **kwargs: Any) -> FakeProc:
        launched_cmds.append(cmd)
        model_idx = cmd.index("--model") + 1
        state["active_model"] = cmd[model_idx]
        return FakeProc()

    def handler(request: httpx.Request) -> httpx.Response:
        active = state["active_model"]
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": f"qwen4-35b-a3b-{active}"}]})

        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            state["calls"].append(active)
            # Determine page index within active model's calls
            model_call_no = sum(1 for m in state["calls"] if m == active)
            if active == "ud-iq3_xxs":
                if model_call_no == 1:
                    return httpx.Response(
                        200,
                        json={
                            "model": body["model"],
                            "choices": [{"message": {"content": "共通ページ1の内容"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                        },
                    )
                if model_call_no == 2:
                    # Page 2 attempt 1: collapse -> triggers retry
                    return httpx.Response(
                        200,
                        json={
                            "model": body["model"],
                            "choices": [{"message": {"content": "崩壊行の繰り返し。" * 8}, "finish_reason": "length"}],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 60, "total_tokens": 110},
                        },
                    )
                # Page 2 attempt 2 (retry): resolved
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "choices": [{"message": {"content": "ud版ページ2の内容"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
                    },
                )

            # iq3_xxs (no usage returned on page2 to verify graceful fallback/mix, or test with tokens)
            if model_call_no == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "choices": [{"message": {"content": "共通ページ1の内容"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 22, "total_tokens": 72},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "choices": [{"message": {"content": "iq3版ページ2の異なる内容"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 28, "total_tokens": 78},
                },
            )

        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    manager = StrataServerManager(
        log_dir=output_dir,
        popen_factory=fake_popen,
        http_client=http_client,
        poll_interval=0.05,
        restart_grace_seconds=0.0,
    )
    ocr_client = OpenAICompatibleOcrClient(http_client=http_client)

    compare_report = run_compare_pipeline(
        CompareRunConfig(input_dir=input_dir, output_dir=output_dir),
        server_manager=manager,
        ocr_client=ocr_client,
    )

    # Verify both models were launched sequentially via Strata --restart
    assert len(launched_cmds) == 2
    assert launched_cmds[0][launched_cmds[0].index("--model") + 1] == "ud-iq3_xxs"
    assert launched_cmds[1][launched_cmds[1].index("--model") + 1] == "iq3_xxs"
    assert "--restart" in launched_cmds[0]
    assert "--restart" in launched_cmds[1]

    # Separate model subfolders created
    assert (output_dir / "ud-iq3_xxs" / "page1.txt").exists()
    assert (output_dir / "ud-iq3_xxs" / "page2.txt").exists()
    assert (output_dir / "ud-iq3_xxs" / "merged.md").exists()
    assert (output_dir / "ud-iq3_xxs" / "report.json").exists()

    assert (output_dir / "iq3_xxs" / "page1.txt").exists()
    assert (output_dir / "iq3_xxs" / "page2.txt").exists()
    assert (output_dir / "iq3_xxs" / "merged.md").exists()
    assert (output_dir / "iq3_xxs" / "report.json").exists()

    # Compare reports exist
    cmp_json_path = output_dir / "compare_report.json"
    cmp_md_path = output_dir / "compare_report.md"
    assert cmp_json_path.exists()
    assert cmp_md_path.exists()

    cmp_json = json.loads(cmp_json_path.read_text(encoding="utf-8"))
    assert cmp_json["models"] == ["ud-iq3_xxs", "iq3_xxs"]
    assert cmp_json["model_summaries"]["ud-iq3_xxs"]["anomaly_detected_count"] == 1
    assert cmp_json["model_summaries"]["ud-iq3_xxs"]["retried_count"] == 1
    assert cmp_json["model_summaries"]["ud-iq3_xxs"]["unresolved_after_retry_count"] == 0
    assert cmp_json["model_summaries"]["iq3_xxs"]["anomaly_detected_count"] == 0

    assert cmp_json["per_image"][0]["diff"]["identical"] is True
    assert cmp_json["per_image"][1]["diff"]["identical"] is False

    md_text = cmp_md_path.read_text(encoding="utf-8")
    assert "総処理時間" in md_text
    assert "1枚あたり平均秒数" in md_text
    assert "平均文字数/秒" in md_text
    assert "tok/s" in md_text
    assert "異常検出件数" in md_text
    assert "リトライ件数" in md_text
    assert "リトライ後未解消件数" in md_text
    assert "差分なし（完全一致" in md_text
    assert "ud版ページ2の内容" in md_text
    assert "iq3版ページ2の異なる内容" in md_text
    assert compare_report["models"] == ["ud-iq3_xxs", "iq3_xxs"]


def test_run_compare_pipeline_handles_missing_usage_tokens(tmp_path: Path) -> None:
    input_dir = tmp_path / "books"
    input_dir.mkdir()
    _make_image(input_dir / "page1.png")

    state = {"active_model": None}

    class FakeProc:
        def poll(self) -> int:
            return 0

    def fake_popen(cmd: list[str], **kwargs: Any) -> FakeProc:
        state["active_model"] = cmd[cmd.index("--model") + 1]
        return FakeProc()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": f"m-{state['active_model']}"}]})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "トークン情報なしテスト"}, "finish_reason": "stop"}]
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    manager = StrataServerManager(
        log_dir=tmp_path,
        popen_factory=fake_popen,
        http_client=http_client,
        poll_interval=0.05,
        restart_grace_seconds=0.0,
    )
    ocr_client = OpenAICompatibleOcrClient(http_client=http_client)

    report = run_compare_pipeline(
        CompareRunConfig(input_dir=input_dir),
        server_manager=manager,
        ocr_client=ocr_client,
    )
    assert report["model_summaries"]["ud-iq3_xxs"]["avg_tokens_per_second"] is None
    md_text = (input_dir / "compare_report.md").read_text(encoding="utf-8")
    assert "| 平均生成速度 (tok/s) | N/A | N/A |" in md_text
