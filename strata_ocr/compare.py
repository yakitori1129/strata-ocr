"""Two-model comparison runner (ud-iq3_xxs vs iq3_xxs) and report generator."""

from __future__ import annotations

import difflib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_API_BASE,
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_EDGE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_STARTUP_TIMEOUT,
    SUPPORTED_MODELS,
)
from .ocr_client import OpenAICompatibleOcrClient
from .pipeline import OcrRunConfig, run_ocr_pipeline
from .strata_manager import StrataServerManager


@dataclass
class CompareRunConfig:
    """Configuration for sequential 2-model comparison experiment."""

    input_dir: Path
    output_dir: Path | None = None
    models: tuple[str, ...] = SUPPORTED_MODELS
    api_base: str = DEFAULT_API_BASE
    api_model: str | None = None
    api_key: str | None = None
    strata_bin: str = "strata"
    no_launch: bool = False
    overwrite: bool = False
    no_merge: bool = False
    max_edge: int = DEFAULT_MAX_EDGE
    image_format: str = DEFAULT_IMAGE_FORMAT
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    max_tokens: int = DEFAULT_MAX_TOKENS
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    recursive: bool = False


def compute_text_diff_summary(
    text_a: str,
    text_b: str,
    label_a: str = "ud-iq3_xxs",
    label_b: str = "iq3_xxs",
    max_diff_lines: int = 30,
) -> dict[str, Any]:
    """Compute similarity ratio and concise unified diff summary between two texts."""
    norm_a = text_a.strip()
    norm_b = text_b.strip()
    identical = norm_a == norm_b
    similarity = round(difflib.SequenceMatcher(None, norm_a, norm_b).ratio(), 4)

    lines_a = norm_a.splitlines()
    lines_b = norm_b.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            lines_a,
            lines_b,
            fromfile=label_a,
            tofile=label_b,
            lineterm="",
            n=1,
        )
    )

    added_lines = sum(
        1 for line in diff_lines if line.startswith("+") and not line.startswith("+++")
    )
    removed_lines = sum(
        1 for line in diff_lines if line.startswith("-") and not line.startswith("---")
    )

    truncated = False
    excerpt_lines = diff_lines
    if len(diff_lines) > max_diff_lines:
        excerpt_lines = diff_lines[:max_diff_lines]
        truncated = True

    return {
        "identical": identical,
        "similarity_ratio": similarity,
        "char_count_a": len(norm_a),
        "char_count_b": len(norm_b),
        "char_diff": len(norm_b) - len(norm_a),
        "added_lines": added_lines,
        "removed_lines": removed_lines,
        "diff_excerpt": "\n".join(excerpt_lines),
        "diff_truncated": truncated,
    }


def _format_num(value: float | int | None, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def _format_status(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "N/A"
    if entry.get("status") == "skipped":
        return "スキップ"
    if not entry.get("anomaly_detected"):
        return "正常"
    detected = ", ".join(entry.get("detected_anomalies") or [])
    if entry.get("retried"):
        if entry.get("retry_resolved"):
            return f"異常({detected})→リトライ解消"
        remaining = ", ".join(entry.get("remaining_anomalies") or [])
        return f"異常({detected})→リトライ未解消({remaining})"
    return f"異常({detected})"


def render_compare_markdown(compare_report: dict[str, Any]) -> str:
    """Render comparison report dict into Japanese Markdown."""
    models: list[str] = list(compare_report["models"])
    model_a = models[0]
    model_b = models[1]
    summaries: dict[str, dict[str, Any]] = compare_report["model_summaries"]
    sum_a = summaries[model_a]
    sum_b = summaries[model_b]

    lines: list[str] = [
        "# Strata OCR モデル比較レポート",
        "",
        f"- 生成日時 (UTC): `{compare_report['generated_at']}`",
        f"- 入力フォルダ: `{compare_report['input_dir']}`",
        f"- 出力フォルダ: `{compare_report['output_dir']}`",
        f"- 比較モデル: `{model_a}` vs `{model_b}`",
        "",
        "## 1. モデル別サマリー指標",
        "",
        f"| 指標 | {model_a} | {model_b} |",
        "| --- | ---: | ---: |",
        f"| 対象画像数 | {sum_a['total_images']} | {sum_b['total_images']} |",
        f"| 処理件数 / スキップ件数 | {sum_a['processed_count']} / {sum_a['skipped_count']} | {sum_b['processed_count']} / {sum_b['skipped_count']} |",
        f"| 総処理時間 (秒) | {sum_a['total_elapsed_seconds']:.2f} | {sum_b['total_elapsed_seconds']:.2f} |",
        f"| 1枚あたり平均秒数 (秒/枚) | {sum_a['avg_seconds_per_image']:.2f} | {sum_b['avg_seconds_per_image']:.2f} |",
        f"| 総出力文字数 | {sum_a['total_chars']} | {sum_b['total_chars']} |",
        f"| 平均文字数/秒 (chars/s) | {sum_a['avg_chars_per_second']:.2f} | {sum_b['avg_chars_per_second']:.2f} |",
        f"| 総生成トークン数 | {_format_num(sum_a['total_completion_tokens'])} | {_format_num(sum_b['total_completion_tokens'])} |",
        f"| 平均生成速度 (tok/s) | {_format_num(sum_a['avg_tokens_per_second'])} | {_format_num(sum_b['avg_tokens_per_second'])} |",
        f"| 異常検出件数 | {sum_a['anomaly_detected_count']} | {sum_b['anomaly_detected_count']} |",
        f"| リトライ件数 | {sum_a['retried_count']} | {sum_b['retried_count']} |",
        f"| リトライ解消件数 | {sum_a['retry_resolved_count']} | {sum_b['retry_resolved_count']} |",
        f"| リトライ後未解消件数 | {sum_a['unresolved_after_retry_count']} | {sum_b['unresolved_after_retry_count']} |",
        "",
        "## 2. 画像ごとの結果一覧",
        "",
        f"| 画像 | {model_a} 秒数 | {model_a} 文字数 | {model_a} tok/s | {model_a} 判定 | {model_b} 秒数 | {model_b} 文字数 | {model_b} tok/s | {model_b} 判定 | 類似度 | 差分行(+/-) |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]

    for item in compare_report["per_image"]:
        res_a = item["models"].get(model_a) or {}
        res_b = item["models"].get(model_b) or {}
        diff = item["diff"]
        sim_pct = f"{diff['similarity_ratio'] * 100:.1f}%"
        diff_stat = f"+{diff['added_lines']}/-{diff['removed_lines']}"
        lines.append(
            f"| {item['image']} "
            f"| {_format_num(res_a.get('elapsed_seconds'))} "
            f"| {_format_num(res_a.get('char_count'))} "
            f"| {_format_num(res_a.get('tokens_per_second'))} "
            f"| {_format_status(res_a)} "
            f"| {_format_num(res_b.get('elapsed_seconds'))} "
            f"| {_format_num(res_b.get('char_count'))} "
            f"| {_format_num(res_b.get('tokens_per_second'))} "
            f"| {_format_status(res_b)} "
            f"| {sim_pct} "
            f"| {diff_stat} |"
        )

    lines.extend(["", "## 3. 出力テキスト差分サマリー", ""])

    for item in compare_report["per_image"]:
        diff = item["diff"]
        lines.append(f"### {item['image']}")
        lines.append("")
        if diff["identical"]:
            lines.append(
                f"- 差分なし（完全一致、文字数: {diff['char_count_a']} 文字）"
            )
            lines.append("")
        else:
            lines.append(
                f"- 類似度: {diff['similarity_ratio'] * 100:.1f}% / "
                f"文字数: `{model_a}`={diff['char_count_a']}文字, "
                f"`{model_b}`={diff['char_count_b']}文字 "
                f"(差 {diff['char_diff']:+d}文字) / "
                f"差分行: +{diff['added_lines']} / -{diff['removed_lines']}"
            )
            if diff["diff_excerpt"]:
                lines.append("")
                lines.append("```diff")
                lines.append(diff["diff_excerpt"])
                if diff["diff_truncated"]:
                    lines.append("... (差分が長いため省略)")
                lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_compare_pipeline(
    config: CompareRunConfig,
    server_manager: StrataServerManager | None = None,
    ocr_client: OpenAICompatibleOcrClient | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run OCR sequentially on both models and write compare_report.{json,md}."""
    if len(config.models) != 2:
        raise ValueError("比較実験は2つのモデルを指定する必要があります。")
    for m in config.models:
        if m not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise ValueError(f"未対応のモデルです: {m!r} (対応モデル: {supported})")

    log = logger or logging.getLogger("strata_ocr")
    input_dir = Path(config.input_dir).resolve()
    output_root = Path(config.output_dir or config.input_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    owns_manager = server_manager is None
    owns_client = ocr_client is None
    manager = server_manager or StrataServerManager(
        api_base=config.api_base,
        strata_bin=config.strata_bin,
        startup_timeout=config.startup_timeout,
        api_key=config.api_key,
        log_dir=output_root,
        logger=log,
    )
    client = ocr_client or OpenAICompatibleOcrClient(
        api_base=config.api_base,
        api_key=config.api_key,
        request_timeout=config.request_timeout,
    )

    model_reports: dict[str, dict[str, Any]] = {}
    try:
        for model_name in config.models:
            log.info("=== モデル比較実行開始: %s ===", model_name)
            model_out_dir = output_root / model_name
            run_cfg = OcrRunConfig(
                input_dir=input_dir,
                output_dir=model_out_dir,
                model=model_name,
                api_base=config.api_base,
                api_model=config.api_model,
                api_key=config.api_key,
                strata_bin=config.strata_bin,
                no_launch=config.no_launch,
                overwrite=config.overwrite,
                no_merge=config.no_merge,
                max_edge=config.max_edge,
                image_format=config.image_format,
                jpeg_quality=config.jpeg_quality,
                max_tokens=config.max_tokens,
                startup_timeout=config.startup_timeout,
                request_timeout=config.request_timeout,
                recursive=config.recursive,
            )
            model_reports[model_name] = run_ocr_pipeline(
                config=run_cfg,
                server_manager=manager,
                ocr_client=client,
                logger=log,
            )

        model_a, model_b = config.models[0], config.models[1]
        by_image_a = {r["image"]: r for r in model_reports[model_a]["results"]}
        by_image_b = {r["image"]: r for r in model_reports[model_b]["results"]}

        ordered_images: list[str] = []
        seen: set[str] = set()
        for r in model_reports[model_a]["results"] + model_reports[model_b]["results"]:
            name = r["image"]
            if name not in seen:
                seen.add(name)
                ordered_images.append(name)

        per_image: list[dict[str, Any]] = []
        for image_name in ordered_images:
            res_a = by_image_a.get(image_name)
            res_b = by_image_b.get(image_name)

            text_a = ""
            if res_a and res_a.get("txt_path"):
                p_a = Path(res_a["txt_path"])
                if p_a.exists():
                    text_a = p_a.read_text(encoding="utf-8")

            text_b = ""
            if res_b and res_b.get("txt_path"):
                p_b = Path(res_b["txt_path"])
                if p_b.exists():
                    text_b = p_b.read_text(encoding="utf-8")

            diff_summary = compute_text_diff_summary(
                text_a=text_a,
                text_b=text_b,
                label_a=model_a,
                label_b=model_b,
            )
            per_image.append(
                {
                    "image": image_name,
                    "models": {
                        model_a: res_a,
                        model_b: res_b,
                    },
                    "diff": diff_summary,
                }
            )

        compare_report: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_dir": str(input_dir),
            "output_dir": str(output_root),
            "models": list(config.models),
            "model_output_dirs": {
                m: model_reports[m]["output_dir"] for m in config.models
            },
            "model_summaries": {
                m: model_reports[m]["summary"] for m in config.models
            },
            "per_image": per_image,
        }

        json_path = output_root / "compare_report.json"
        md_path = output_root / "compare_report.md"

        json_path.write_text(
            json.dumps(compare_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(
            render_compare_markdown(compare_report),
            encoding="utf-8",
        )

        log.info("比較レポート (JSON) を出力しました: %s", json_path)
        log.info("比較レポート (Markdown) を出力しました: %s", md_path)
        return compare_report
    finally:
        if owns_client:
            client.close()
        if owns_manager:
            manager.stop_managed_process()
            manager.close()
