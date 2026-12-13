"""Serial Japanese OCR processing pipeline with OpenCC normalization and 1-time retry."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_API_BASE,
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_EDGE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_STARTUP_TIMEOUT,
    SUPPORTED_MODELS,
)
from .image_utils import discover_images, natural_sort_key, preprocess_image
from .ocr_client import (
    INITIAL_SAMPLING,
    INITIAL_USER_PROMPT,
    RETRY_SAMPLING,
    OcrCompletionResult,
    OpenAICompatibleOcrClient,
    build_retry_user_prompt,
)
from .postprocess import Anomaly, detect_anomalies, normalize_text
from .strata_manager import StrataServerManager


@dataclass
class OcrRunConfig:
    """Configuration for a single-model OCR run."""

    input_dir: Path
    output_dir: Path | None = None
    model: str = DEFAULT_MODEL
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


def merge_txt_files(
    output_dir: Path,
    merged_filename: str = "merged.md",
    recursive: bool = False,
) -> Path | None:
    """Merge all .txt files in `output_dir` in natural filename order into Markdown."""
    out_root = Path(output_dir).resolve()
    txt_files = [
        p
        for p in (out_root.rglob("*.txt") if recursive else out_root.glob("*.txt"))
        if p.is_file()
    ]
    if not txt_files:
        return None

    txt_files.sort(key=lambda p: natural_sort_key(p.relative_to(out_root).as_posix()))

    sections: list[str] = []
    for txt_path in txt_files:
        rel = txt_path.relative_to(out_root)
        heading = rel.with_suffix("").as_posix()
        content = txt_path.read_text(encoding="utf-8").strip()
        sections.append(f"## {heading}\n\n{content}")

    merged_path = out_root / merged_filename
    merged_body = "\n\n".join(sections) + "\n"
    merged_path.write_text(merged_body, encoding="utf-8")
    return merged_path


def _anomaly_sort_score(anomalies: list[Anomaly], text: str) -> tuple[int, int, int, int]:
    """Lower tuple is better when choosing between initial and retry attempts."""
    types = {a.type for a in anomalies}
    is_empty = 1 if ("empty_output" in types or not text.strip()) else 0
    has_collapse = 1 if "repetition_collapse" in types else 0
    simplified_count = 0
    for a in anomalies:
        if a.type == "remaining_simplified_chinese":
            simplified_count = int(a.details.get("count", 1))
    return (is_empty, has_collapse, len(anomalies), simplified_count)


def _should_select_retry(
    initial_text: str,
    initial_anomalies: list[Anomaly],
    retry_text: str,
    retry_anomalies: list[Anomaly],
) -> bool:
    if not retry_anomalies:
        return True
    if not initial_text.strip() and retry_text.strip():
        return True
    return _anomaly_sort_score(retry_anomalies, retry_text) < _anomaly_sort_score(
        initial_anomalies, initial_text
    )


def _format_anomaly_details(anomalies: list[Anomaly]) -> list[dict[str, Any]]:
    return [
        {
            "type": a.type,
            "message": a.message,
            "details": a.details,
        }
        for a in anomalies
    ]


def run_ocr_pipeline(
    config: OcrRunConfig,
    server_manager: StrataServerManager | None = None,
    ocr_client: OpenAICompatibleOcrClient | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run serial Japanese OCR over `config.input_dir` and write outputs + report.json."""
    if config.model not in SUPPORTED_MODELS:
        supported = ", ".join(SUPPORTED_MODELS)
        raise ValueError(
            f"未対応のモデルです: {config.model!r} (対応モデル: {supported})"
        )

    log = logger or logging.getLogger("strata_ocr")
    input_dir = Path(config.input_dir).resolve()
    output_dir = Path(config.output_dir or config.input_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    exclude_dirs: list[Path] = []
    if output_dir != input_dir and input_dir in output_dir.parents:
        exclude_dirs.append(output_dir)

    images = discover_images(
        input_dir=input_dir,
        recursive=config.recursive,
        exclude_dirs=exclude_dirs,
    )

    if not images:
        log.warning("対象画像が見つかりませんでした: %s", input_dir)

    pending_targets = [
        img
        for img in images
        if config.overwrite
        or not (output_dir / img.resolve().relative_to(input_dir).with_suffix(".txt")).exists()
    ]

    owns_manager = server_manager is None
    owns_client = ocr_client is None
    manager = server_manager or StrataServerManager(
        api_base=config.api_base,
        strata_bin=config.strata_bin,
        startup_timeout=config.startup_timeout,
        api_key=config.api_key,
        log_dir=output_dir,
        logger=log,
    )
    client = ocr_client or OpenAICompatibleOcrClient(
        api_base=config.api_base,
        api_key=config.api_key,
        request_timeout=config.request_timeout,
    )

    served_model: str | None = None
    try:
        if pending_targets:
            if config.no_launch:
                served_model = manager.check_existing_server()
            else:
                served_model = manager.launch_and_wait(config.model)
        else:
            log.info(
                "すべての画像に対応する .txt が既に存在するため OCR 実行をスキップします (件数: %d)",
                len(images),
            )

        effective_api_model = config.api_model or served_model or config.model

        results: list[dict[str, Any]] = []
        total_images = len(images)

        for idx, image_path in enumerate(images, start=1):
            rel_path = image_path.resolve().relative_to(input_dir)
            rel_str = rel_path.as_posix()
            txt_path = output_dir / rel_path.with_suffix(".txt")
            txt_path.parent.mkdir(parents=True, exist_ok=True)

            if txt_path.exists() and not config.overwrite:
                log.info("[%d/%d] スキップ (既存): %s", idx, total_images, rel_str)
                results.append(
                    {
                        "image": rel_str,
                        "txt_path": str(txt_path),
                        "status": "skipped",
                        "elapsed_seconds": 0.0,
                        "char_count": len(txt_path.read_text(encoding="utf-8")),
                        "chars_per_second": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "tokens_per_second": None,
                        "anomaly_detected": False,
                        "detected_anomalies": [],
                        "initial_anomaly_details": [],
                        "retried": False,
                        "retry_resolved": None,
                        "remaining_anomalies": [],
                        "remaining_anomaly_details": [],
                        "selected_attempt": 0,
                        "opencc_changed": False,
                    }
                )
                continue

            log.info("[%d/%d] OCR 処理開始: %s", idx, total_images, rel_str)
            preprocessed = preprocess_image(
                image_path=image_path,
                max_edge=config.max_edge,
                image_format=config.image_format,
                jpeg_quality=config.jpeg_quality,
            )

            attempt1: OcrCompletionResult = client.ocr_image(
                data_url=preprocessed.data_url,
                model=effective_api_model,
                user_prompt=INITIAL_USER_PROMPT,
                sampling=INITIAL_SAMPLING,
                max_tokens=config.max_tokens,
            )
            norm_text1, opencc_changed1 = normalize_text(attempt1.text)
            anomalies1 = detect_anomalies(norm_text1)

            total_elapsed = attempt1.elapsed_seconds
            prompt_tokens_list = [
                t for t in [attempt1.prompt_tokens] if t is not None
            ]
            completion_tokens_list = [
                t for t in [attempt1.completion_tokens] if t is not None
            ]

            retried = False
            retry_resolved: bool | None = None
            selected_attempt = 1
            final_text = norm_text1
            final_opencc_changed = opencc_changed1
            final_anomalies = anomalies1

            if anomalies1:
                detected_types = [a.type for a in anomalies1]
                anomaly_summary = "; ".join(a.message for a in anomalies1)
                log.warning(
                    "[RETRY] %s: 異常を検出 (種別: %s | 詳細: %s) -> "
                    "プロンプトとサンプリング設定を調整して1回だけリトライします",
                    rel_str,
                    ", ".join(detected_types),
                    anomaly_summary,
                )

                retried = True
                retry_prompt = build_retry_user_prompt(anomalies1)
                attempt2: OcrCompletionResult = client.ocr_image(
                    data_url=preprocessed.data_url,
                    model=effective_api_model,
                    user_prompt=retry_prompt,
                    sampling=RETRY_SAMPLING,
                    max_tokens=config.max_tokens,
                )
                total_elapsed += attempt2.elapsed_seconds
                if attempt2.prompt_tokens is not None:
                    prompt_tokens_list.append(attempt2.prompt_tokens)
                if attempt2.completion_tokens is not None:
                    completion_tokens_list.append(attempt2.completion_tokens)

                norm_text2, opencc_changed2 = normalize_text(attempt2.text)
                anomalies2 = detect_anomalies(norm_text2)
                retry_resolved = len(anomalies2) == 0

                if _should_select_retry(norm_text1, anomalies1, norm_text2, anomalies2):
                    selected_attempt = 2
                    final_text = norm_text2
                    final_opencc_changed = opencc_changed2
                    final_anomalies = anomalies2
                else:
                    selected_attempt = 1
                    final_text = norm_text1
                    final_opencc_changed = opencc_changed1
                    final_anomalies = anomalies1

                if retry_resolved:
                    log.info(
                        "[RETRY RESULT] %s: リトライ実施=YES | 検出異常=%s | リトライ解消=YES",
                        rel_str,
                        ", ".join(detected_types),
                    )
                else:
                    remaining_types = [a.type for a in final_anomalies]
                    log.warning(
                        "[RETRY RESULT] %s: リトライ実施=YES | 検出異常=%s | リトライ解消=NO (残存異常=%s)",
                        rel_str,
                        ", ".join(detected_types),
                        ", ".join(remaining_types),
                    )

            txt_content = (final_text + "\n") if final_text else ""
            txt_path.write_text(txt_content, encoding="utf-8")

            char_count = len(final_text)
            chars_per_second = (
                round(char_count / total_elapsed, 2) if total_elapsed > 0 else None
            )
            prompt_tokens = sum(prompt_tokens_list) if prompt_tokens_list else None
            completion_tokens = (
                sum(completion_tokens_list) if completion_tokens_list else None
            )
            tokens_per_second = (
                round(completion_tokens / total_elapsed, 2)
                if completion_tokens is not None and total_elapsed > 0
                else None
            )

            log.info(
                "[%d/%d] 完了: %s (%.2f秒, %d文字%s)",
                idx,
                total_images,
                rel_str,
                total_elapsed,
                char_count,
                f", {tokens_per_second:.1f} tok/s"
                if tokens_per_second is not None
                else "",
            )

            results.append(
                {
                    "image": rel_str,
                    "txt_path": str(txt_path),
                    "status": "processed",
                    "original_size": list(preprocessed.original_size),
                    "processed_size": list(preprocessed.processed_size),
                    "exif_transposed": preprocessed.exif_transposed,
                    "resized": preprocessed.resized,
                    "elapsed_seconds": round(total_elapsed, 4),
                    "char_count": char_count,
                    "chars_per_second": chars_per_second,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "tokens_per_second": tokens_per_second,
                    "anomaly_detected": bool(anomalies1),
                    "detected_anomalies": [a.type for a in anomalies1],
                    "initial_anomaly_details": _format_anomaly_details(anomalies1),
                    "retried": retried,
                    "retry_resolved": retry_resolved,
                    "remaining_anomalies": [a.type for a in final_anomalies],
                    "remaining_anomaly_details": _format_anomaly_details(final_anomalies),
                    "selected_attempt": selected_attempt,
                    "opencc_changed": final_opencc_changed,
                }
            )

        merged_path: Path | None = None
        if not config.no_merge:
            merged_path = merge_txt_files(
                output_dir=output_dir,
                recursive=config.recursive,
            )
            if merged_path is not None:
                log.info("結合 Markdown を生成しました: %s", merged_path)

        processed = [r for r in results if r["status"] == "processed"]
        skipped = [r for r in results if r["status"] == "skipped"]
        total_elapsed_sec = round(sum(r["elapsed_seconds"] for r in processed), 4)
        processed_count = len(processed)
        avg_sec_per_image = (
            round(total_elapsed_sec / processed_count, 4)
            if processed_count > 0
            else 0.0
        )
        total_chars = sum(r["char_count"] for r in processed)
        avg_chars_per_sec = (
            round(total_chars / total_elapsed_sec, 2)
            if total_elapsed_sec > 0
            else 0.0
        )

        token_entries = [
            r["completion_tokens"]
            for r in processed
            if r["completion_tokens"] is not None
        ]
        total_completion_tokens = sum(token_entries) if token_entries else None
        avg_tokens_per_sec = (
            round(total_completion_tokens / total_elapsed_sec, 2)
            if total_completion_tokens is not None and total_elapsed_sec > 0
            else None
        )

        anomaly_detected_count = sum(1 for r in processed if r["anomaly_detected"])
        retried_count = sum(1 for r in processed if r["retried"])
        retry_resolved_count = sum(
            1 for r in processed if r["retried"] and r["retry_resolved"] is True
        )
        unresolved_after_retry_count = sum(
            1 for r in processed if r["retried"] and r["retry_resolved"] is False
        )

        serialized_config = asdict(config)
        serialized_config["input_dir"] = str(input_dir)
        serialized_config["output_dir"] = str(output_dir)

        report: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": config.model,
            "api_model": effective_api_model,
            "api_base": config.api_base,
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
            "merged_md": str(merged_path) if merged_path is not None else None,
            "config": serialized_config,
            "summary": {
                "total_images": total_images,
                "processed_count": processed_count,
                "skipped_count": len(skipped),
                "total_elapsed_seconds": total_elapsed_sec,
                "avg_seconds_per_image": avg_sec_per_image,
                "total_chars": total_chars,
                "avg_chars_per_second": avg_chars_per_sec,
                "total_completion_tokens": total_completion_tokens,
                "avg_tokens_per_second": avg_tokens_per_sec,
                "anomaly_detected_count": anomaly_detected_count,
                "retried_count": retried_count,
                "retry_resolved_count": retry_resolved_count,
                "unresolved_after_retry_count": unresolved_after_retry_count,
            },
            "results": results,
        }

        report_path = output_dir / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        log.info("実行レポートを出力しました: %s", report_path)
        return report
    finally:
        if owns_client:
            client.close()
        if owns_manager:
            manager.stop_managed_process()
            manager.close()
