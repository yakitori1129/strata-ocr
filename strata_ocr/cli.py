"""Command-line interface for strata-ocr."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .compare import CompareRunConfig, run_compare_pipeline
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
from .pipeline import OcrRunConfig, run_ocr_pipeline
from .strata_manager import StrataLaunchError


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _configure_logging(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logger = logging.getLogger("strata_ocr")
    logger.setLevel(level)
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input_dir",
        type=Path,
        help="OCR対象の画像が含まれる入力フォルダパス",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="出力先フォルダ (省略時は入力フォルダと同じ場所、compare時はその配下にモデル別サブフォルダを作成)",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"OpenAI 互換 API のベース URL (デフォルト: {DEFAULT_API_BASE})",
    )
    parser.add_argument(
        "--api-model",
        default=None,
        help="API リクエストに送る model 名の上書き (省略時は /v1/models または選択モデル名を使用)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API キー (必要な場合のみ指定)",
    )
    parser.add_argument(
        "--strata-bin",
        default="strata",
        help="Strata 実行コマンド名またはパス (デフォルト: strata)",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Strata の自動起動をスキップし、すでに起動済みのサーバーへ接続する",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="既存の .txt 出力がある場合もスキップせず上書きする",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="全ページの .txt を自然順で結合する merged.md 生成を無効化する",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=DEFAULT_MAX_EDGE,
        help=f"リサイズ上限となる画像長辺ピクセル数 (0で無効化、デフォルト: {DEFAULT_MAX_EDGE})",
    )
    parser.add_argument(
        "--image-format",
        choices=("jpeg", "png"),
        default=DEFAULT_IMAGE_FORMAT,
        help=f"API送信時の画像エンコード形式 (デフォルト: {DEFAULT_IMAGE_FORMAT})",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=DEFAULT_JPEG_QUALITY,
        help=f"JPEG送信時の品質 1-100 (デフォルト: {DEFAULT_JPEG_QUALITY})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"1ページあたりの最大生成トークン数 (デフォルト: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=DEFAULT_STARTUP_TIMEOUT,
        help=f"Strata 起動後の API ヘルスチェック待機タイムアウト秒数 (デフォルト: {DEFAULT_STARTUP_TIMEOUT:.0f})",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=f"1画像あたりの OCR API リクエストタイムアウト秒数 (デフォルト: {DEFAULT_REQUEST_TIMEOUT:.0f})",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="サブフォルダ内の画像も再帰的に対象にする",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="詳細ログ (DEBUG) を表示する",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="strata-ocr",
        description="Strata + Qwen4-35B-A3B を使った日本語書籍・印刷物自動 OCR CLI ツール",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ocr_parser = subparsers.add_parser(
        "ocr",
        help="指定モデルでフォルダ内の画像を直列 OCR 実行する",
    )
    _add_common_options(ocr_parser)
    ocr_parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default=DEFAULT_MODEL,
        help=f"使用する Strata モデル (デフォルト: {DEFAULT_MODEL})",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="ud-iq3_xxs と iq3_xxs の両方を順番に実行し比較レポートを生成する",
    )
    _add_common_options(compare_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    _configure_stdio_utf8()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    logger = _configure_logging(verbose=args.verbose)

    try:
        if args.command == "ocr":
            cfg = OcrRunConfig(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                model=args.model,
                api_base=args.api_base,
                api_model=args.api_model,
                api_key=args.api_key,
                strata_bin=args.strata_bin,
                no_launch=args.no_launch,
                overwrite=args.overwrite,
                no_merge=args.no_merge,
                max_edge=args.max_edge,
                image_format=args.image_format,
                jpeg_quality=args.jpeg_quality,
                max_tokens=args.max_tokens,
                startup_timeout=args.startup_timeout,
                request_timeout=args.request_timeout,
                recursive=args.recursive,
            )
            run_ocr_pipeline(cfg, logger=logger)
            return 0

        if args.command == "compare":
            cfg = CompareRunConfig(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                models=SUPPORTED_MODELS,
                api_base=args.api_base,
                api_model=args.api_model,
                api_key=args.api_key,
                strata_bin=args.strata_bin,
                no_launch=args.no_launch,
                overwrite=args.overwrite,
                no_merge=args.no_merge,
                max_edge=args.max_edge,
                image_format=args.image_format,
                jpeg_quality=args.jpeg_quality,
                max_tokens=args.max_tokens,
                startup_timeout=args.startup_timeout,
                request_timeout=args.request_timeout,
                recursive=args.recursive,
            )
            run_compare_pipeline(cfg, logger=logger)
            return 0

        parser.print_help()
        return 2
    except (FileNotFoundError, ValueError, StrataLaunchError) as exc:
        logger.error("エラー: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("ユーザー操作により中断されました。")
        return 130
    except Exception as exc:
        logger.exception("予期しないエラーが発生しました: %s", exc)
        return 1
