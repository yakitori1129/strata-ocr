"""Unit tests for CLI argument parsing and Windows batch file integrity."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from strata_ocr.cli import build_parser, main
from strata_ocr.config import DEFAULT_MAX_EDGE, DEFAULT_MODEL

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_parser_defaults_and_flags(tmp_path: Path) -> None:
    parser = build_parser()

    args_default = parser.parse_args(["ocr", str(tmp_path)])
    assert args_default.command == "ocr"
    assert args_default.model == DEFAULT_MODEL
    assert args_default.no_launch is False
    assert args_default.overwrite is False
    assert args_default.no_merge is False
    assert args_default.max_edge == DEFAULT_MAX_EDGE

    args_custom = parser.parse_args(
        [
            "ocr",
            str(tmp_path),
            "--model",
            "iq3_xxs",
            "--no-launch",
            "--overwrite",
            "--no-merge",
            "--max-edge",
            "1600",
        ]
    )
    assert args_custom.model == "iq3_xxs"
    assert args_custom.no_launch is True
    assert args_custom.overwrite is True
    assert args_custom.no_merge is True
    assert args_custom.max_edge == 1600

    args_cmp = parser.parse_args(["compare", str(tmp_path), "-o", str(tmp_path / "out")])
    assert args_cmp.command == "compare"
    assert args_cmp.output_dir == tmp_path / "out"


def test_cli_main_dispatches_ocr_and_compare(tmp_path: Path) -> None:
    with patch("strata_ocr.cli.run_ocr_pipeline") as mock_ocr:
        rc = main(["ocr", str(tmp_path), "--model", "iq3_xxs", "--no-launch"])
        assert rc == 0
        cfg = mock_ocr.call_args.args[0]
        assert cfg.model == "iq3_xxs"
        assert cfg.no_launch is True

    with patch("strata_ocr.cli.run_compare_pipeline") as mock_cmp:
        rc2 = main(["compare", str(tmp_path)])
        assert rc2 == 0
        cfg2 = mock_cmp.call_args.args[0]
        assert cfg2.models == ("ud-iq3_xxs", "iq3_xxs")


def test_windows_batch_files_utf8_crlf_and_required_features() -> None:
    run_ocr_bat = REPO_ROOT / "run_ocr.bat"
    run_compare_bat = REPO_ROOT / "run_compare.bat"

    assert run_ocr_bat.is_file()
    assert run_compare_bat.is_file()

    for bat_path in (run_ocr_bat, run_compare_bat):
        raw = bat_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{bat_path.name} must not have UTF-8 BOM"
        assert b"\r\n" in raw, f"{bat_path.name} must use CRLF line endings"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{bat_path.name} has bare LF"

        text = raw.decode("utf-8")
        assert "chcp 65001" in text
        assert r".venv\Scripts\python.exe" in text
        assert "FolderBrowserDialog" in text
        assert "%~1" in text
        assert "pause" in text.lower()

    ocr_text = run_ocr_bat.read_text(encoding="utf-8")
    assert "ud-iq3_xxs" in ocr_text
    assert "iq3_xxs" in ocr_text
    assert "--no-launch" in ocr_text
    assert "-m strata_ocr ocr" in ocr_text

    compare_text = run_compare_bat.read_text(encoding="utf-8")
    assert "-m strata_ocr compare" in compare_text
    assert "compare_report.md" in compare_text
