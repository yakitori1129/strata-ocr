"""Unit tests for OpenCC s2t -> t2jp normalization and anomaly detection."""

from __future__ import annotations

from strata_ocr.postprocess import (
    detect_anomalies,
    find_remaining_simplified_chars,
    normalize_text,
)


def test_normalize_text_runs_s2t_then_t2jp_in_order() -> None:
    call_order: list[str] = []

    class FakeS2T:
        def convert(self, text: str) -> str:
            call_order.append("s2t")
            return f"S2T({text})"

    class FakeT2JP:
        def convert(self, text: str) -> str:
            call_order.append("t2jp")
            assert text.startswith("S2T(")
            return "日本語変換後"

    out, changed = normalize_text(
        "```text\n简体中文\n```",
        s2t_converter=FakeS2T(),
        t2jp_converter=FakeT2JP(),
    )
    assert call_order == ["s2t", "t2jp"]
    assert out == "日本語変換後"
    assert changed is True


def test_opencc_real_s2t_then_t2jp_converts_to_japanese_kanji() -> None:
    raw = "简体字读书学习说明电脑页面"
    out, changed = normalize_text(raw)
    assert changed is True
    assert out == "簡体字読書学習説明電脳頁面"
    assert detect_anomalies(out) == []


def test_detect_anomalies_empty_output() -> None:
    anomalies = detect_anomalies("   \n\t  ")
    assert [a.type for a in anomalies] == ["empty_output"]


def test_detect_anomalies_repetition_collapse() -> None:
    collapsed_phrase = "これはテストです。" * 10
    anomalies = detect_anomalies(collapsed_phrase)
    assert [a.type for a in anomalies] == ["repetition_collapse"]

    collapsed_lines = "\n".join(["同じ行が無限に出力される現象"] * 6)
    anomalies2 = detect_anomalies(collapsed_lines)
    assert [a.type for a in anomalies2] == ["repetition_collapse"]

    collapsed_short = "あいう" * 15
    anomalies3 = detect_anomalies(collapsed_short)
    assert [a.type for a in anomalies3] == ["repetition_collapse"]


def test_detect_anomalies_ignores_legitimate_japanese_leaders() -> None:
    toc_text = (
        "第1章 はじめに ・・・・・・・・・・・・・・・・・・・・・・・・ 12\n"
        "第2章 概要 ……….................................... 24\n"
        "──────────────────────────────\n"
        "第3章 まとめ ———————————————————————— 48\n"
        "すごいーーー！！\n"
    )
    assert detect_anomalies(toc_text) == []


def test_detect_anomalies_remaining_simplified_chinese() -> None:
    # Characters that remain outside JIS X 0213 / CP932 even after OpenCC or via raw leakage
    text = "本書の内容は偷と乒乓について詳しく述べている。"
    remaining = find_remaining_simplified_chars(text)
    assert "偷" in remaining
    assert "乒" in remaining
    anomalies = detect_anomalies(text)
    assert [a.type for a in anomalies] == ["remaining_simplified_chinese"]
    assert anomalies[0].details["count"] >= 2

    # Unconverted raw simplified characters must also be detected
    raw_simplified = "这是一本关于中文简体的书，他们说电脑页面很重要。"
    raw_anomalies = detect_anomalies(raw_simplified)
    assert "remaining_simplified_chinese" in [a.type for a in raw_anomalies]


def test_normal_japanese_book_text_with_rare_kanji_has_no_anomalies() -> None:
    japanese = (
        "森鷗外や夏目漱石の文体に見られる鬱蒼とした描写、凜とした空気感、"
        "剝離した装丁の修復について、図書館の資料を参照して解説する。"
        "日本の新字体（学・体・国・発・対・実・読・説・書）はすべて正常とみなす。"
    )
    normalized, _ = normalize_text(japanese)
    assert detect_anomalies(normalized) == []
