"""Text normalization (OpenCC s2t -> t2jp) and OCR anomaly detection."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol


class _ConverterProtocol(Protocol):
    def convert(self, text: str) -> str: ...


_CODE_FENCE_RE = re.compile(
    r"^```[a-zA-Z0-9_-]*[ \t]*\n([\s\S]*?)\n```$"
)
_PHRASE_REPEAT_INLINE_RE = re.compile(r"([^\n]{4,80}?)\1{4,}")
_PHRASE_REPEAT_MULTILINE_RE = re.compile(r"(.{10,120}?)\1{3,}", re.DOTALL)
_SHORT_TOKEN_REPEAT_RE = re.compile(r"([^\s]{2,3}?)\1{9,}")
_SINGLE_CHAR_REPEAT_RE = re.compile(
    r"([A-Za-z\u3041-\u3096\u30A1-\u30FA\u4E00-\u9FFF])\1{19,}"
)
_MEANINGFUL_CHAR_RE = re.compile(
    r"[A-Za-z\u3041-\u3096\u30A1-\u30FA\u4E00-\u9FFF]"
)


def _create_opencc_converter(config_name: str) -> Any:
    from opencc import OpenCC

    try:
        return OpenCC(config_name)
    except Exception:
        return OpenCC(f"{config_name}.json")


@lru_cache(maxsize=1)
def _get_s2t_converter() -> Any:
    return _create_opencc_converter("s2t")


@lru_cache(maxsize=1)
def _get_t2jp_converter() -> Any:
    return _create_opencc_converter("t2jp")


def _can_encode(ch: str, encoding: str) -> bool:
    try:
        ch.encode(encoding)
        return True
    except UnicodeEncodeError:
        return False


@lru_cache(maxsize=1)
def _simplified_only_chars() -> frozenset[str]:
    """Return Simplified Chinese characters outside Japanese JIS X 0213 / CP932.

    Includes CJK unified ideographs encodable in GB2312 (Simplified Chinese standard)
    that cannot be encoded in Shift_JIS_2004 (JIS X 0213:2004) or CP932.
    """
    chars: set[str] = set()
    for start, end in ((0x3400, 0x4DBF), (0x4E00, 0x9FFF)):
        for cp in range(start, end + 1):
            ch = chr(cp)
            if _can_encode(ch, "gb2312") and not (
                _can_encode(ch, "shift_jis_2004") or _can_encode(ch, "cp932")
            ):
                chars.add(ch)
    return frozenset(chars)


def strip_wrapping_code_fence(text: str) -> str:
    """Strip a single outer Markdown code fence if the entire output is wrapped in it."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if not match:
        return stripped
    inner = match.group(1)
    if "\n```" in inner:
        return stripped
    return inner.strip()


def normalize_text(
    text: str,
    s2t_converter: _ConverterProtocol | None = None,
    t2jp_converter: _ConverterProtocol | None = None,
) -> tuple[str, bool]:
    """Normalize line endings, strip wrapping fence, and run OpenCC s2t -> t2jp.

    Returns (normalized_text, opencc_changed).
    """
    unified = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = strip_wrapping_code_fence(unified)
    if not cleaned:
        return "", False

    s2t = s2t_converter or _get_s2t_converter()
    t2jp = t2jp_converter or _get_t2jp_converter()

    traditional = s2t.convert(cleaned)
    japanese = t2jp.convert(traditional)
    normalized = japanese.strip()
    return normalized, (normalized != cleaned)


def find_remaining_simplified_chars(text: str) -> list[str]:
    """Return unique Simplified-only characters remaining in `text` in order."""
    simplified_set = _simplified_only_chars()
    seen: set[str] = set()
    found: list[str] = []
    for ch in text:
        if ch in simplified_set and ch not in seen:
            seen.add(ch)
            found.append(ch)
    return found


def _is_meaningful_unit(unit: str) -> bool:
    """Return True if unit contains at least one Kanji, Kana, or Latin letter."""
    return bool(_MEANINGFUL_CHAR_RE.search(unit))


def detect_repetition_collapse(text: str) -> dict[str, Any] | None:
    """Detect degenerate repetition collapse while avoiding false positives on leaders."""
    for match in _PHRASE_REPEAT_INLINE_RE.finditer(text):
        unit = match.group(1)
        if _is_meaningful_unit(unit):
            count = len(match.group(0)) // len(unit)
            return {
                "kind": "consecutive_phrase",
                "sample": unit[:40],
                "repeat_count": count,
            }

    for match in _PHRASE_REPEAT_MULTILINE_RE.finditer(text):
        unit = match.group(1)
        if _is_meaningful_unit(unit):
            count = len(match.group(0)) // len(unit)
            return {
                "kind": "consecutive_multiline_phrase",
                "sample": unit.replace("\n", "\\n")[:40],
                "repeat_count": count,
            }

    for match in _SHORT_TOKEN_REPEAT_RE.finditer(text):
        unit = match.group(1)
        if _is_meaningful_unit(unit):
            count = len(match.group(0)) // len(unit)
            return {
                "kind": "consecutive_short_token",
                "sample": unit,
                "repeat_count": count,
            }

    for match in _SINGLE_CHAR_REPEAT_RE.finditer(text):
        return {
            "kind": "consecutive_char",
            "sample": match.group(1),
            "repeat_count": len(match.group(0)),
        }

    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not non_empty_lines:
        return None

    run_count = 1
    for prev, curr in zip(non_empty_lines, non_empty_lines[1:]):
        if curr == prev and len(curr) >= 4 and _is_meaningful_unit(curr):
            run_count += 1
            if run_count >= 4:
                return {
                    "kind": "consecutive_lines",
                    "sample": curr[:40],
                    "repeat_count": run_count,
                }
        else:
            run_count = 1

    if len(non_empty_lines) >= 8:
        counts = Counter(
            line
            for line in non_empty_lines
            if len(line) >= 4 and _is_meaningful_unit(line)
        )
        if counts:
            top_line, top_count = counts.most_common(1)[0]
            ratio = top_count / len(non_empty_lines)
            if top_count >= 5 and ratio >= 0.5:
                return {
                    "kind": "dominant_line",
                    "sample": top_line[:40],
                    "repeat_count": top_count,
                    "ratio": round(ratio, 3),
                }

    return None


@dataclass(frozen=True)
class Anomaly:
    """Detected post-OCR anomaly."""

    type: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def detect_anomalies(text: str) -> list[Anomaly]:
    """Inspect postprocessed OCR text for emptiness, repetition collapse, or Simplified Chinese."""
    if not text.strip():
        return [
            Anomaly(
                type="empty_output",
                message="出力が空です",
                details={},
            )
        ]

    anomalies: list[Anomaly] = []

    collapse = detect_repetition_collapse(text)
    if collapse is not None:
        anomalies.append(
            Anomaly(
                type="repetition_collapse",
                message=(
                    f"同一フレーズの繰り返し崩壊を検出 "
                    f"(kind={collapse['kind']}, sample={collapse['sample']!r})"
                ),
                details=collapse,
            )
        )

    simplified = find_remaining_simplified_chars(text)
    if simplified:
        anomalies.append(
            Anomaly(
                type="remaining_simplified_chinese",
                message=(
                    f"OpenCC変換後も簡体字が残存しています "
                    f"({len(simplified)}種類: {''.join(simplified[:10])})"
                ),
                details={
                    "count": len(simplified),
                    "samples": simplified[:20],
                },
            )
        )

    return anomalies
