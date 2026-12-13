"""OpenAI-compatible Vision OCR client for Strata."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import DEFAULT_API_BASE, DEFAULT_MAX_TOKENS, DEFAULT_REQUEST_TIMEOUT
from .postprocess import Anomaly

SYSTEM_PROMPT = (
    "あなたは高精度な日本語書籍・印刷物のOCRエンジンです。"
    "画像内に記載された日本語テキスト（見出し・本文・注釈・表・数字・記号）を、"
    "読める通りに一字一句忠実に文字起こししてください。"
    "出力は必ず日本の標準的な漢字（新字体）・ひらがな・カタカナを使用し、"
    "中国語の簡体字を混入させないでください。"
    "要約・翻訳・解説・Markdownのコードブロック囲みは一切付与せず、"
    "抽出したテキストのみを出力してください。"
)

INITIAL_USER_PROMPT = (
    "この画像内の日本語テキストを上から順に正確に文字起こししてください。"
    "余計な説明や前置きは不要です。"
)

INITIAL_SAMPLING: dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 0.95,
}

RETRY_SAMPLING: dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 0.9,
    "frequency_penalty": 0.35,
    "presence_penalty": 0.2,
}


def build_retry_user_prompt(anomalies: list[Anomaly]) -> str:
    """Build a corrective retry prompt tailored to the detected anomalies."""
    anomaly_types = {a.type for a in anomalies}
    hints: list[str] = [
        "前回のOCR出力で問題が検出されたため再認識してください。",
        "画像内の文字を日本の正しい表記（日本の漢字・ひらがな・カタカナ）で正確に書き起こしてください。",
    ]
    if "empty_output" in anomaly_types:
        hints.append(
            "前回の出力が空でした。画像内の見出し・本文・図表中の文字を見落とさずすべて出力してください。"
        )
    if "repetition_collapse" in anomaly_types:
        hints.append(
            "前回の出力で同一フレーズの無限繰り返しが起きました。"
            "同じ語句や行を繰り返さず、画像に書かれた内容だけを自然な区切りで1回ずつ出力してください。"
        )
    if "remaining_simplified_chinese" in anomaly_types:
        hints.append(
            "前回の出力に中国語の簡体字が混入していました。"
            "簡体字は使わず、必ず日本の書籍で使われる日本語の漢字（新字体）で出力してください。"
        )
    return "\n".join(hints)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


@dataclass(frozen=True)
class OcrCompletionResult:
    """Structured response from a single OCR chat-completions request."""

    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None
    elapsed_seconds: float


class OpenAICompatibleOcrClient:
    """HTTP client calling Strata's OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        api_base: str = DEFAULT_API_BASE,
        api_key: str | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.request_timeout = request_timeout
        self._external_http_client = http_client
        self._owned_http_client: httpx.Client | None = None

    def _get_http_client(self) -> httpx.Client:
        if self._external_http_client is not None:
            return self._external_http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(timeout=self.request_timeout)
        return self._owned_http_client

    def close(self) -> None:
        """Close internally managed httpx Client."""
        if self._owned_http_client is not None:
            self._owned_http_client.close()
            self._owned_http_client = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def ocr_image(
        self,
        data_url: str,
        model: str,
        user_prompt: str = INITIAL_USER_PROMPT,
        sampling: dict[str, Any] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> OcrCompletionResult:
        """Send one image OCR request and return raw completion text + usage metrics."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            "max_tokens": max_tokens,
        }
        for key, value in (sampling or INITIAL_SAMPLING).items():
            payload[key] = value

        url = f"{self.api_base}/chat/completions"
        client = self._get_http_client()
        start = time.monotonic()
        resp = client.post(
            url,
            headers=self._headers(),
            json=payload,
            timeout=self.request_timeout,
        )
        elapsed = time.monotonic() - start
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI API応答に choices がありません: {data}")
        choice = choices[0]
        message = choice.get("message") or {}
        raw_text = _extract_message_text(message.get("content"))

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return OcrCompletionResult(
            text=raw_text,
            model=str(data.get("model") or model),
            prompt_tokens=_optional_int(usage.get("prompt_tokens")),
            completion_tokens=_optional_int(usage.get("completion_tokens")),
            total_tokens=_optional_int(usage.get("total_tokens")),
            finish_reason=choice.get("finish_reason"),
            elapsed_seconds=elapsed,
        )
