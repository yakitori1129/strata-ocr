"""Strata server lifecycle management and health check utilities."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx

from .config import (
    DEFAULT_API_BASE,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_STARTUP_TIMEOUT,
    build_strata_launch_command,
)


class StrataLaunchError(RuntimeError):
    """Raised when Strata fails to start, crashes, or fails health checks."""


def _normalize_model_token(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def _is_ud_model_id(model_id: str) -> bool:
    norm = _normalize_model_token(model_id)
    return "ud-iq3-xxs" in norm or "ud-iq3" in norm


def _is_plain_iq3_model_id(model_id: str) -> bool:
    norm = _normalize_model_token(model_id)
    return ("iq3-xxs" in norm or "gsq-rco" in norm) and not _is_ud_model_id(norm)


def is_expected_model_id(returned_ids: Sequence[str], expected_model: str) -> bool:
    """Return True if any returned /v1/models ID explicitly matches expected_model."""
    if not returned_ids:
        return False
    if expected_model == "ud-iq3_xxs":
        return any(_is_ud_model_id(mid) for mid in returned_ids)
    if expected_model == "iq3_xxs":
        return any(_is_plain_iq3_model_id(mid) for mid in returned_ids)
    return False


def is_mismatched_model_ids(returned_ids: Sequence[str], expected_model: str) -> bool:
    """Return True if /v1/models clearly reports the opposite model still running."""
    if not returned_ids:
        return False
    if expected_model == "iq3_xxs":
        has_ud = any(_is_ud_model_id(mid) for mid in returned_ids)
        has_plain = any(_is_plain_iq3_model_id(mid) for mid in returned_ids)
        return has_ud and not has_plain
    if expected_model == "ud-iq3_xxs":
        has_ud = any(_is_ud_model_id(mid) for mid in returned_ids)
        has_plain = any(_is_plain_iq3_model_id(mid) for mid in returned_ids)
        return has_plain and not has_ud
    return False


def _read_log_tail(log_path: Path | None, max_lines: int = 30) -> str:
    if log_path is None or not log_path.exists():
        return ""
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            tail = deque(fh, maxlen=max_lines)
        return "".join(tail).strip()
    except OSError:
        return ""


class StrataServerManager:
    """Manage starting, switching, and health-checking the local Strata LLM server."""

    def __init__(
        self,
        api_base: str = DEFAULT_API_BASE,
        strata_bin: str = "strata",
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        restart_grace_seconds: float = 2.0,
        api_key: str | None = None,
        log_dir: Path | None = None,
        popen_factory: Callable[..., Any] | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.strata_bin = strata_bin
        self.startup_timeout = startup_timeout
        self.poll_interval = poll_interval
        self.restart_grace_seconds = restart_grace_seconds
        self.api_key = api_key
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._popen_factory = popen_factory or subprocess.Popen
        self._external_http_client = http_client
        self._owned_http_client: httpx.Client | None = None
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self.logger = logger or logging.getLogger(__name__)
        self._process: Any | None = None
        self._last_log_path: Path | None = None

    def _get_http_client(self) -> httpx.Client:
        if self._external_http_client is not None:
            return self._external_http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(timeout=5.0)
        return self._owned_http_client

    def close(self) -> None:
        """Close internally created HTTP client resources."""
        if self._owned_http_client is not None:
            self._owned_http_client.close()
            self._owned_http_client = None

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def check_health(self) -> tuple[bool, list[str]]:
        """Query OpenAI-compatible GET /models and return (healthy, model_ids)."""
        url = f"{self.api_base}/models"
        client = self._get_http_client()
        try:
            resp = client.get(url, headers=self._headers(), timeout=5.0)
        except httpx.HTTPError:
            return False, []

        if resp.status_code != 200:
            return False, []

        try:
            payload = resp.json()
        except ValueError:
            return False, []

        if not isinstance(payload, dict):
            return False, []

        data = payload.get("data")
        if not isinstance(data, list):
            return True, []

        model_ids: list[str] = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                model_ids.append(item["id"])
        return True, model_ids

    def stop_managed_process(self) -> None:
        """Stop any still-running child process previously launched by this manager."""
        proc = self._process
        if proc is None:
            return
        try:
            if proc.poll() is None:
                self.logger.info("既存の Strata 子プロセスを終了しています...")
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        except Exception as exc:  # pragma: no cover - defensive cleanup
            self.logger.debug("Strata 子プロセス終了時の例外を無視: %s", exc)
        finally:
            self._process = None

    def _create_log_file(self, model: str) -> tuple[Path, Any]:
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"strata_launch_{model}.log"
            fh = log_path.open("w", encoding="utf-8", errors="replace")
            return log_path, fh

        fd, raw_path = tempfile.mkstemp(
            prefix=f"strata_launch_{model}_", suffix=".log"
        )
        log_path = Path(raw_path)
        fh = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
        return log_path, fh

    def launch_and_wait(self, model: str) -> str | None:
        """Launch Strata for `model` and wait until OpenAI API /models responds."""
        was_healthy, _ = self.check_health()
        self.stop_managed_process()

        resolved_bin = shutil.which(self.strata_bin) or self.strata_bin
        cmd = build_strata_launch_command(model=model, strata_bin=resolved_bin)
        self.logger.info("Strata を起動しています: %s", " ".join(cmd))

        log_path, log_fp = self._create_log_file(model)
        self._last_log_path = log_path

        try:
            proc = self._popen_factory(
                cmd,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            log_fp.close()
            raise StrataLaunchError(
                f"Strata コマンドの起動に失敗しました ({resolved_bin}): {exc}"
            ) from exc

        # Close parent handle so child owns the descriptor cleanly and log stays readable
        log_fp.close()
        self._process = proc

        start_time = self._monotonic()
        self.logger.info(
            "OpenAI 互換 API (%s) の応答待機中 (最大 %.0f 秒)...",
            self.api_base,
            self.startup_timeout,
        )

        while True:
            rc = proc.poll()
            if rc is not None and rc != 0:
                tail = _read_log_tail(log_path)
                detail = f"\n--- Strata ログ末尾 ---\n{tail}" if tail else ""
                raise StrataLaunchError(
                    f"Strata の起動コマンドが終了コード {rc} で異常終了しました: "
                    f"{' '.join(cmd)}{detail}"
                )

            healthy, returned_ids = self.check_health()
            elapsed = self._monotonic() - start_time

            if healthy:
                if is_mismatched_model_ids(returned_ids, model):
                    self.logger.info(
                        "旧モデル (%s) の終了・切替を待機中...",
                        ", ".join(returned_ids),
                    )
                elif (
                    was_healthy
                    and elapsed < self.restart_grace_seconds
                    and not is_expected_model_id(returned_ids, model)
                ):
                    self.logger.debug(
                        "再起動直後のため反映待機中 (elapsed=%.2fs, models=%s)",
                        elapsed,
                        returned_ids,
                    )
                else:
                    served_model = returned_ids[0] if returned_ids else None
                    self.logger.info(
                        "Strata API 応答確認完了 (%.1f 秒, モデル: %s)",
                        elapsed,
                        served_model or model,
                    )
                    return served_model

            if elapsed >= self.startup_timeout:
                tail = _read_log_tail(log_path)
                detail = f"\n--- Strata ログ末尾 ---\n{tail}" if tail else ""
                raise StrataLaunchError(
                    f"Strata API ({self.api_base}) が {self.startup_timeout:.0f} 秒以内に"
                    f"応答しませんでした。{detail}"
                )

            self._sleep(self.poll_interval)

    def check_existing_server(self, timeout: float = 10.0) -> str | None:
        """Verify an already-running Strata server (--no-launch) is reachable."""
        start_time = self._monotonic()
        while True:
            healthy, returned_ids = self.check_health()
            if healthy:
                served_model = returned_ids[0] if returned_ids else None
                self.logger.info(
                    "既存の Strata API (%s) に接続しました (モデル: %s)",
                    self.api_base,
                    served_model or "unknown",
                )
                return served_model

            if self._monotonic() - start_time >= timeout:
                raise StrataLaunchError(
                    f"--no-launch が指定されましたが、既存の Strata API ({self.api_base}) "
                    "に接続できませんでした。サーバーが起動しているか確認してください。"
                )
            self._sleep(min(self.poll_interval, 1.0))
