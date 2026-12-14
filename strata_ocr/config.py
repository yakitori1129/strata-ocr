"""Configuration constants and verified Strata launch command builder."""

from __future__ import annotations

SUPPORTED_MODELS: tuple[str, ...] = ("ud-iq3_xxs", "iq3_xxs")
DEFAULT_MODEL: str = "ud-iq3_xxs"

MODEL_DESCRIPTIONS: dict[str, str] = {
    "ud-iq3_xxs": "ud-iq3_xxs (デフォルト)",
    "iq3_xxs": "iq3_xxs (ISTA-DASLab GSQ-RCO-IQ3_XXS)",
}

STRATA_FAMILY: str = "qwen4-35b-a3b"
DEFAULT_API_BASE: str = "http://127.0.0.1:8080/v1"
DEFAULT_MAX_EDGE: int = 2048
DEFAULT_MAX_TOKENS: int = 4096
DEFAULT_STARTUP_TIMEOUT: float = 300.0
DEFAULT_REQUEST_TIMEOUT: float = 300.0
DEFAULT_POLL_INTERVAL: float = 2.0
DEFAULT_IMAGE_FORMAT: str = "jpeg"
DEFAULT_JPEG_QUALITY: int = 92

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}
)


def build_strata_launch_command(model: str, strata_bin: str = "strata") -> list[str]:
    """Build the Windows-verified Strata launch command.

    Note: STRATA_* settings MUST always be passed via `--set` arguments,
    never as process environment variables.
    """
    if model not in SUPPORTED_MODELS:
        supported = ", ".join(SUPPORTED_MODELS)
        raise ValueError(
            f"Unsupported model: {model!r}. Choose one of: {supported}"
        )

    return [
        strata_bin,
        "launch",
        "--family",
        STRATA_FAMILY,
        "--model",
        model,
        "--drafting",
        "dflash2",
        "--kv",
        "int8",
        "--parallel",
        "1",
        "--context",
        "16384",
        "--vision",
        "cpu",
        "--set",
        "thinking=off",
        "--set",
        "conversation-cache-mib=256",
        "--set",
        "prefill=auto",
        "--set",
        "draft-conf=0.5",
        "--set",
        "STRATA_RESIDENT_HEADROOM_GIB=2.5",
        "--set",
        "STRATA_ARENA_RAM_WAIT_S=0",
        "--tune",
        "skip",
        "--restart",
    ]
