"""Image discovery, EXIF transposition, resizing, and natural sorting helpers."""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

from .config import (
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_EDGE,
    SUPPORTED_IMAGE_EXTENSIONS,
)

_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_HEIF_REGISTERED = False


def register_heif_support() -> None:
    """Register pillow-heif opener with Pillow (idempotent)."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return
    import pillow_heif

    pillow_heif.register_heif_opener()
    _HEIF_REGISTERED = True


def natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Return a type-safe natural sort key (e.g. page2 < page10)."""
    parts = _NATURAL_SPLIT_RE.split(text)
    tokens: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            tokens.append((0, int(part)))
        else:
            tokens.append((1, part.casefold()))
    tokens.append((2, text))
    return tuple(tokens)


def discover_images(
    input_dir: Path,
    recursive: bool = False,
    exclude_dirs: Iterable[Path] = (),
) -> list[Path]:
    """Discover supported image files in `input_dir` sorted in natural filename order."""
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"入力フォルダが見つかりません: {input_dir}")

    excluded = [Path(d).resolve() for d in exclude_dirs]
    candidates = root.rglob("*") if recursive else root.iterdir()
    images: list[Path] = []

    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        resolved = path.resolve()
        if any(resolved == ex or ex in resolved.parents for ex in excluded):
            continue
        images.append(path)

    images.sort(key=lambda p: natural_sort_key(p.resolve().relative_to(root).as_posix()))
    return images


@dataclass(frozen=True)
class PreprocessedImage:
    """Result of preprocessing an image for Vision LLM OCR."""

    data_url: str
    mime_type: str
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    exif_transposed: bool
    resized: bool
    byte_size: int


def _to_rgb_white_bg(img: Image.Image) -> Image.Image:
    """Convert image to RGB, compositing any alpha channel over a white background."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba)
        return composited.convert("RGB")
    return img.convert("RGB")


def preprocess_image(
    image_path: Path,
    max_edge: int = DEFAULT_MAX_EDGE,
    image_format: str = DEFAULT_IMAGE_FORMAT,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> PreprocessedImage:
    """Load an image (HEIC/JPEG/PNG/WebP), apply EXIF rotation, and resize long edge."""
    register_heif_support()

    fmt = image_format.lower().strip()
    if fmt not in ("jpeg", "jpg", "png"):
        raise ValueError(f"未対応のエンコード形式です: {image_format}")

    with Image.open(image_path) as opened:
        original_size = (opened.width, opened.height)
        orientation = opened.getexif().get(274)
        exif_transposed = orientation not in (None, 1)

        img = ImageOps.exif_transpose(opened)
        img = _to_rgb_white_bg(img)

        resized = False
        if max_edge > 0 and max(img.width, img.height) > max_edge:
            scale = max_edge / float(max(img.width, img.height))
            new_width = max(1, int(round(img.width * scale)))
            new_height = max(1, int(round(img.height * scale)))
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            resized = True

        processed_size = (img.width, img.height)

        buffer = io.BytesIO()
        if fmt in ("jpeg", "jpg"):
            img.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
            mime_type = "image/jpeg"
        else:
            img.save(buffer, format="PNG", optimize=True)
            mime_type = "image/png"

    raw_bytes = buffer.getvalue()
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return PreprocessedImage(
        data_url=f"data:{mime_type};base64,{encoded}",
        mime_type=mime_type,
        original_size=original_size,
        processed_size=processed_size,
        exif_transposed=exif_transposed,
        resized=resized,
        byte_size=len(raw_bytes),
    )
