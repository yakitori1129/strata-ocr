"""Unit tests for image discovery, natural sorting, EXIF transpose, resizing, and HEIC."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

from strata_ocr.image_utils import (
    discover_images,
    natural_sort_key,
    preprocess_image,
    register_heif_support,
)


def test_natural_sort_key_orders_numeric_filenames() -> None:
    names = ["page10.jpg", "page2.jpg", "page1.jpg", "page20.png", "page3.heic"]
    ordered = sorted(names, key=natural_sort_key)
    assert ordered == [
        "page1.jpg",
        "page2.jpg",
        "page3.heic",
        "page10.jpg",
        "page20.png",
    ]


def test_discover_images_filters_supported_extensions_and_excludes(tmp_path: Path) -> None:
    for name in (
        "page10.png",
        "page2.JPG",
        "page1.heic",
        "page3.heif",
        "page4.jpeg",
        "page5.webp",
        "notes.txt",
        "merged.md",
        "report.json",
    ):
        (tmp_path / name).write_bytes(b"dummy")

    sub_out = tmp_path / "ud-iq3_xxs"
    sub_out.mkdir()
    (sub_out / "ignored.jpg").write_bytes(b"dummy")

    found = discover_images(tmp_path, recursive=False, exclude_dirs=[sub_out])
    assert [p.name for p in found] == [
        "page1.heic",
        "page2.JPG",
        "page3.heif",
        "page4.jpeg",
        "page5.webp",
        "page10.png",
    ]


def test_preprocess_image_applies_exif_transpose(tmp_path: Path) -> None:
    img_path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (300, 100), color=(20, 40, 60))
    exif = Image.Exif()
    exif[274] = 6  # 90 degrees clockwise stored; display dimensions become 100x300
    img.save(img_path, format="JPEG", exif=exif)

    result = preprocess_image(img_path, max_edge=2048)
    assert result.original_size == (300, 100)
    assert result.exif_transposed is True
    assert result.processed_size == (100, 300)
    assert result.resized is False

    decoded_bytes = base64.b64decode(result.data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded_bytes)) as out_img:
        assert out_img.size == (100, 300)


def test_preprocess_image_resizes_long_edge_without_upscaling(tmp_path: Path) -> None:
    large_path = tmp_path / "large.png"
    Image.new("RGB", (4000, 2000), color=(255, 255, 255)).save(large_path)

    resized_res = preprocess_image(large_path, max_edge=2048)
    assert resized_res.original_size == (4000, 2000)
    assert resized_res.processed_size == (2048, 1024)
    assert resized_res.resized is True

    small_path = tmp_path / "small.webp"
    Image.new("RGB", (800, 600), color=(255, 255, 255)).save(small_path, format="WEBP")

    small_res = preprocess_image(small_path, max_edge=2048)
    assert small_res.original_size == (800, 600)
    assert small_res.processed_size == (800, 600)
    assert small_res.resized is False


def test_preprocess_image_rgba_composited_to_white_rgb(tmp_path: Path) -> None:
    rgba_path = tmp_path / "alpha.png"
    img = Image.new("RGBA", (120, 80), color=(0, 0, 0, 0))
    img.save(rgba_path)

    res = preprocess_image(rgba_path, max_edge=2048)
    decoded_bytes = base64.b64decode(res.data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded_bytes)) as out_img:
        assert out_img.mode == "RGB"
        assert out_img.getpixel((10, 10)) == (255, 255, 255)


def test_preprocess_image_supports_heic(tmp_path: Path) -> None:
    register_heif_support()
    heic_path = tmp_path / "scan01.heic"
    Image.new("RGB", (240, 120), color=(240, 240, 240)).save(heic_path, format="HEIF")

    res = preprocess_image(heic_path, max_edge=2048)
    assert res.processed_size == (240, 120)
    assert res.mime_type == "image/jpeg"
    assert res.byte_size > 0
