"""Run macOS Vision text recognition locally, with TrOCR as the fallback."""

import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import pymupdf
from PIL import Image

from lecturelens.services.handwriting_layout import Region, unruled_table_order

logger = logging.getLogger(__name__)
_compile_lock = Lock()


@dataclass(frozen=True)
class VisionLine:
    text: str
    confidence: float
    bounds: tuple[float, float, float, float]  # Normalized top, bottom, left, right.


@lru_cache(maxsize=1)
def _helper():
    source = Path(__file__).parents[1] / "assets" / "handwriting_vision.swift"
    try:
        cache = Path.home() / "Library" / "Caches" / "LectureLens"
        key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        binary = cache / f"handwriting-vision-{platform.machine()}-{key}"
        if binary.is_file():
            return binary
        # Check for the selected developer tools before invoking the Swift compiler.
        subprocess.run(
            ["/usr/bin/xcode-select", "-p"], capture_output=True, check=True, timeout=5
        )
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as build:
            result = Path(build) / binary.name
            subprocess.run(
                [
                    "/usr/bin/swiftc",
                    "-O",
                    "-module-cache-path",
                    str(cache / "swift-modules"),
                    str(source),
                    "-o",
                    str(result),
                ],
                capture_output=True,
                check=True,
                timeout=90,
            )
            result.replace(binary)
        return binary
    except (OSError, subprocess.SubprocessError):
        logger.info("macOS Vision OCR is unavailable. Using TrOCR.")
        return None


def _foreground_scan(pixmap):
    """Suppress pale bleed-through on bright pages with clearly darker ink."""
    grayscale = Image.frombytes(
        "RGB", (pixmap.width, pixmap.height), pixmap.samples
    ).convert("L")
    histogram = grayscale.histogram()
    pixels = pixmap.width * pixmap.height
    if sum(histogram[235:]) < pixels * 0.80 or sum(histogram[:91]) < pixels * 0.005:
        return pixmap.tobytes("png")
    boosted = grayscale.point(
        [min(255, round(value * 255 / 185)) for value in range(256)]
    )
    data = BytesIO()
    boosted.save(data, format="PNG")
    return data.getvalue()


def _lecture_lines(observations, image_size):
    """Remove recognized form headers and scanner marks using their position."""
    rows = [
        (item, re.sub(r"[^a-z0-9]", "", item["text"].lower())) for item in observations
    ]
    headers = [
        item["y"]
        for item, key in rows
        if item["y"] < 0.16
        and re.fullmatch(
            r"(?:exam(?:ination)?|questi[oe]n|page)(?:no|n0|number|do)", key
        )
    ]
    stamps = [
        item
        for item, key in rows
        if item["y"] > 0.92
        and (
            key.endswith("camscanner")
            or key.startswith(("scannedwith", "cannedwith", "innedwith"))
        )
    ]
    retained = [
        item
        for item, _ in rows
        if not any(abs(item["y"] - y) < 0.027 for y in headers)
        and not any(
            abs(item["y"] - stamp["y"]) < 0.032 and abs(item["x"] - stamp["x"]) < 0.14
            for stamp in stamps
        )
    ]
    lines = [
        VisionLine(
            item["text"].strip(),
            float(item["confidence"]),
            (
                item["y"] - item["height"] / 2,
                item["y"] + item["height"] / 2,
                item["x"] - item["width"] / 2,
                item["x"] + item["width"] / 2,
            ),
        )
        for item in retained
    ]
    width, height = image_size
    bounds = [
        Region(
            round(top * height),
            round(bottom * height),
            round(left * width),
            round(right * width),
        )
        for top, bottom, left, right in (line.bounds for line in lines)
    ]
    return [lines[index] for index in unruled_table_order(bounds)]


def recognize_lines(page):
    if (
        sys.platform != "darwin"
        or os.environ.get("LECTURELENS_HANDWRITING_ENGINE") == "trocr"
    ):
        return []
    # Concurrent first imports share a compiled helper, without blocking recognition.
    with _compile_lock:
        helper = _helper()
    if helper is None:
        return []

    scale = min(200 / 72, 2200 / max(page.rect.width, page.rect.height))
    try:
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        completed = subprocess.run(
            [str(helper)],
            input=_foreground_scan(image),
            capture_output=True,
            check=True,
            timeout=15,
        )
        return _lecture_lines(json.loads(completed.stdout), (image.width, image.height))
    except (
        OSError,
        subprocess.SubprocessError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ):
        logger.info("macOS Vision could not read a page. Trying TrOCR.")
        return []
