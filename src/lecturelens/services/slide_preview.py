"""Render a cited PowerPoint slide when LibreOffice is available."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

_MAC_SOFFICE = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")


def page_image(page: pymupdf.Page) -> bytes:
    """Make a readable preview with a bounded pixel size."""
    scale = min(2.0, 1600 / max(page.rect.width, page.rect.height))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")


def powerpoint_slide_image(original: bytes, slide_number: int) -> bytes | None:
    """Export just the requested slide, counting hidden slides in their original order."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice and _MAC_SOFFICE.is_file():
        soffice = str(_MAC_SOFFICE)
    if not soffice:
        return None

    options = json.dumps(
        {
            "ExportHiddenSlides": {"type": "boolean", "value": "true"},
            "PageRange": {"type": "string", "value": str(slide_number)},
        },
        separators=(",", ":"),
    )
    try:
        with TemporaryDirectory(prefix="lecturelens-slide-") as temporary:
            folder = Path(temporary).resolve()
            presentation = folder / "lecture.pptx"
            presentation.write_bytes(original)
            subprocess.run(
                [
                    soffice,
                    f"-env:UserInstallation={(folder / 'profile').as_uri()}",
                    "--headless",
                    "--convert-to",
                    f"pdf:impress_pdf_Export:{options}",
                    "--outdir",
                    str(folder),
                    str(presentation),
                ],
                check=True,
                timeout=20,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with pymupdf.open(presentation.with_suffix(".pdf")) as pdf:
                if len(pdf) == 1:
                    return page_image(pdf[0])
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None
    return None
