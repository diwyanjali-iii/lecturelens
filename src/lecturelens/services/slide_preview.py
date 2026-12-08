"""Render a cited PowerPoint slide when LibreOffice is available."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from lecturelens.services.pdf_extractor import OCRSetupError, printed_textpage

_MAC_SOFFICE = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")


def page_image(page: pymupdf.Page) -> bytes:
    """Make a readable preview with a bounded pixel size."""
    scale = min(2.0, 1600 / max(page.rect.width, page.rect.height))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")


def highlight_page(page, words, passage, *, ocr=False):
    """Highlight matching words, or locate the cited passage as a fallback."""
    textpage = page.get_textpage()
    if ocr and not page.get_text(textpage=textpage).strip():
        try:
            textpage = printed_textpage(page)
        except (OCRSetupError, RuntimeError):
            return
    quads = []
    for word in words:
        quads.extend(page.search_for(word, quads=True, textpage=textpage))
        if len(quads) >= 80:
            break
    if not quads:
        tokens = passage.split()
        for start in range(0, min(len(tokens), 40), 8):
            phrase = " ".join(tokens[start : start + 8])
            if len(phrase) >= 16:
                quads.extend(page.search_for(phrase, quads=True, textpage=textpage))
    if quads:
        annotation = page.add_highlight_annot(quads[:80])
        annotation.set_colors(stroke=(1.0, 0.80, 0.14))
        annotation.set_opacity(0.42)
        annotation.update()


def powerpoint_slide_image(
    original: bytes, slide_number: int, *, words=(), passage=""
) -> bytes | None:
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
    # Give each conversion its own temporary LibreOffice profile and output directory.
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
                    page = pdf[0]
                    if words or passage:
                        highlight_page(page, words, passage)
                    return page_image(page)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None
    return None
