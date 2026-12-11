# Reads PDF text and runs optional local OCR on image-only pages.

import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

PDF_PAGE_LIMIT = 100


def configured_page_limit():
    raw = os.environ.get("LECTURELENS_PDF_PAGE_LIMIT", str(PDF_PAGE_LIMIT))
    return (
        max(1, min(1000, int(raw)))
        if raw.isascii() and raw.isdigit() and len(raw) <= 4
        else PDF_PAGE_LIMIT
    )


class PDFPageLimitError(ValueError):
    """Raised when a PDF exceeds the import page limit."""

    def __init__(self, count: int, limit: int):
        super().__init__(
            f"This PDF has {count} pages. The limit is {limit} pages per PDF."
        )


class OCRSetupError(ValueError):
    """A requested OCR model or language file is missing."""


# Record image-only pages and recognition warnings for the lecture panel.
@dataclass
class OCRReport:
    scanned: list[int] = field(default_factory=list)
    weak: list[int] = field(default_factory=list)
    mode: str = "off"


# Normalize recognized text and remove control characters before it enters search.
def clean_ocr(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        c
        for c in text
        if c in "\t\n"
        or (not unicodedata.category(c).startswith("C") and c != "\ufffd")
    ).strip()


def printed_textpage(page):
    default_data = Path.home() / ".local/share/lecturelens/tessdata"
    tessdata = Path(os.environ.get("TESSDATA_PREFIX") or default_data)
    if not (tessdata / "eng.traineddata").is_file():
        raise OCRSetupError(f"English OCR requires eng.traineddata in {tessdata}")
    return page.get_textpage_ocr(
        full=True, dpi=200, language="eng", tessdata=str(tessdata)
    )


def image_only(page, text):
    return not text and bool(page.get_image_info())


def extract_pdf_pages(
    pdf_path: str | Path | bytes,
    *,
    ocr: bool = False,
    max_pages: int | None = PDF_PAGE_LIMIT,
    report: OCRReport | None = None,
    handwritten: bool = False,
) -> list[tuple[int, str]]:
    """Return each PDF page's one-based number and text."""
    pages = []
    opened = (
        pymupdf.open(stream=pdf_path, filetype="pdf")
        if isinstance(pdf_path, bytes)
        else pymupdf.open(pdf_path)
    )
    if report is not None:
        report.mode = "handwriting" if handwritten else "printed" if ocr else "off"
    with opened as document:
        if max_pages is not None and document.page_count > max_pages:
            raise PDFPageLimitError(document.page_count, max_pages)
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()
            # Run optional OCR only when the page has images and no embedded text.
            if image_only(page, text):
                if report is not None:
                    report.scanned.append(page_number)
                needs_review = False
                if handwritten:
                    from lecturelens.services.handwriting import recognize_page

                    try:
                        result = recognize_page(page)
                        text = clean_ocr(result.text)
                        needs_review = result.needs_review
                    except OSError as exc:
                        raise OCRSetupError(
                            "Cache the local handwriting model before using handwriting OCR."
                        ) from exc
                elif ocr:
                    recognized = printed_textpage(page)
                    text = clean_ocr(page.get_text(textpage=recognized))
                if report is not None and (ocr or handwritten):
                    visible = [c for c in text if not c.isspace()]
                    if (
                        needs_review
                        or len(visible) < 12
                        or sum(c.isalnum() for c in visible) < len(visible) * 0.55
                    ):
                        report.weak.append(page_number)
            pages.append((page_number, text))
    return pages
