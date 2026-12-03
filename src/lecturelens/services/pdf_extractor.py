import os
from pathlib import Path

import pymupdf

PDF_PAGE_LIMIT = 100


class PDFPageLimitError(ValueError):
    """Raised when a PDF exceeds the import page limit."""

    def __init__(self, count: int, limit: int):
        super().__init__(
            f"This PDF has {count} pages. The limit is {limit} pages per PDF."
        )


def extract_pdf_pages(
    pdf_path: str | Path | bytes,
    *,
    ocr: bool = False,
    max_pages: int | None = PDF_PAGE_LIMIT,
) -> list[tuple[int, str]]:
    """Return each PDF page's one-based number and text."""
    pages = []
    if isinstance(pdf_path, bytes):
        opened = pymupdf.open(stream=pdf_path, filetype="pdf")
    else:
        opened = pymupdf.open(pdf_path)
    with opened as document:
        if max_pages is not None and document.page_count > max_pages:
            raise PDFPageLimitError(document.page_count, max_pages)
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()
            if ocr and not text and page.get_image_info():
                default_data = Path.home() / ".local/share/lecturelens/tessdata"
                tessdata = Path(os.environ.get("TESSDATA_PREFIX") or default_data)
                if not (tessdata / "eng.traineddata").is_file():
                    raise ValueError(
                        f"English OCR requires eng.traineddata in {tessdata}"
                    )
                recognized = page.get_textpage_ocr(
                    full=True, dpi=200, language="eng", tessdata=str(tessdata)
                )
                text = page.get_text(textpage=recognized).strip()
            pages.append((page_number, text))
    return pages
