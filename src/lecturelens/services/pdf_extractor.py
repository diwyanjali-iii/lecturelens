import os
from pathlib import Path

import pymupdf


def extract_pdf_pages(pdf_path: str | Path | bytes, *, ocr: bool = False) -> list[tuple[int, str]]:
    """Return each PDF page's one-based number and text."""
    pages = []
    if isinstance(pdf_path, bytes):
        opened = pymupdf.open(stream=pdf_path, filetype="pdf")
    else:
        opened = pymupdf.open(pdf_path)
    with opened as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()
            if ocr and not text and page.get_image_info():
                default_data = Path.home() / ".local/share/lecturelens/tessdata"
                tessdata = Path(os.environ.get("TESSDATA_PREFIX") or default_data)
                if not (tessdata / "eng.traineddata").is_file():
                    raise ValueError(f"English OCR requires eng.traineddata in {tessdata}")
                recognized = page.get_textpage_ocr(
                    full=True, dpi=200, language="eng", tessdata=str(tessdata)
                )
                text = page.get_text(textpage=recognized).strip()
            pages.append((page_number, text))
    return pages
