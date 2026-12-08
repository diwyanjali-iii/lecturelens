# Checks that PDF extraction returns the source page numbers used in citations.

import pymupdf

from lecturelens.services.pdf_extractor import extract_pdf_pages


def test_extract_pdf_pages_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    # Generate a small PDF locally so the expected page contents are known.
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Introduction to Algorithms")
        document.new_page()
        document.new_page().insert_text((72, 72), "Time Complexity")
        document.save(pdf_path)

    pages = extract_pdf_pages(pdf_path)

    assert pages == [
        (1, "Introduction to Algorithms"),
        (2, ""),
        (3, "Time Complexity"),
    ]