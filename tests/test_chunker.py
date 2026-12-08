# Checks that passage creation keeps source positions and handles empty or invalid input.

import pymupdf
import pytest

from lecturelens.services.chunker import Chunk, chunk_pages
from lecturelens.services.pdf_extractor import extract_pdf_pages


def test_chunks_keep_their_pdf_page(tmp_path):
    pdf_path = tmp_path / "lecture.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "one two three four five")
        document.new_page()
        document.new_page().insert_text((72, 72), "six seven")
        document.save(pdf_path)

    chunks = chunk_pages(extract_pdf_pages(pdf_path), max_words=2)

    # Each passage keeps the page number used by citations.
    assert chunks == [
        Chunk(1, 0, "one two"),
        Chunk(1, 1, "three four"),
        Chunk(1, 2, "five"),
        Chunk(3, 0, "six seven"),
    ]


def test_whitespace_only_pages_produce_no_chunks():
    assert chunk_pages([(1, "  \n\t ")]) == []


@pytest.mark.parametrize("max_words", [0, -1])
def test_chunk_size_must_be_positive(max_words):
    with pytest.raises(ValueError, match="max_words must be at least 1"):
        chunk_pages([(1, "some text")], max_words=max_words)
