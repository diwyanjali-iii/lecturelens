# Splits extracted text into searchable passages and keeps the original page or slide numbers.

import re
from dataclasses import dataclass


# Source and chunk positions let search results point back to the original material.
@dataclass(frozen=True)
class Chunk:
    page_number: int
    chunk_index: int
    content: str


def chunk_pages(
    pages: list[tuple[int, str]],
    max_words: int = 120,
    *,
    slides: bool = False,
    preserve_lines: bool = False,
) -> list[Chunk]:
    """Split extracted pages into word groups, numbering chunks from zero on each page."""
    if max_words < 1:
        raise ValueError("max_words must be at least 1")

    chunks = []
    for page_number, text in pages:
        word_spans = list(re.finditer(r"\S+", text))
        # Keep short slides together. Bound long passages for the embedding model.
        size = (
            max(max_words, len(word_spans))
            if slides and len(word_spans) <= max_words * 4 // 3
            else max_words
        )
        for chunk_index, start in enumerate(range(0, len(word_spans), size)):
            end = min(start + size, len(word_spans)) - 1
            content = text[word_spans[start].start() : word_spans[end].end()]
            if preserve_lines:
                content = "\n".join(
                    " ".join(line.split()) for line in content.split("\n")
                )
            else:
                content = " ".join(content.split())
            chunks.append(Chunk(page_number, chunk_index, content))
    return chunks
