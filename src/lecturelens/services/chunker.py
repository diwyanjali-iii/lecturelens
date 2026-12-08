# Splits extracted text into searchable passages and keeps the original page or slide numbers.

from dataclasses import dataclass


# Source and chunk positions let search results point back to the original material.
@dataclass(frozen=True)
class Chunk:
    page_number: int
    chunk_index: int
    content: str


def chunk_pages(
    pages: list[tuple[int, str]], max_words: int = 120, *, slides: bool = False
) -> list[Chunk]:
    """Split extracted pages into word groups, numbering chunks from zero on each page."""
    if max_words < 1:
        raise ValueError("max_words must be at least 1")

    chunks = []
    for page_number, text in pages:
        words = text.split()
        # Keep short slides together. Bound long passages for the embedding model.
        size = (
            max(max_words, len(words))
            if slides and len(words) <= max_words * 4 // 3
            else max_words
        )
        for chunk_index, start in enumerate(range(0, len(words), size)):
            content = " ".join(words[start : start + size])
            chunks.append(Chunk(page_number, chunk_index, content))
    return chunks
