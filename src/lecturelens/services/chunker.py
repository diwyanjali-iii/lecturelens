from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    page_number: int
    chunk_index: int
    content: str


def chunk_pages(pages: list[tuple[int, str]], max_words: int = 120) -> list[Chunk]:
    """Split extracted pages into word groups, numbering chunks from zero on each page."""
    if max_words < 1:
        raise ValueError("max_words must be at least 1")

    chunks = []
    for page_number, text in pages:
        words = text.split()
        for chunk_index, start in enumerate(range(0, len(words), max_words)):
            content = " ".join(words[start : start + max_words])
            chunks.append(Chunk(page_number, chunk_index, content))
    return chunks
