"""Keep page-level OCR text and review decisions alongside the original lecture."""

import hashlib
import json

import pymupdf

from lecturelens.services.document_store import insert_passages
from lecturelens.services.pdf_extractor import image_only
from lecturelens.services.search import index_page

MAX_REVIEW_TEXT = 100_000


def record_handwriting(conn, document_id, pages, report, *, backfill=False):
    if report.mode != "handwriting":
        return
    text_by_page = dict(pages)
    warnings = set(report.weak)
    numbers = report.scanned
    if backfill:
        # A duplicate import only fills missing passages. Keep raw OCR aligned with them.
        indexed = {}
        for row in conn.execute(
            """SELECT page_number, content FROM chunks WHERE document_id=?
               ORDER BY page_number, chunk_index""",
            (document_id,),
        ):
            indexed.setdefault(row["page_number"], []).append(row["content"])
        numbers = [
            number
            for number in numbers
            if " ".join(" ".join(indexed.get(number, ())).split())
            == " ".join(text_by_page[number].split())
        ]
    conn.executemany(
        """INSERT INTO handwriting_pages (document_id, page_number, text, weak)
           VALUES (?, ?, ?, ?) ON CONFLICT(document_id, page_number) DO NOTHING""",
        (
            (document_id, number, text_by_page[number], number in warnings)
            for number in numbers
        ),
    )


def review_pages(conn, source):
    document_id = source["id"]
    stored = {
        row["page_number"]: row
        for row in conn.execute(
            """SELECT page_number, weak, corrected FROM handwriting_pages
               WHERE document_id=?""",
            (document_id,),
        )
    }
    if source["mode"] != "handwriting":
        # A printed OCR rerun keeps the pages that the user already corrected.
        numbers = sorted(number for number, row in stored.items() if row["corrected"])
    elif source["unit"] == "Slide" or (len(stored) == source["scanned"] and stored):
        numbers = sorted(stored)
    elif source["unit"] == "Image":
        numbers = range(1, source["page_count"] + 1)
    else:
        # Older imports only recorded a document-wide warning count.
        with pymupdf.open(stream=source["original"], filetype="pdf") as pdf:
            numbers = [
                number
                for number, page in enumerate(pdf, 1)
                if image_only(page, page.get_text().strip())
            ]
    return {number: stored.get(number) for number in numbers}


def review_text(conn, document_id, number, stored):
    if stored is not None:
        return conn.execute(
            "SELECT text FROM handwriting_pages WHERE document_id=? AND page_number=?",
            (document_id, number),
        ).fetchone()["text"]
    return "\n".join(
        row["content"]
        for row in conn.execute(
            """SELECT content FROM chunks WHERE document_id=? AND page_number=?
               ORDER BY chunk_index""",
            (document_id, number),
        )
    )


def revision(source, stored, text):
    state = (source["file_hash"], tuple(stored) if stored is not None else None, text)
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()


def save_page_correction(conn, document_id, number, previous, text):
    """Replace and re-index one page inside the caller's write transaction."""
    existing = " ".join(
        row["content"]
        for row in conn.execute(
            """SELECT content FROM chunks WHERE document_id=? AND page_number=?
               ORDER BY chunk_index""",
            (document_id, number),
        )
    )
    if existing != " ".join(text.split()):
        conn.execute(
            "DELETE FROM chunks WHERE document_id=? AND page_number=?",
            (document_id, number),
        )
        insert_passages(conn, document_id, [(number, text)], preserve_lines=True)
    if text:
        index_page(conn, document_id, number)

    conn.execute(
        """INSERT INTO handwriting_pages VALUES (?, ?, ?, 0, 1)
           ON CONFLICT(document_id, page_number) DO UPDATE
           SET text=excluded.text, weak=0, corrected=1""",
        (document_id, number, text),
    )
    # Legacy imports cannot identify which individual pages received a warning.
    conn.execute(
        """UPDATE ingestion_info SET weak=max(0, min(weak - ?, scanned - (
               SELECT count(*) FROM handwriting_pages WHERE document_id=? AND corrected=1
           ))) WHERE document_id=? AND mode='handwriting'""",
        (previous["weak"] if previous is not None else 0, document_id, document_id),
    )
