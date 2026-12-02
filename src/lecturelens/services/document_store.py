import hashlib
import sqlite3
from pathlib import Path

from lecturelens.services.chunker import chunk_pages
from lecturelens.services.pdf_extractor import extract_pdf_pages


def import_pdf(conn: sqlite3.Connection, module_id: int, pdf_path: str | Path, *, ocr: bool = False) -> int:
    """Store a PDF under an existing module and return its document ID."""
    path = Path(pdf_path)
    pdf_data = path.read_bytes()
    pages = extract_pdf_pages(pdf_data, ocr=ocr)

    return store_pages(conn, module_id, path.name, pdf_data, pages, backfill=ocr)


def store_pages(conn, module_id, filename, data, pages, *, backfill=False):
    file_hash = hashlib.sha256(data).hexdigest()
    # A savepoint keeps this import atomic even inside a caller's transaction.
    conn.execute("SAVEPOINT lecturelens_import")
    try:
        inserted = conn.execute(
            """
            INSERT INTO documents (module_id, filename, file_hash, page_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (module_id, file_hash) DO NOTHING
            RETURNING id
            """,
            (module_id, filename, file_hash, len(pages)),
        ).fetchone()
        if inserted is None:
            document_id = conn.execute(
                "SELECT id FROM documents WHERE module_id = ? AND file_hash = ?",
                (module_id, file_hash),
            ).fetchone()[0]
            chunks = []
            if backfill:
                stored_pages = {
                    row[0] for row in conn.execute(
                        "SELECT DISTINCT page_number FROM chunks WHERE document_id = ?",
                        (document_id,),
                    )
                }
                missing = [(number, text) for number, text in pages if number not in stored_pages]
                chunks = chunk_pages(missing)
        else:
            document_id = inserted[0]
            chunks = chunk_pages(pages)
        if chunks:
            conn.executemany(
                """
                INSERT INTO chunks (document_id, page_number, chunk_index, content)
                VALUES (?, ?, ?, ?)
                """,
                ((document_id, c.page_number, c.chunk_index, c.content) for c in chunks),
            )
    except BaseException:
        conn.execute("ROLLBACK TO lecturelens_import")
        conn.execute("RELEASE lecturelens_import")
        raise
    conn.execute("RELEASE lecturelens_import")
    return document_id


def get_document_passages(conn: sqlite3.Connection, document_id: int) -> list[sqlite3.Row]:
    """Read a document's passages with their source citations in reading order."""
    return conn.execute(
        """
        SELECT d.filename, c.page_number, c.chunk_index, c.content
        FROM chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        WHERE d.id = ?
        ORDER BY c.page_number, c.chunk_index
        """,
        (document_id,),
    ).fetchall()
