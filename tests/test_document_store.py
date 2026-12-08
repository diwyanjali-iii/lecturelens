# Covers document persistence, module-scoped deduplication, failed writes, and OCR backfill.

import sqlite3
from contextlib import closing

import pymupdf
import pytest

from lecturelens.db.connection import get_connection, init_db
from lecturelens.services.document_store import get_document_passages, import_pdf


@pytest.fixture
def database(tmp_path):
    with closing(get_connection(tmp_path / "lectures.db")) as conn:
        init_db(conn)
        conn.executemany(
            "INSERT INTO modules (id, code, name) VALUES (?, ?, ?)",
            [(1, "CS1", "Algorithms"), (2, "CS2", "Databases")],
        )
        conn.commit()
        yield conn


@pytest.fixture
def lecture(tmp_path):
    path = tmp_path / "week1.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Hash tables")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Binary search")
        pdf.save(path)
    return path


def test_passages_and_page_count_survive_reopening(database, lecture, tmp_path):
    document_id = import_pdf(database, 1, lecture)

    with closing(get_connection(tmp_path / "lectures.db")) as reader:
        row = reader.execute(
            "SELECT page_count FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        assert row["page_count"] == 3
        assert [tuple(row) for row in get_document_passages(reader, document_id)] == [
            ("week1.pdf", 1, 0, "Hash tables"),
            ("week1.pdf", 3, 0, "Binary search"),
        ]


def test_duplicate_content_is_scoped_to_one_module(database, lecture):
    original = import_pdf(database, 1, lecture)
    renamed = lecture.rename(lecture.with_name("copy.pdf"))

    assert import_pdf(database, 1, renamed) == original
    assert len(get_document_passages(database, original)) == 2
    other = import_pdf(database, 2, renamed)
    assert other != original
    assert get_document_passages(database, other)[0]["filename"] == "copy.pdf"


# An import failure must leave the caller’s existing data intact.
def test_failed_chunk_insert_rolls_back_only_this_import(database, lecture):
    database.execute(
        """
        CREATE TEMP TRIGGER reject_second_passage BEFORE INSERT ON chunks
        WHEN NEW.page_number = 3 BEGIN SELECT RAISE(ABORT, 'test failure'); END
        """
    )
    database.execute("UPDATE modules SET name = 'Pending change' WHERE id = 1")
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        import_pdf(database, 1, lecture)

    assert database.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert database.in_transaction
    assert database.execute("SELECT name FROM modules WHERE id = 1").fetchone()[0] == "Pending change"


# Adding OCR text to an existing file should keep already indexed passages.
def test_ocr_backfills_existing_lecture_without_replacing_passages(database, lecture, monkeypatch):
    from lecturelens.services import document_store

    doc_id = import_pdf(database, 1, lecture)
    original_ids = [r[0] for r in database.execute("SELECT id FROM chunks ORDER BY id")]

    def extracted(data, *, ocr):
        assert ocr
        return [(1, "Hash tables"), (2, "Recognized slide"), (3, "Binary search")]

    monkeypatch.setattr(document_store, "extract_pdf_pages", extracted)
    for _ in range(2):
        assert import_pdf(database, 1, lecture, ocr=True) == doc_id

    rows = database.execute("SELECT id, content FROM chunks ORDER BY page_number").fetchall()
    assert [row["content"] for row in rows] == ["Hash tables", "Recognized slide", "Binary search"]
    assert [rows[0]["id"], rows[2]["id"]] == original_ids
