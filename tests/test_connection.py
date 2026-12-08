# Exercises SQLite schema setup and deletion of dependent records.

from lecturelens.db.connection import get_connection, init_db


def test_init_db_creates_tables(tmp_path):
    # 1. Arrange: open a temporary database in pytest's tmp_path folder
    db_path = tmp_path / "test.db"
    conn = get_connection(db_path)

    # 2. Act: create all tables
    init_db(conn)

    # 3. Assert: query SQLite's built-in table registry
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table';"
    ).fetchall()
    table_names = {row["name"] for row in rows}
    conn.close()

    assert {"modules", "documents", "chunks", "vec_chunks"}.issubset(table_names)

# Removing a parent record should also remove the passages that depend on it.
def test_cascade_delete_removes_chunks(tmp_path):
    conn = get_connection(tmp_path / "cascade.db")
    init_db(conn)

    mod_id = conn.execute(
        "INSERT INTO modules (code, name) VALUES (?, ?)",
        ("COMP101", "Algorithms"),
    ).lastrowid

    doc_id = conn.execute(
        "INSERT INTO documents (module_id, filename, file_hash, page_count) VALUES (?, ?, ?, ?)",
        (mod_id, "week1.pdf", "abc123", 10),
    ).lastrowid

    conn.execute(
        "INSERT INTO chunks (document_id, page_number, chunk_index, content) VALUES (?, ?, ?, ?)",
        (doc_id, 1, 0, "Hash tables map keys to array indices."),
    )
    conn.commit()

    # Delete the parent document
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()

    remaining = conn.execute("SELECT COUNT(*) AS count FROM chunks;").fetchone()["count"]
    conn.close()

    assert remaining == 0