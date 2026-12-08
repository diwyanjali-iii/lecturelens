# Creates the SQLite schema and maintains the vector and keyword indexes for each library.

import sqlite3
from pathlib import Path

import sqlite_vec


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and sqlite-vec enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    # Enable extension loading only while registering the SQLite vector extension.
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


# Relate each module to its documents and each document to its cited passages.
def init_db(conn: sqlite3.Connection) -> None:
    """Create all relational tables and the sqlite-vec virtual table."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS modules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL
        );
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            module_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (module_id) REFERENCES modules(id) ON DELETE CASCADE,
            UNIQUE (module_id, file_hash)
        );
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            page_number INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            heading TEXT NOT NULL DEFAULT '',
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );
    """)

    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding float[384]
        );
    """)

    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS remove_chunk_vector AFTER DELETE ON chunks
        BEGIN
            DELETE FROM vec_chunks WHERE chunk_id = OLD.id;
        END;
    """)
    ensure_chunk_headings(conn)
    conn.commit()


def ensure_chunk_headings(conn: sqlite3.Connection) -> None:
    """Add slide heading metadata to libraries created with the original schema."""
    if not any(
        row[1] == "heading" for row in conn.execute("PRAGMA table_info(chunks)")
    ):
        conn.execute("ALTER TABLE chunks ADD COLUMN heading TEXT NOT NULL DEFAULT ''")


def init_search_index(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS search_settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL
        )
    """)
    if conn.execute("SELECT 1 FROM search_settings WHERE key = 'fts'").fetchone():
        return

    ensure_chunk_headings(conn)
    conn.execute("""
        CREATE VIRTUAL TABLE passage_fts USING fts5(
            content, heading, content='chunks', content_rowid='id',
            tokenize='porter unicode61'
        )
    """)
    conn.execute("""
        CREATE TRIGGER passage_fts_insert AFTER INSERT ON chunks BEGIN
            INSERT INTO passage_fts(rowid, content, heading)
            VALUES(new.id, new.content, new.heading);
        END
    """)
    conn.execute("""
        CREATE TRIGGER passage_fts_delete AFTER DELETE ON chunks BEGIN
            INSERT INTO passage_fts(passage_fts, rowid, content, heading)
            VALUES('delete', old.id, old.content, old.heading);
        END
    """)
    conn.execute("""
        CREATE TRIGGER passage_fts_update AFTER UPDATE OF content, heading ON chunks BEGIN
            INSERT INTO passage_fts(passage_fts, rowid, content, heading)
            VALUES('delete', old.id, old.content, old.heading);
            INSERT INTO passage_fts(rowid, content, heading)
            VALUES(new.id, new.content, new.heading);
            DELETE FROM vec_chunks WHERE chunk_id = old.id;
        END
    """)
    # Backfill keyword search for passages that existed before the FTS index was created.
    conn.execute("INSERT INTO passage_fts(passage_fts) VALUES('rebuild')")
    conn.execute("INSERT INTO search_settings VALUES('fts', '1')")
