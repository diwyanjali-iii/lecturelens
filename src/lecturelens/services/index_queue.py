"""Persist per-library indexing work and process it in resumable batches."""

import logging
import re
import sqlite3
from contextlib import closing

from lecturelens.db.connection import get_connection
from lecturelens.services.search import index_document_batch

LOGGER = logging.getLogger(__name__)


# Store per-document queue state and OCR review counts separately from extracted text.
def init_ingestion(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS index_jobs (
            document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
            failed INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ingestion_info (
            document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
            scanned INTEGER NOT NULL, weak INTEGER NOT NULL, mode TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS handwriting_pages (
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page_number INTEGER NOT NULL,
            text TEXT NOT NULL,
            weak INTEGER NOT NULL,
            corrected INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (document_id, page_number)
        )
    """)


def enqueue(conn, document_id):
    conn.execute(
        "INSERT INTO index_jobs (document_id) VALUES (?) "
        "ON CONFLICT(document_id) DO UPDATE SET failed = 0",
        (document_id,),
    )


def process_one(conn):
    if (
        not conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='index_jobs'"
        ).fetchone()
        or not conn.execute(
            "SELECT 1 FROM index_jobs WHERE failed = 0 LIMIT 1"
        ).fetchone()
    ):
        return False
    with conn:
        # Reserve the write before selecting work so two workers cannot claim the same batch.
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute(
            "SELECT document_id FROM index_jobs WHERE failed = 0 ORDER BY document_id LIMIT 1"
        ).fetchone()
        if job is None:
            return False
        doc_id = job["document_id"]
        try:
            finished = index_document_batch(conn, doc_id)
        except (OSError, RuntimeError, ValueError) as exc:
            LOGGER.warning("Indexing needs attention (%s)", type(exc).__name__)
            conn.execute(
                "UPDATE index_jobs SET failed = 1 WHERE document_id = ?", (doc_id,)
            )
        else:
            if finished:
                conn.execute("DELETE FROM index_jobs WHERE document_id = ?", (doc_id,))
    return True


def run_worker(account_root, stop):
    while not stop.is_set():
        did_work = False
        # Process the databases for individual libraries and skip the account registry.
        for path in account_root.glob("*.db"):
            if stop.is_set():
                return
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            try:
                with closing(get_connection(path)) as conn:
                    did_work = process_one(conn) or did_work
            except sqlite3.Error as exc:
                LOGGER.warning("Indexing will retry (%s)", type(exc).__name__)
        stop.wait(0.05 if did_work else 0.8)
