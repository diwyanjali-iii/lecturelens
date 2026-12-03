"""Search a module with: python -m lecturelens.services.search DB MODULE QUESTION."""

import argparse
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from sqlite_vec import serialize_float32

from lecturelens.db.connection import get_connection, init_db


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)


def _encode(texts):
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def search_passages(
    conn: sqlite3.Connection, module_id: int | None, question: str, limit: int = 5
):
    """Rank passages in one module, or the whole library when module_id is None."""
    if not question.strip() or limit < 1:
        raise ValueError("Enter a question and a positive result limit.")

    # The caller supplies the connection to the signed-in user's library.
    scope = "d.module_id = ?" if module_id is not None else "1 = 1"
    scope_params = () if module_id is None else (module_id,)
    conn.execute("SAVEPOINT lecturelens_search")
    try:
        missing = conn.execute(
            f"""
            SELECT c.id, c.content FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {scope}
              AND NOT EXISTS (SELECT 1 FROM vec_chunks v WHERE v.chunk_id = c.id)
            ORDER BY c.id
            """,
            scope_params,
        ).fetchall()
        for start in range(0, len(missing), 32):
            batch = missing[start : start + 32]
            vectors = _encode([row["content"] for row in batch])
            conn.executemany(
                "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
                ((row["id"], serialize_float32(vector))
                 for row, vector in zip(batch, vectors, strict=True)),
            )
        has_passages = conn.execute(
            f"""SELECT 1 FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE {scope} LIMIT 1""",
            scope_params,
        ).fetchone()
        results = []
        if has_passages:
            query_vector = serialize_float32(_encode([question.strip()])[0])
            results = conn.execute(
                f"""
                SELECT d.id AS document_id, c.content, d.filename, c.page_number, c.chunk_index,
                       vec_distance_L2(v.embedding, ?) AS distance
                FROM documents d JOIN chunks c ON c.document_id = d.id
                JOIN vec_chunks v ON v.chunk_id = c.id
                WHERE {scope}
                ORDER BY distance, c.id LIMIT ?
                """,
                (query_vector, *scope_params, limit),
            ).fetchall()
    except BaseException:
        conn.execute("ROLLBACK TO lecturelens_search")
        conn.execute("RELEASE lecturelens_search")
        raise
    conn.execute("RELEASE lecturelens_search")
    return results


def main():
    parser = argparse.ArgumentParser(description="Search the saved passages in one module.")
    parser.add_argument("database", type=Path)
    parser.add_argument("module_code")
    parser.add_argument("question")
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Choose an existing LectureLens database file.")
    with closing(get_connection(args.database)) as conn:
        init_db(conn)
        module = conn.execute("SELECT id FROM modules WHERE code = ?", (args.module_code,)).fetchone()
        if module is None:
            parser.error(f"Unknown module code: {args.module_code}")
        results = search_passages(conn, module["id"], args.question)
        for row in results:
            print(f"{row['filename']}, page {row['page_number']} — {row['content']}")
        if not results:
            print("This module has no saved passages.")


if __name__ == "__main__":
    main()
