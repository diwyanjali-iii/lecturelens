from contextlib import closing

import pytest

from lecturelens.db.connection import get_connection, init_db
from lecturelens.services import search


def test_search_ranks_only_this_module_and_reuses_vectors(tmp_path, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return [[float(text == "Plants need light"), float(text != "Plants need light")] + [0.0] * 382
                for text in texts]

    monkeypatch.setattr(search, "_encode", encode)
    with closing(get_connection(tmp_path / "search.db")) as conn:
        init_db(conn)
        for module_id in (1, 2):
            conn.execute("INSERT INTO modules VALUES (?, ?, ?)", (module_id, str(module_id), "Demo"))
            conn.execute(
                "INSERT INTO documents (id, module_id, filename, file_hash, page_count) VALUES (?, ?, ?, 'abc', 3)",
                (module_id, module_id, f"week{module_id}.pdf"),
            )
        conn.executemany(
            "INSERT INTO chunks (document_id, page_number, chunk_index, content) VALUES (?, ?, 0, ?)",
            [(1, 1, "Plants need light"), (1, 3, "A queue serves the oldest item first"),
             (2, 1, "Another queue")],
        )
        conn.commit()
        question = "Which structure is first in first out?"
        search.search_passages(conn, 2, question)
        rows = search.search_passages(conn, 1, question)
        assert [(r["filename"], r["page_number"]) for r in rows] == [("week1.pdf", 3), ("week1.pdf", 1)]
        calls.clear()
        assert len(search.search_passages(conn, 1, question, limit=1)) == 1
        assert calls == [[question]]
        conn.execute("DELETE FROM documents WHERE id = 1")
        assert conn.execute("SELECT count(*) FROM vec_chunks").fetchone()[0] == 1
        assert search.search_passages(conn, 1, question) == []
        with pytest.raises(ValueError):
            search.search_passages(conn, 2, " ")
