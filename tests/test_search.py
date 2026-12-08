# Checks keyword and vector retrieval, reranking, and migrations using controlled results.

from contextlib import closing
from io import BytesIO

import pytest
from pptx import Presentation

from lecturelens.db.connection import get_connection, init_db
from lecturelens.services import search


def test_search_ranks_only_this_module_and_reuses_vectors(tmp_path, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return [
            [
                float(text.endswith("Plants need light")),
                float(not text.endswith("Plants need light")),
            ]
            + [0.0] * 382
            for text in texts
        ]

    monkeypatch.setattr(search, "_encode", encode)
    monkeypatch.setattr(search, "_reranker", lambda: None)
    with closing(get_connection(tmp_path / "search.db")) as conn:
        init_db(conn)
        for module_id in (1, 2):
            conn.execute(
                "INSERT INTO modules VALUES (?, ?, ?)",
                (module_id, str(module_id), "Demo"),
            )
            conn.execute(
                "INSERT INTO documents (id, module_id, filename, file_hash, page_count) VALUES (?, ?, ?, 'abc', 3)",
                (module_id, module_id, f"week{module_id}.pdf"),
            )
        conn.executemany(
            "INSERT INTO chunks (document_id, page_number, chunk_index, content) VALUES (?, ?, 0, ?)",
            [
                (1, 1, "Plants need light"),
                (1, 3, "A queue serves the oldest item first"),
                (2, 1, "Another queue"),
            ],
        )
        conn.commit()
        question = "Which structure is first in first out?"
        search.search_passages(conn, 2, question)
        rows = search.search_passages(conn, 1, question)
        assert [(r["filename"], r["page_number"]) for r in rows] == [
            ("week1.pdf", 3),
            ("week1.pdf", 1),
        ]
        calls.clear()
        assert len(search.search_passages(conn, 1, question, limit=1)) == 1
        assert calls == [[question + " FIFO queue"]]
        conn.execute("DELETE FROM documents WHERE id = 1")
        assert conn.execute("SELECT count(*) FROM vec_chunks").fetchone()[0] == 1
        assert search.search_passages(conn, 1, question) == []
        with pytest.raises(ValueError):
            search.search_passages(conn, 2, " ")


# Cover both legacy passages and later edits to content or headings.
def test_keyword_index_backfills_legacy_passages_and_follows_updates(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    monkeypatch.setattr(search, "_reranker", lambda: None)
    with closing(get_connection(tmp_path / "legacy.db")) as conn:
        init_db(conn)
        conn.execute("ALTER TABLE chunks DROP COLUMN heading")
        conn.execute("INSERT INTO modules VALUES (1, 'SAD', 'Systems Analysis')")
        conn.execute(
            "INSERT INTO documents (id, module_id, filename, file_hash, page_count) "
            "VALUES (1, 1, 'activity.pdf', 'abc', 2)"
        )
        conn.executemany(
            "INSERT INTO chunks (document_id, page_number, chunk_index, content) VALUES (1, ?, 0, ?)",
            [(1, "Reading overview"), (2, "Guard enables a transition")],
        )
        conn.commit()

        question = "In a UML activity diagram, what is the condition in square brackets beside a decision arrow called?"
        assert search.search_passages(conn, 1, question)[0]["page_number"] == 2
        guards = "SELECT rowid FROM passage_fts WHERE passage_fts MATCH 'guard'"
        assert conn.execute(guards).fetchone()[0] == 2
        conn.execute(
            "UPDATE chunks SET content = 'The alternative is approval' WHERE id = 2"
        )
        assert conn.execute(guards).fetchone() is None
        assert (
            conn.execute("SELECT 1 FROM vec_chunks WHERE chunk_id = 2").fetchone()
            is None
        )
        conn.execute("DELETE FROM documents WHERE id = 1")
        assert (
            conn.execute(
                "SELECT rowid FROM passage_fts WHERE passage_fts MATCH 'approval'"
            ).fetchone()
            is None
        )


def test_reranker_promotes_a_relevant_passage_and_can_abstain(tmp_path, monkeypatch):
    class Reranker:
        def predict(self, pairs, **kwargs):
            return [
                4.0 if query == "What is a queue?" and "oldest" in passage else -9.0
                for query, passage in pairs
            ]

    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    monkeypatch.setattr(search, "_reranker", Reranker)
    with closing(get_connection(tmp_path / "rerank.db")) as conn:
        init_db(conn)
        conn.execute("INSERT INTO modules VALUES (1, 'DSA', 'Algorithms')")
        conn.execute(
            "INSERT INTO documents (id, module_id, filename, file_hash, page_count) VALUES (1, 1, 'queues.pdf', 'abc', 2)"
        )
        conn.executemany(
            "INSERT INTO chunks (document_id, page_number, chunk_index, content) VALUES (1, ?, 0, ?)",
            [(1, "Schedule"), (2, "The oldest item is removed first")],
        )
        conn.commit()
        assert (
            search.search_passages(conn, 1, "What is a queue?")[0]["page_number"] == 2
        )
        assert search.search_passages(conn, None, "How do I renew a passport?") == []


# Rebuild older slide passages while keeping their original citation positions.
def test_existing_powerpoint_is_rechunked_with_titles_and_same_citation(
    tmp_path, monkeypatch
):
    inputs = []

    def encode(texts):
        inputs.extend(texts)
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(search, "_encode", encode)
    monkeypatch.setattr(search, "_reranker", lambda: None)
    presentation = Presentation()
    presentation.slides.add_slide(presentation.slide_layouts[6])
    slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    slide.shapes.title.text = "Decision Flow"
    slide.placeholders[1].text = " ".join(["condition"] * 125)
    data = BytesIO()
    presentation.save(data)

    with closing(get_connection(tmp_path / "old-slides.db")) as conn:
        init_db(conn)
        conn.execute("INSERT INTO modules VALUES (1, 'SAD', 'Systems Analysis')")
        conn.execute(
            "INSERT INTO documents (id, module_id, filename, file_hash, page_count) VALUES (1, 1, 'deck.pptx', 'abc', 2)"
        )
        conn.execute(
            "CREATE TABLE materials(document_id INTEGER PRIMARY KEY, title TEXT, unit TEXT, original BLOB)"
        )
        conn.execute(
            "INSERT INTO materials VALUES (1, 'Lecture title', 'Slide', ?)",
            (data.getvalue(),),
        )
        conn.executemany(
            "INSERT INTO chunks (document_id, page_number, chunk_index, content) VALUES (1, 2, ?, ?)",
            [(0, "Decision Flow old split"), (1, "Remaining text")],
        )
        conn.commit()

        (hit,) = search.search_passages(conn, 1, "Explain the flow condition")
        assert (hit["document_id"], hit["page_number"], hit["heading"]) == (
            1,
            2,
            "Decision Flow",
        )
        assert hit["content"].split().count("condition") == 125
        assert inputs[0].startswith("Lecture title\nDecision Flow")
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1

        inputs.clear()
        assert search.search_passages(conn, None, "Decision flow")[0]["id"] == hit["id"]
        assert inputs == ["Decision flow"]
