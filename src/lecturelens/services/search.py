"""Search a module with: python -m lecturelens.services.search DB MODULE QUESTION."""

import argparse
import logging
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

from sqlite_vec import serialize_float32

from lecturelens.db.connection import get_connection, init_db, init_search_index
from lecturelens.services.document_store import insert_passages
from lecturelens.services.lecture_files import extract_material
from lecturelens.services.model_loading import MODEL_LOAD_LOCK
from lecturelens.services.workspace import UNFILTERED, LectureFilters

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BGE = "BAAI/bge-small-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"

# The cross-encoder returns raw relevance scores, not probabilities.
MIN_RERANK_SCORE = -5.0
MINILM_MIN_COSINE = 0.28
BGE_MIN_COSINE = 0.60
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "its", "me", "of", "on", "or",
    "that", "the", "their", "them", "this", "to", "use", "used", "was", "were",
    "what", "when", "where", "which", "who", "will", "with", "would", "you",
}  # fmt: skip
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@lru_cache(maxsize=1)
def _model():
    with MODEL_LOAD_LOCK:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MINILM, local_files_only=True)


@lru_cache(maxsize=1)
def _bge_model():
    with MODEL_LOAD_LOCK:
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(BGE, local_files_only=True)
        except OSError:
            logging.getLogger(__name__).warning(
                "BGE is unavailable locally. Using MiniLM."
            )
            return None


@lru_cache(maxsize=1)
def _reranker():
    with MODEL_LOAD_LOCK:
        from sentence_transformers import CrossEncoder

        try:
            return CrossEncoder(
                RERANKER, max_length=384, local_files_only=True, device="cpu"
            )
        except OSError:
            logging.getLogger(__name__).warning(
                "Reranking is unavailable until the model is cached."
            )
            return None


def _encode(texts):
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def expand_query(question: str) -> str:
    """Add terminology from a small glossary when the wording supplies enough context."""
    text = question.casefold()
    terms = []
    if "square bracket" in text and re.search(
        r"\b(uml|decision|activity diagram)\b", text
    ):
        terms.append("guard condition")
    if (
        re.search(r"\bfirst[\s,-]+in[\s,-]+first[\s,-]+out\b", text)
        and "fifo" not in text
    ):
        terms.append("FIFO queue")
    if (
        re.search(r"\blast[\s,-]+in[\s,-]+first[\s,-]+out\b", text)
        and "lifo" not in text
    ):
        terms.append("LIFO stack")
    if "unsorted" in text and "array" in text:
        terms.append("any order")
    if re.search(r"\b(drawbacks?|downsides?)\b", text):
        terms.append("disadvantages")
    if "binary search" in text:
        if re.search(r"\b(ordering|order)\b", text):
            terms.append("sort order")
        if re.search(r"\b(discards?|removes?)\b", text):
            terms.append("eliminate")
    return " ".join([question, *terms])


def keyword_terms(question: str) -> list[str]:
    words = dict.fromkeys(
        word
        for word in TOKEN.findall(question.casefold())
        if len(word) > 1 and word not in STOP_WORDS
    )
    return list(words)[:32]


def keyword_query(question: str) -> str:
    # Quoted tokens are FTS terms. Operators and punctuation in the input stay literal.
    return " OR ".join(f'"{word}"' for word in keyword_terms(question))


# Blend keyword and vector candidates by position in their respective ranked lists.
def reciprocal_rank_fusion(*ranked_ids: list[int]) -> list[int]:
    scores: dict[int, float] = {}
    for ids in ranked_ids:
        for rank, passage_id in enumerate(ids, 1):
            scores[passage_id] = scores.get(passage_id, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def _passage_text(row: sqlite3.Row) -> str:
    lecture = " ".join((row["title"] or Path(row["filename"]).stem).split()[:24])
    heading = " ".join(row["heading"].split()[:24])
    content = row["content"]
    parts = [lecture] if not content.casefold().startswith(lecture.casefold()) else []
    if heading and not content.casefold().startswith(heading.casefold()):
        parts.append(heading)
    return "\n".join([*parts, content])


@contextmanager
def _index_transaction(conn):
    # Reserve the write before reading missing chunks so concurrent searches cannot
    # race to migrate the same library or index the same passage twice.
    owns_transaction = not conn.in_transaction
    if owns_transaction:
        conn.execute("BEGIN IMMEDIATE")
    conn.execute("SAVEPOINT lecturelens_search")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK TO lecturelens_search")
        conn.execute("RELEASE lecturelens_search")
        if owns_transaction:
            conn.rollback()
        raise
    else:
        conn.execute("RELEASE lecturelens_search")
        if owns_transaction:
            conn.commit()


# Rebuild passages from stored slides once to add headings for older libraries.
def _migrate_slides(conn, has_materials):
    if (
        not has_materials
        or conn.execute(
            "SELECT 1 FROM search_settings WHERE key = 'slide_context'"
        ).fetchone()
    ):
        return

    for source in conn.execute("""
        SELECT m.document_id, m.original, d.filename
        FROM materials m JOIN documents d ON d.id = m.document_id
        WHERE m.unit = 'Slide' AND lower(d.filename) LIKE '%.pptx'
    """):
        headings = {}
        try:
            _, slides = extract_material(
                source["filename"], source["original"], False, slide_titles=headings
            )
        except Exception as exc:  # noqa: BLE001 -- keep existing text if a decoder fails.
            logging.getLogger(__name__).warning(
                "Slide migration skipped (%s)", type(exc).__name__
            )
            continue
        if any(text.strip() for _, text in slides):
            conn.execute(
                "DELETE FROM chunks WHERE document_id = ?", (source["document_id"],)
            )
            insert_passages(conn, source["document_id"], slides, headings)
    conn.execute("INSERT INTO search_settings VALUES('slide_context', '1')")


def _catalog(conn, *, migrate=True):
    has_materials = (
        conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'materials'"
        ).fetchone()
        is not None
    )
    join = "LEFT JOIN materials m ON m.document_id = d.id" if has_materials else ""
    title = "m.title" if has_materials else "NULL"
    fields = f"""
        c.id, c.document_id, c.content, c.heading, c.page_number, c.chunk_index,
        d.filename, {title} AS title
    """
    passages = f"FROM chunks c JOIN documents d ON d.id = c.document_id {join}"

    init_search_index(conn)
    if migrate:
        _migrate_slides(conn, has_materials)
    return fields, passages


def _prepare_vectors(
    conn, fields, passages, scope, params, max_chunks=-1, *, reset_stale=True
):
    preference = conn.execute(
        "SELECT value FROM search_settings WHERE key='preferred_embedding'"
    ).fetchone()
    preferred = (
        preference["value"]
        if preference
        else os.environ.get("LECTURELENS_EMBEDDING_MODEL")
    )
    bge = _bge_model() if preferred == "bge" else None
    model_key = "lecture-slide-1:" + (BGE if bge is not None else MINILM)
    encode = _encode
    if bge is not None:

        def encode(texts):
            return bge.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    index_key = conn.execute(
        "SELECT value FROM search_settings WHERE key = 'embedding'"
    ).fetchone()
    # Clear stale vectors when the embedding model or input format changes.
    if index_key is None or index_key["value"] != model_key:
        if (
            not reset_stale
            and conn.execute("SELECT 1 FROM vec_chunks LIMIT 1").fetchone()
        ):
            raise RuntimeError(
                "The library search index is using a different embedding model."
            )
        conn.execute("DELETE FROM vec_chunks")
        conn.execute(
            "INSERT OR REPLACE INTO search_settings VALUES('embedding', ?)",
            (model_key,),
        )

    missing = conn.execute(
        f"""
        SELECT {fields} {passages}
        WHERE {scope} AND NOT EXISTS (SELECT 1 FROM vec_chunks v WHERE v.chunk_id = c.id)
        ORDER BY c.id LIMIT ?
    """,
        (*params, max_chunks),
    ).fetchall()
    for start in range(0, len(missing), 32):
        batch = missing[start : start + 32]
        vectors = encode([_passage_text(row) for row in batch])
        conn.executemany(
            "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
            (
                (row["id"], serialize_float32(vector))
                for row, vector in zip(batch, vectors, strict=True)
            ),
        )
    return encode, bge is not None, len(missing)


def index_document_batch(conn, document_id, size=32):
    with _index_transaction(conn):
        fields, passages = _catalog(conn)
        _, _, indexed = _prepare_vectors(
            conn, fields, passages, "d.id = ?", (document_id,), size
        )
    return indexed < size


def index_page(conn, document_id, page_number):
    """Index a corrected page without migrating slides or rebuilding other vectors."""
    with _index_transaction(conn):
        fields, passages = _catalog(conn, migrate=False)
        _prepare_vectors(
            conn,
            fields,
            passages,
            "d.id = ? AND c.page_number = ?",
            (document_id, page_number),
            reset_stale=False,
        )


def _candidates(conn, module_id, question, limit, filters):
    scope, params = filters.scope(module_id)
    with _index_transaction(conn):
        fields, passages = _catalog(conn)
        if not conn.execute(
            f"SELECT 1 {passages} WHERE {scope} LIMIT 1", params
        ).fetchone():
            return [], False
        encode, using_bge, _ = _prepare_vectors(conn, fields, passages, scope, params)
        dense_query = (
            "Represent this sentence for searching relevant passages: " + question
            if using_bge
            else question
        )
        vector = serialize_float32(encode([dense_query])[0])
        dense = conn.execute(
            f"""
            SELECT {fields}, vec_distance_L2(v.embedding, ?) AS distance
            {passages} JOIN vec_chunks v ON v.chunk_id = c.id
            WHERE {scope}
            ORDER BY distance, c.id LIMIT ?
        """,
            (vector, *params, limit),
        ).fetchall()

        # Run full-text matching over the same filtered passages used by vector search.
        keyword = []
        query = keyword_query(question)
        if query:
            keyword = conn.execute(
                f"""
                SELECT {fields}, vec_distance_L2(v.embedding, ?) AS distance
                {passages} JOIN passage_fts ON passage_fts.rowid = c.id
                JOIN vec_chunks v ON v.chunk_id = c.id
                WHERE {scope} AND passage_fts MATCH ?
                ORDER BY bm25(passage_fts, 1.0, 1.2), c.id LIMIT ?
            """,
                (vector, *params, query, limit),
            ).fetchall()

    by_id = {row["id"]: row for row in [*dense, *keyword]}
    order = reciprocal_rank_fusion(
        [row["id"] for row in dense], [row["id"] for row in keyword]
    )
    # For unit vectors, squared L2 distance equals two minus twice the cosine.
    best_cosine = 1 - dense[0]["distance"] ** 2 / 2
    cutoff = BGE_MIN_COSINE if using_bge else MINILM_MIN_COSINE
    return [by_id[passage_id] for passage_id in order[:limit]], best_cosine >= cutoff


def keyword_passages(conn, module_id, question, *, filters=UNFILTERED, expand=True):
    """Find passages by document words within the current library scope."""
    query = keyword_query(expand_query(question) if expand else question)
    if not query:
        return []
    scope, params = filters.scope(module_id)
    with _index_transaction(conn):
        fields, passages = _catalog(conn, migrate=False)
        return conn.execute(
            f"""SELECT {fields} {passages}
                JOIN passage_fts ON passage_fts.rowid=c.id
                WHERE {scope} AND passage_fts MATCH ?
                ORDER BY bm25(passage_fts,1.0,1.2), c.id LIMIT 20""",
            (*params, query),
        ).fetchall()


def search_passages(
    conn: sqlite3.Connection,
    module_id: int | None,
    question: str,
    limit: int = 5,
    *,
    filters: LectureFilters = UNFILTERED,
):
    """Rank a private library or a selected module and keep the original citations."""
    question = question.strip()
    if not question or limit < 1:
        raise ValueError("Enter a question and a positive result limit.")

    expanded = expand_query(question)
    rows, dense_confident = _candidates(
        conn, module_id, expanded, max(20, limit), filters
    )
    if not rows:
        return []

    # Use the cached cross-encoder when available and apply the corresponding relevance cutoff.
    reranker = _reranker()
    if reranker is not None:
        from torch.nn import Identity

        scores = reranker.predict(
            [(expanded, _passage_text(row)) for row in rows],
            activation_fn=Identity(),
            show_progress_bar=False,
        )
        ranked = sorted(zip(scores, rows, strict=True), key=lambda pair: -pair[0])
        if ranked[0][0] < MIN_RERANK_SCORE:
            return []
        return [row for _, row in ranked[:limit]]

    return rows[:limit] if dense_confident else []


def related_sources(conn, chunk_id):
    """Find distinct visual sources in the same module, excluding the cited page."""
    with _index_transaction(conn):
        fields, passages = _catalog(conn)
        anchor = conn.execute(
            f"SELECT {fields}, d.module_id {passages} WHERE c.id=?", (chunk_id,)
        ).fetchone()
        if anchor is None:
            return None, []
        _prepare_vectors(
            conn, fields, passages, "d.module_id=?", (anchor["module_id"],)
        )
        return anchor, conn.execute(
            """
            WITH candidates AS (
                SELECT d.id, d.filename, m.title, m.unit, c.page_number,
                       vec_distance_L2(v.embedding, origin.embedding) AS distance
                FROM chunks c JOIN documents d ON d.id=c.document_id
                JOIN materials m ON m.document_id=d.id
                JOIN vec_chunks v ON v.chunk_id=c.id
                JOIN vec_chunks origin ON origin.chunk_id=?
                WHERE d.module_id=? AND (d.id != ? OR c.page_number != ?)
                  AND ((m.unit='Page' AND lower(d.filename) LIKE '%.pdf')
                    OR (m.unit='Slide' AND lower(d.filename) LIKE '%.pptx'))
            )
            SELECT id, filename, title, unit, page_number FROM candidates
            GROUP BY id, page_number ORDER BY MIN(distance), id, page_number LIMIT 4
            """,
            (
                chunk_id,
                anchor["module_id"],
                anchor["document_id"],
                anchor["page_number"],
            ),
        ).fetchall()


def main():
    parser = argparse.ArgumentParser(
        description="Search the saved passages in one module."
    )
    parser.add_argument("database", type=Path)
    parser.add_argument("module_code")
    parser.add_argument("question")
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Choose an existing LectureLens database file.")
    with closing(get_connection(args.database)) as conn:
        init_db(conn)
        module = conn.execute(
            "SELECT id FROM modules WHERE code = ?", (args.module_code,)
        ).fetchone()
        if module is None:
            parser.error("Choose an existing module.")
        results = search_passages(conn, module["id"], args.question)
        for row in results:
            print(f"{row['filename']}, page {row['page_number']} — {row['content']}")
        if not results:
            print("No confident match. Try a more specific question.")


if __name__ == "__main__":
    main()
