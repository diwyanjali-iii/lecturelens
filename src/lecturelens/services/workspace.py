"""Private study records and search filters for one LectureLens library."""

import json
import re
import secrets
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

MEDIA_TYPES = {
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
    ".m4v": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}
EXTENSION = re.compile(r"[a-z0-9]{1,20}")


def media_type(filename):
    return MEDIA_TYPES.get(Path(filename).suffix.lower())


def file_type(filename):
    suffix = Path(filename).suffix.lower()[1:]
    return suffix if EXTENSION.fullmatch(suffix) else ""


@dataclass(frozen=True)
class LectureFilters:
    lecture: int | None = None
    file_type: str = ""
    uploaded_from: date | None = None
    uploaded_through: date | None = None

    def __post_init__(self):
        if self.lecture is not None and not 0 < self.lecture <= 2**63 - 1:
            raise ValueError("Choose a valid lecture.")
        if self.file_type and not EXTENSION.fullmatch(self.file_type):
            raise ValueError("Choose a valid file type.")
        if (
            self.uploaded_from
            and self.uploaded_through
            and self.uploaded_from > self.uploaded_through
        ):
            raise ValueError("The start date must be on or before the end date.")

    def params(self):
        return {key: value for key, value in asdict(self).items() if value}

    # Create a shared parameterized filter for keyword and vector search.
    def scope(self, module_id):
        conditions, values = ["1 = 1"], []
        if module_id is not None:
            conditions.append("d.module_id = ?")
            values.append(module_id)
        if self.lecture is not None:
            conditions.append("d.id = ?")
            values.append(self.lecture)
        if self.file_type:
            conditions.append("lower(d.filename) LIKE ?")
            values.append("%." + self.file_type)
        if self.uploaded_from:
            conditions.append("substr(d.uploaded_at, 1, 10) >= ?")
            values.append(self.uploaded_from.isoformat())
        if self.uploaded_through:
            conditions.append("substr(d.uploaded_at, 1, 10) <= ?")
            values.append(self.uploaded_through.isoformat())
        return " AND ".join(conditions), tuple(values)

    @classmethod
    def read(cls, values):
        lecture = values.get("lecture", "")
        start = values.get("uploaded_from", "")
        end = values.get("uploaded_through", "")
        return cls(
            int(lecture) if lecture else None,
            values.get("file_type", "").lower(),
            date.fromisoformat(start) if start else None,
            date.fromisoformat(end) if end else None,
        )


UNFILTERED = LectureFilters()


# Keep study notes, saved searches, and exact media offsets inside the private library.
def init_workspace(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS study_notes (
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            source_hash TEXT NOT NULL,
            position INTEGER NOT NULL,
            unit TEXT NOT NULL,
            note TEXT NOT NULL,
            bookmarked INTEGER NOT NULL CHECK(bookmarked IN (0, 1)),
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(document_id, source_hash, position)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS study_searches (
            id INTEGER PRIMARY KEY,
            parameters TEXT NOT NULL UNIQUE,
            question TEXT NOT NULL,
            searched_at TEXT,
            saved_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS media_timestamps (
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            seconds REAL NOT NULL CHECK(seconds >= 0),
            PRIMARY KEY(document_id, position)
        )
    """)


def remember_page(conn, kind, payload):
    """Keep a bounded set of views that the browser can reopen with GET."""
    token = secrets.token_urlsafe(18)
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS navigation_views (
                id INTEGER PRIMARY KEY,
                token TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)
        conn.execute(
            "INSERT INTO navigation_views(token,kind,payload) VALUES(?,?,?)",
            (token, kind, json.dumps(payload)),
        )
        conn.execute(
            """DELETE FROM navigation_views WHERE id IN (
               SELECT id FROM navigation_views WHERE kind=? ORDER BY id DESC
               LIMIT -1 OFFSET 40
            )""",
            (kind,),
        )
    return token


def remembered_page(conn, kind, token):
    if (
        not token
        or not conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='navigation_views'"
        ).fetchone()
    ):
        return None
    row = conn.execute(
        "SELECT payload FROM navigation_views WHERE token=? AND kind=?", (token, kind)
    ).fetchone()
    return json.loads(row["payload"]) if row else None


def search_parameters(question, module, filters):
    return urlencode({"question": question, "module": module, **filters.params()})


# Track saved and recent searches independently so clearing one preserves the other.
def record_search(conn, question, parameters, *, save=False):
    column = "saved_at" if save else "searched_at"
    with conn:
        conn.execute(
            f"""INSERT INTO study_searches(parameters, question, {column})
                VALUES (?, ?, strftime('%Y-%m-%d %H:%M:%f', 'now'))
                ON CONFLICT(parameters) DO UPDATE SET {column}=excluded.{column}""",
            (parameters, question),
        )
        if not save:
            conn.execute("""
                UPDATE study_searches SET searched_at=NULL
                WHERE id IN (
                    SELECT id FROM study_searches WHERE searched_at IS NOT NULL
                    ORDER BY searched_at DESC, id DESC LIMIT -1 OFFSET 30
                )
            """)
            clear_unused_searches(conn)


def clear_unused_searches(conn):
    conn.execute(
        "DELETE FROM study_searches WHERE searched_at IS NULL AND saved_at IS NULL"
    )


def stored_searches(conn, *, saved):
    column = "saved_at" if saved else "searched_at"
    return conn.execute(
        f"""SELECT id, parameters, question, {column} AS recorded_at
            FROM study_searches WHERE {column} IS NOT NULL
            ORDER BY {column} DESC, id DESC"""
    ).fetchall()


def stored_notes(conn):
    return conn.execute("""
        SELECT d.id, d.filename, d.file_hash, m.title, mod.name AS module_name,
               n.source_hash, n.position, n.unit, n.note, n.bookmarked
        FROM study_notes n JOIN documents d ON d.id=n.document_id
        JOIN materials m ON m.document_id=d.id JOIN modules mod ON mod.id=d.module_id
        ORDER BY n.updated_at DESC, d.id, n.position
    """).fetchall()


def result_timestamps(conn, results, sources):
    markers = {}
    for hit in results:
        doc_id, position = hit["document_id"], hit["page_number"]
        source = sources.get(doc_id)
        if (
            not source
            or source["unit"] != "Segment"
            or not media_type(source["filename"])
        ):
            continue
        row = conn.execute(
            "SELECT seconds FROM media_timestamps WHERE document_id=? AND position=?",
            (doc_id, position),
        ).fetchone()
        if row is not None:
            markers[hit["id"]] = row["seconds"]
            continue
        # Older recordings have a minute:second marker in their first passage.
        first = conn.execute(
            """SELECT content FROM chunks WHERE document_id=? AND page_number=?
               ORDER BY chunk_index LIMIT 1""",
            (doc_id, position),
        ).fetchone()
        legacy = (
            re.match(r"^\[(\d{1,8}):([0-5]\d)\]", first["content"]) if first else None
        )
        if legacy:
            minutes, seconds = map(int, legacy.groups())
            markers[hit["id"]] = minutes * 60 + seconds
    return markers


def timestamp_label(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


# Translate a supported browser byte range into offsets for seeking within a recording.
def media_range(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", header)
    if not match or not any(match.groups()) or not size:
        raise ValueError("Invalid media range.")
    first, last = match.groups()
    if not first:
        count = int(last)
        if not count:
            raise ValueError("Invalid media range.")
        return max(0, size - count), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start > end:
        raise ValueError("Invalid media range.")
    return start, end
