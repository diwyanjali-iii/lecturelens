"""Portable backups of one library's modules, materials, and saved passages."""

import hashlib
import json
from pathlib import PurePosixPath
from tempfile import SpooledTemporaryFile
from typing import Literal
from urllib.parse import parse_qsl
from zipfile import BadZipFile, ZipFile

from pydantic import BaseModel, Field

from lecturelens.db.connection import ensure_chunk_headings
from lecturelens.services.handwriting_review import MAX_REVIEW_TEXT
from lecturelens.services.index_queue import enqueue, init_ingestion
from lecturelens.services.workspace import (
    LectureFilters,
    init_workspace,
    search_parameters,
)

MAX_MATERIAL_BYTES = 128 * 1024**2
MAX_ARCHIVE_BYTES = 1024**3
MAX_MANIFEST_BYTES = 32 * 1024**2


# These models validate the JSON manifest in a portable library backup.
class Passage(BaseModel):
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1, max_length=100_000)
    heading: str = Field(default="", max_length=1024)


class Note(BaseModel):
    source_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    position: int = Field(ge=1, le=2**63 - 1)
    unit: Literal["Page", "Slide"]
    note: str = Field(max_length=4000)
    bookmarked: bool


class Timestamp(BaseModel):
    position: int = Field(ge=1)
    seconds: float = Field(ge=0, allow_inf_nan=False)


class SavedSearch(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    module: str = Field(default="", max_length=1000)
    lecture_entry: str = Field(default="", pattern=r"^(materials/[1-9][0-9]*)?$")
    file_type: str = Field(default="", max_length=20)
    uploaded_from: str = Field(default="", max_length=10)
    uploaded_through: str = Field(default="", max_length=10)


class HandwritingPage(BaseModel):
    page_number: int = Field(ge=1)
    text: str = Field(max_length=MAX_REVIEW_TEXT)
    weak: bool
    corrected: bool


class Material(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    title: str = Field(min_length=1, max_length=10_000)
    unit: str
    page_count: int = Field(ge=0)
    file_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    entry: str = Field(pattern=r"^materials/[1-9][0-9]*$")
    passages: list[Passage]
    scanned: int = Field(default=0, ge=0)
    weak: int = Field(default=0, ge=0)
    mode: str = "off"
    uploaded_at: str | None = Field(
        default=None, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}$"
    )
    notes: list[Note] = Field(default_factory=list)
    timestamps: list[Timestamp] = Field(default_factory=list)
    handwriting_pages: list[HandwritingPage] = Field(default_factory=list)


class Module(BaseModel):
    code: str = Field(min_length=1, max_length=1000)
    name: str = Field(min_length=1, max_length=10_000)
    materials: list[Material]


class LibraryBackup(BaseModel):
    version: int
    modules: list[Module]
    saved_searches: list[SavedSearch] = Field(default_factory=list)


def export_library(conn):
    init_workspace(conn)
    init_ingestion(conn)
    spool = SpooledTemporaryFile(max_size=8 * 1024**2, mode="w+b")  # noqa: SIM115 -- the response owns the stream
    try:
        with conn, ZipFile(spool, "w") as archive:
            conn.execute("BEGIN")
            has_heading = any(
                row[1] == "heading" for row in conn.execute("PRAGMA table_info(chunks)")
            )
            heading = "heading" if has_heading else "'' AS heading"
            manifest = {"version": 1, "modules": []}
            document_entries = {}
            size = 0
            for module in conn.execute(
                "SELECT id, code, name FROM modules ORDER BY id"
            ):
                item = {"code": module["code"], "name": module["name"], "materials": []}
                manifest["modules"].append(item)
                for row in conn.execute(
                    """
                    SELECT d.id, d.filename,d.file_hash,d.page_count,d.uploaded_at,
                           m.title,m.unit,m.original,i.scanned,i.weak,i.mode
                    FROM documents d JOIN materials m ON m.document_id=d.id
                    LEFT JOIN ingestion_info i ON i.document_id=d.id
                    WHERE d.module_id=? ORDER BY d.id
                """,
                    (module["id"],),
                ):
                    size += len(row["original"])
                    if size > MAX_ARCHIVE_BYTES - MAX_MANIFEST_BYTES:
                        raise ValueError(
                            "This library is too large for a single backup."
                        )
                    name = f"materials/{row['id']}"
                    archive.writestr(name, row["original"])
                    document_entries[str(row["id"])] = name
                    material = {
                        k: row[k]
                        for k in (
                            "filename",
                            "title",
                            "unit",
                            "page_count",
                            "file_hash",
                            "uploaded_at",
                        )
                    }
                    material.update(
                        entry=name,
                        scanned=row["scanned"] or 0,
                        weak=row["weak"] or 0,
                        mode=row["mode"] or "off",
                        notes=[
                            dict(note)
                            for note in conn.execute(
                                """SELECT source_hash, position, unit, note, bookmarked
                                   FROM study_notes WHERE document_id=?""",
                                (row["id"],),
                            )
                        ],
                        timestamps=[
                            dict(timestamp)
                            for timestamp in conn.execute(
                                "SELECT position, seconds FROM media_timestamps WHERE document_id=?",
                                (row["id"],),
                            )
                        ],
                        handwriting_pages=[
                            dict(page)
                            for page in conn.execute(
                                """SELECT page_number, text, weak, corrected FROM handwriting_pages
                                   WHERE document_id=? ORDER BY page_number""",
                                (row["id"],),
                            )
                        ],
                        passages=[
                            dict(chunk)
                            for chunk in conn.execute(
                                f"SELECT page_number,chunk_index,content,{heading} FROM chunks "
                                "WHERE document_id=? ORDER BY page_number, chunk_index",
                                (row["id"],),
                            )
                        ],
                    )
                    item["materials"].append(material)
            # Map lecture filters to archive entries because database IDs can change on restore.
            manifest["saved_searches"] = []
            for row in conn.execute(
                "SELECT parameters FROM study_searches WHERE saved_at IS NOT NULL ORDER BY saved_at, id"
            ):
                params = dict(parse_qsl(row["parameters"], keep_blank_values=True))
                lecture = params.pop("lecture", "")
                if lecture and lecture not in document_entries:
                    continue
                params["lecture_entry"] = document_entries.get(lecture, "")
                manifest["saved_searches"].append(params)
            payload = json.dumps(manifest, ensure_ascii=False).encode()
            if len(payload) > MAX_MANIFEST_BYTES:
                raise ValueError("This library is too large for a single backup.")
            archive.writestr("manifest.json", payload)
    except BaseException:
        spool.close()
        raise
    spool.seek(0)
    return spool


def import_library(conn, file):
    """Merge into the signed-in library atomically and queue new passages."""
    init_workspace(conn)
    init_ingestion(conn)
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    if size > MAX_ARCHIVE_BYTES:
        raise ValueError("Choose a LectureLens backup under 1 GB.")
    try:
        with ZipFile(file) as archive:
            info = archive.infolist()
            entries = {item.filename: item for item in info}
            if (
                len(entries) != len(info)
                or sum(item.file_size for item in info) > MAX_ARCHIVE_BYTES
            ):
                raise ValueError("Invalid backup entries or expanded backup size.")
            if entries["manifest.json"].file_size > MAX_MANIFEST_BYTES:
                raise ValueError("The backup manifest is too large.")
            backup = LibraryBackup.model_validate_json(archive.read("manifest.json"))
            if backup.version != 1:
                raise ValueError("This backup format is unavailable.")
            if len({module.code for module in backup.modules}) != len(backup.modules):
                raise ValueError("Backup module codes must be unique.")
            materials = [item for module in backup.modules for item in module.materials]
            if len({m.entry for m in materials}) != len(materials) or set(entries) != {
                "manifest.json",
                *(m.entry for m in materials),
            }:
                raise ValueError("The backup does not match its manifest.")

            # Merge the validated archive in one transaction so a late failure rolls back the restore.
            added = 0
            document_ids = {}
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                ensure_chunk_headings(conn)
                for module in backup.modules:
                    conn.execute(
                        "INSERT INTO modules (code,name) VALUES (?,?) ON CONFLICT(code) DO NOTHING",
                        (module.code, module.name),
                    )
                    module_id = conn.execute(
                        "SELECT id FROM modules WHERE code=?", (module.code,)
                    ).fetchone()[0]
                    for item in module.materials:
                        if entries[item.entry].file_size > MAX_MATERIAL_BYTES:
                            raise ValueError(
                                "A backup file exceeds the lecture size limit."
                            )
                        doc_id, inserted = _restore_material(
                            conn, module_id, item, archive.read(item.entry)
                        )
                        document_ids[item.entry] = doc_id
                        added += inserted
                for saved in backup.saved_searches:
                    fields = saved.model_dump()
                    entry = fields.pop("lecture_entry")
                    if entry:
                        fields["lecture"] = str(document_ids[entry])
                    filters = LectureFilters.read(fields)
                    parameters = search_parameters(
                        saved.question, saved.module, filters
                    )
                    conn.execute(
                        """INSERT INTO study_searches(parameters, question, saved_at)
                           VALUES (?, ?, CURRENT_TIMESTAMP) ON CONFLICT(parameters)
                           DO UPDATE SET saved_at=coalesce(study_searches.saved_at, excluded.saved_at)""",
                        (parameters, saved.question),
                    )
            return added, len(materials) - added
    except (BadZipFile, KeyError, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Choose a valid LectureLens backup.") from exc


def _restore_material(conn, module_id, item, data):
    if (
        PurePosixPath(item.filename).name != item.filename
        or item.filename in {".", ".."}
        or "\\" in item.filename
        or any(ord(char) < 32 or ord(char) == 127 for char in item.filename)
        or item.unit
        not in {"Page", "Slide", "Sheet", "Segment", "Image", "Document", "File"}
        or item.mode not in {"off", "printed", "handwriting"}
        or hashlib.sha256(data).hexdigest() != item.file_hash
        or item.weak > item.scanned
        or any(p.page_number > item.page_count for p in item.passages)
        or any(
            p.page_number > item.page_count
            or item.unit not in {"Page", "Image", "Slide"}
            or (p.weak and p.corrected)
            or (item.mode != "handwriting" and not p.corrected)
            for p in item.handwriting_pages
        )
        or len({p.page_number for p in item.handwriting_pages})
        != len(item.handwriting_pages)
        or any(
            t.position > item.page_count or item.unit != "Segment"
            for t in item.timestamps
        )
        or any(
            n.source_hash == item.file_hash
            and (n.position > item.page_count or n.unit != item.unit)
            for n in item.notes
        )
    ):
        raise ValueError("The backup contains invalid lecture data.")
    if len({(p.page_number, p.chunk_index) for p in item.passages}) != len(
        item.passages
    ):
        raise ValueError("The backup contains duplicate passage positions.")
    row = conn.execute(
        """INSERT INTO documents(module_id,filename,file_hash,page_count,uploaded_at)
           VALUES (?,?,?,?,coalesce(?,CURRENT_TIMESTAMP))
           ON CONFLICT(module_id,file_hash) DO NOTHING RETURNING id""",
        (module_id, item.filename, item.file_hash, item.page_count, item.uploaded_at),
    ).fetchone()
    # Re-use a same-module copy of the file and merge associated study records.
    if row is None:
        doc_id = conn.execute(
            "SELECT id FROM documents WHERE module_id=? AND file_hash=?",
            (module_id, item.file_hash),
        ).fetchone()[0]
    else:
        doc_id = row[0]
        conn.execute(
            "INSERT INTO materials(document_id,title,unit,original) VALUES (?,?,?,?)",
            (doc_id, item.title, item.unit, data),
        )
        conn.execute(
            "INSERT INTO ingestion_info VALUES (?,?,?,?)",
            (doc_id, item.scanned, item.weak, item.mode),
        )
        conn.executemany(
            "INSERT INTO chunks(document_id,page_number,chunk_index,content,heading) VALUES (?,?,?,?,?)",
            [
                (doc_id, p.page_number, p.chunk_index, p.content, p.heading)
                for p in item.passages
            ],
        )
        conn.executemany(
            "INSERT INTO handwriting_pages VALUES (?, ?, ?, ?, ?)",
            [
                (doc_id, p.page_number, p.text, p.weak, p.corrected)
                for p in item.handwriting_pages
            ],
        )
        if item.passages:
            enqueue(conn, doc_id)
    conn.executemany(
        """INSERT INTO study_notes(document_id,source_hash,position,unit,note,bookmarked)
           VALUES (?,?,?,?,?,?) ON CONFLICT(document_id,source_hash,position) DO NOTHING""",
        [
            (doc_id, n.source_hash, n.position, n.unit, n.note, n.bookmarked)
            for n in item.notes
        ],
    )
    conn.executemany(
        """INSERT INTO media_timestamps(document_id,position,seconds)
           VALUES (?,?,?) ON CONFLICT(document_id,position) DO NOTHING""",
        [(doc_id, t.position, t.seconds) for t in item.timestamps],
    )
    return doc_id, row is not None
