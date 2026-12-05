"""Portable backups of one library's modules, materials, and saved passages."""

import hashlib
import json
from pathlib import PurePosixPath
from tempfile import SpooledTemporaryFile
from zipfile import BadZipFile, ZipFile

from pydantic import BaseModel, Field

from lecturelens.db.connection import ensure_chunk_headings
from lecturelens.services.index_queue import enqueue

MAX_MATERIAL_BYTES = 128 * 1024**2
MAX_ARCHIVE_BYTES = 1024**3
MAX_MANIFEST_BYTES = 32 * 1024**2


class Passage(BaseModel):
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1, max_length=100_000)
    heading: str = Field(default="", max_length=1024)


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


class Module(BaseModel):
    code: str = Field(min_length=1, max_length=1000)
    name: str = Field(min_length=1, max_length=10_000)
    materials: list[Material]


class LibraryBackup(BaseModel):
    version: int
    modules: list[Module]


def export_library(conn):
    spool = SpooledTemporaryFile(max_size=8 * 1024**2, mode="w+b")  # noqa: SIM115 -- the response owns the stream
    try:
        with conn, ZipFile(spool, "w") as archive:
            conn.execute("BEGIN")
            has_heading = any(
                row[1] == "heading" for row in conn.execute("PRAGMA table_info(chunks)")
            )
            heading = "heading" if has_heading else "'' AS heading"
            manifest = {"version": 1, "modules": []}
            size = 0
            for module in conn.execute(
                "SELECT id, code, name FROM modules ORDER BY id"
            ):
                item = {"code": module["code"], "name": module["name"], "materials": []}
                manifest["modules"].append(item)
                for row in conn.execute(
                    """
                    SELECT d.id, d.filename,d.file_hash,d.page_count,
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
                    material = {
                        k: row[k]
                        for k in (
                            "filename",
                            "title",
                            "unit",
                            "page_count",
                            "file_hash",
                        )
                    }
                    material.update(
                        entry=name,
                        scanned=row["scanned"] or 0,
                        weak=row["weak"] or 0,
                        mode=row["mode"] or "off",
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

            added = 0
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
                        added += _restore_material(
                            conn, module_id, item, archive.read(item.entry)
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
    ):
        raise ValueError("The backup contains invalid lecture data.")
    if len({(p.page_number, p.chunk_index) for p in item.passages}) != len(
        item.passages
    ):
        raise ValueError("The backup contains duplicate passage positions.")
    row = conn.execute(
        """INSERT INTO documents(module_id,filename,file_hash,page_count) VALUES (?,?,?,?)
           ON CONFLICT(module_id,file_hash) DO NOTHING RETURNING id""",
        (module_id, item.filename, item.file_hash, item.page_count),
    ).fetchone()
    if row is None:
        return 0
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
    if item.passages:
        enqueue(conn, doc_id)
    return 1
