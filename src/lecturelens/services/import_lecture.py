"""Import a PDF with: python -m lecturelens.services.import_lecture DB MODULE PDF."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import pymupdf

from lecturelens.db.connection import get_connection, init_db
from lecturelens.services.document_store import import_pdf


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save a lecture PDF under a module code.")
    parser.add_argument("database", type=Path, help="Existing or new LectureLens database")
    parser.add_argument("module_code")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--module-name", help="Display name when creating a new module")
    parser.add_argument("--ocr", action="store_true", help="Read image-only pages using local English OCR")
    args = parser.parse_args(argv)
    code = args.module_code.strip()
    if not code:
        parser.error("Enter a module code.")
    if not args.pdf.is_file():
        parser.error(f"PDF file not found: {args.pdf}")

    try:
        with closing(get_connection(args.database)) as conn:
            init_db(conn)
            # Create the module and import the PDF together so a failed import can roll back.
            with conn:
                conn.execute(
                    "INSERT INTO modules (code, name) VALUES (?, ?) ON CONFLICT(code) DO NOTHING",
                    (code, args.module_name or code),
                )
                module = conn.execute("SELECT id FROM modules WHERE code = ?", (code,)).fetchone()
                document_id = import_pdf(conn, module["id"], args.pdf, ocr=args.ocr)
                document = conn.execute(
                    """SELECT filename, page_count,
                              (SELECT COUNT(*) FROM chunks WHERE document_id = documents.id) AS passages
                       FROM documents WHERE id = ?""",
                    (document_id,),
                ).fetchone()
    except (OSError, sqlite3.Error, pymupdf.FileDataError, ValueError) as error:
        parser.exit(1, f"Import failed: {error}\n")

    print(f"{code} | {document['filename']} | Pages: {document['page_count']} | Passages: {document['passages']}")
    if document["passages"] == 0:
        print("No searchable text was extracted from this PDF.")


if __name__ == "__main__":
    main()
