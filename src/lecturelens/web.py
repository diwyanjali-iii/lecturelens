"""Local LectureLens web interface. Start with python -m lecturelens.web."""

import hashlib
import logging
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Event, Thread
from typing import Annotated
from urllib.parse import urlencode

import pymupdf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from jinja2 import Environment, PackageLoader, select_autoescape
from starlette.middleware.trustedhost import TrustedHostMiddleware

from lecturelens.accounts import Accounts
from lecturelens.db.connection import get_connection, init_db, init_search_index
from lecturelens.services.answers import LocalAnswerUnavailable, generate_answer
from lecturelens.services.backup import (
    MAX_MATERIAL_BYTES,
    export_library,
    import_library,
)
from lecturelens.services.document_store import insert_passages, store_pages
from lecturelens.services.index_queue import enqueue, init_ingestion, run_worker
from lecturelens.services.lecture_files import extract_material
from lecturelens.services.pdf_extractor import (
    OCRReport,
    OCRSetupError,
    PDFPageLimitError,
    configured_page_limit,
)
from lecturelens.services.search import BGE, search_passages
from lecturelens.services.slide_preview import page_image, powerpoint_slide_image


def create_app(database: Path = Path("lectures.db"), *, background_indexing=True):
    accounts = Accounts(database.parent / (database.stem + ".accounts"))

    @asynccontextmanager
    async def lifespan(_app):
        stop = Event()
        worker = None
        if background_indexing:
            worker = Thread(target=run_worker, args=(accounts.root, stop), daemon=True)
            worker.start()
        try:
            yield
        finally:
            stop.set()
            if worker is not None:
                worker.join(timeout=2)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    templates = Environment(
        loader=PackageLoader("lecturelens", "templates"), autoescape=select_autoescape()
    )
    templates.globals["pdf_page_limit"] = configured_page_limit()
    folder = Path(__file__).with_name("templates")

    @app.get("/assets/navbar-logo.jpg", response_class=FileResponse)
    def navbar_logo():
        return FileResponse(
            folder.parent / "assets" / "navbar-logo.jpg", media_type="image/jpeg"
        )

    @app.get("/preview-version")
    def preview_version():
        return str(max(p.stat().st_mtime_ns for p in folder.iterdir() if p.is_file()))

    def page(request, **values):
        token = request.cookies.get("ll_csrf") or secrets.token_urlsafe(32)
        html = templates.get_template(values.pop("template", "study.html")).render(
            csrf=token, preview_version=preview_version(), **values
        )
        response = HTMLResponse(
            html,
            status_code=values.get("status", 200),
            headers={"Cache-Control": "no-store"},
        )
        response.set_cookie("ll_csrf", token, httponly=True, samesite="strict")
        return response

    def check(request, csrf):
        actual = request.cookies.get("ll_csrf", "")
        if not actual or not secrets.compare_digest(actual.encode(), csrf.encode()):
            raise HTTPException(403, "Reload the page and try again.")

    def current(request):
        return accounts.user(request.cookies.get("ll_session"))

    def library(user):
        conn = get_connection(accounts.root / (user["library"] + ".db"))
        init_ingestion(conn)
        return conn

    def redirect(path, **params):
        return RedirectResponse(
            path + ("?" + urlencode(params) if params else ""), status_code=303
        )

    @app.get("/login")
    @app.get("/signup")
    def auth_page(request: Request):
        if current(request):
            return redirect("/")
        return page(request, template="auth.html", signup=request.url.path == "/signup")

    @app.post("/login")
    @app.post("/signup")
    def authenticate(
        request: Request,
        username: str = Form(),
        password: str = Form(),
        csrf: str = Form(),
    ):
        check(request, csrf)
        username = username.strip()
        signup = request.url.path == "/signup"

        def reject(message):
            return page(
                request,
                template="auth.html",
                signup=signup,
                message=message,
                username=username,
                status=400,
            )

        if not 1 <= len(username) <= 80 or len(password) > 512:
            return reject(
                "Enter a username of up to 80 characters and a valid password."
            )
        if signup:
            if len(password) < 8:
                return reject("Choose a password with at least 8 characters.")
            try:
                accounts.register(username, password)
            except sqlite3.IntegrityError:
                return reject("This username is already in use.")
        if not signup:
            retry_after = accounts.reserve_login(
                username, request.client.host if request.client else "local"
            )
            if retry_after:
                limited = reject(
                    "Too many sign-in attempts. Wait a few minutes and try again."
                )
                limited.status_code = 429
                limited.headers["Retry-After"] = str(retry_after)
                return limited
        session = accounts.login(username, password)
        if not session:
            return reject("The username or password was incorrect.")
        with closing(library(accounts.user(session))) as conn:
            init_db(conn)
            conn.execute("""CREATE TABLE IF NOT EXISTS materials (
                document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                title TEXT NOT NULL, unit TEXT NOT NULL, original BLOB NOT NULL)""")
            conn.commit()
        response = redirect("/")
        response.set_cookie(
            "ll_session", session, max_age=604800, httponly=True, samesite="strict"
        )
        response.set_cookie(
            "ll_csrf", secrets.token_urlsafe(32), httponly=True, samesite="strict"
        )
        return response

    def settings_page(request, conn, user, *, message="", status=200):
        explicit = None
        if conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='search_settings'"
        ).fetchone():
            explicit = conn.execute(
                "SELECT value FROM search_settings WHERE key='preferred_embedding'"
            ).fetchone()
        model = (
            explicit["value"]
            if explicit
            else os.environ.get("LECTURELENS_EMBEDDING_MODEL", "minilm")
        )
        return page(
            request,
            user=user,
            template="settings.html",
            model=model,
            message=message,
            status=status,
        )

    @app.get("/settings")
    def settings(request: Request):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            return settings_page(request, conn, user)

    @app.post("/settings/model")
    def set_model(request: Request, embedding: str = Form(), csrf: str = Form()):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn:
            if embedding not in ("minilm", "bge"):
                raise HTTPException(400, "Choose a supported embedding model.")
            if embedding == "bge":
                from huggingface_hub import try_to_load_from_cache

                if not isinstance(
                    try_to_load_from_cache(BGE, "model.safetensors"), str
                ):
                    return settings_page(
                        request,
                        conn,
                        user,
                        status=400,
                        message="Cache BGE using the README setup command before switching.",
                    )
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                init_search_index(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO search_settings VALUES('preferred_embedding', ?)",
                    (embedding,),
                )
                conn.execute("DELETE FROM vec_chunks")
                conn.execute(
                    """INSERT INTO index_jobs(document_id) SELECT document_id FROM chunks
                       WHERE true GROUP BY document_id
                       ON CONFLICT(document_id) DO UPDATE SET failed=0"""
                )
            return settings_page(
                request,
                conn,
                user,
                message="Model saved. Existing lectures are queued for re-indexing.",
            )

    @app.get("/settings/backup")
    def download_backup(request: Request):
        user = current(request)
        if not user:
            return redirect("/login")
        try:
            with closing(library(user)) as conn:
                archive = export_library(conn)
        except ValueError as exc:
            raise HTTPException(413, str(exc)) from exc

        def stream():
            with archive:
                while block := archive.read(256 * 1024):
                    yield block

        return StreamingResponse(
            stream(),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="lecturelens-backup.zip"',
                "Cache-Control": "private, no-store",
            },
        )

    @app.post("/settings/restore")
    def restore_backup(
        request: Request, backup: Annotated[UploadFile, File()], csrf: str = Form()
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn:
            try:
                added, duplicates = import_library(conn, backup.file)
            except ValueError as exc:
                return settings_page(
                    request,
                    conn,
                    user,
                    status=400,
                    message=f"Could not restore the backup. {str(exc).splitlines()[0]}",
                )
            return settings_page(
                request,
                conn,
                user,
                message=f"Restored {added} lectures and skipped {duplicates} duplicates.",
            )

    @app.post("/logout")
    def logout(request: Request, csrf: str = Form()):
        check(request, csrf)
        accounts.logout(request.cookies.get("ll_session", ""))
        response = redirect("/login")
        response.delete_cookie("ll_session")
        response.delete_cookie("ll_csrf")
        return response

    def render(
        request,
        conn,
        user,
        module,
        question="",
        results=None,
        message="",
        status=200,
        no_confident_match=False,
        answer=None,
        answer_message="",
    ):
        modules = conn.execute("SELECT * FROM modules ORDER BY name, code").fetchall()
        active = next((m for m in modules if m["code"] == module), None)
        docs = []
        if active:
            docs = conn.execute(
                """SELECT d.id,d.filename,m.title,m.unit,count(c.id) AS passages,
                       i.scanned, i.weak, i.mode
                FROM documents d JOIN materials m ON m.document_id=d.id
                LEFT JOIN chunks c ON c.document_id=d.id
                LEFT JOIN ingestion_info i ON i.document_id=d.id
                WHERE d.module_id=? GROUP BY d.id ORDER BY m.title""",
                (active["id"],),
            ).fetchall()
        sources = {}
        if results:
            ids = tuple(dict.fromkeys(hit["document_id"] for hit in results))
            placeholders = ", ".join("?" for _ in ids)
            sources = {
                row["id"]: row
                for row in conn.execute(
                    f"""SELECT d.id, d.filename, m.title, m.unit, modules.name AS module_name
                    FROM documents d JOIN materials m ON m.document_id = d.id
                    JOIN modules ON modules.id = d.module_id
                    WHERE d.id IN ({placeholders})""",
                    ids,
                )
            }
        return page(
            request,
            user=user,
            modules=modules,
            active=active,
            docs=docs,
            question=question,
            results=results,
            no_confident_match=no_confident_match,
            answer=answer,
            answer_message=answer_message,
            by_id=sources,
            message=message,
            status=status,
        )

    @app.get("/")
    def home(request: Request, module: str = ""):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            return render(request, conn, user, module)

    @app.post("/modules")
    def create_module(
        request: Request, name: str = Form(), code: str = Form(), csrf: str = Form()
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        code, name = code.strip(), name.strip()
        with closing(library(user)) as conn, conn:
            if not code or not name:
                return render(
                    request,
                    conn,
                    user,
                    "",
                    message="Enter a module name and code.",
                    status=400,
                )
            try:
                conn.execute("INSERT INTO modules(code,name) VALUES(?,?)", (code, name))
            except sqlite3.IntegrityError:
                return render(
                    request,
                    conn,
                    user,
                    "",
                    message="That module code already exists.",
                    status=400,
                )
        return redirect("/", module=code)

    @app.post("/modules/{module_id}/remove")
    def remove_module(request: Request, module_id: int, csrf: str = Form()):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn, conn:
            conn.execute("DELETE FROM modules WHERE id = ?", (module_id,))
        return redirect("/")

    @app.get("/search")
    def search(request: Request, question: str, module: str = ""):
        return search_view(request, question, module)

    @app.post("/answer")
    def answer(
        request: Request,
        question: str = Form(),
        module: str = Form(""),
        csrf: str = Form(),
    ):
        check(request, csrf)
        return search_view(request, question, module, with_answer=True)

    def search_view(request, question, module, *, with_answer=False):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            module_id = None
            if module:
                row = conn.execute(
                    "SELECT id FROM modules WHERE code=?", (module,)
                ).fetchone()
                if row is None:
                    return render(
                        request,
                        conn,
                        user,
                        module,
                        question,
                        message="This module could not be found.",
                        status=404,
                    )
                module_id = row["id"]
            if not question.strip():
                return render(
                    request,
                    conn,
                    user,
                    module,
                    question,
                    message="Enter a question.",
                    status=400,
                )
            hits = search_passages(conn, module_id, question)
            has_passages = (
                bool(hits)
                or conn.execute(
                    """SELECT 1 FROM chunks c JOIN documents d ON d.id = c.document_id
                   WHERE (? IS NULL OR d.module_id = ?) LIMIT 1""",
                    (module_id, module_id),
                ).fetchone()
                is not None
            )
            answer = None
            answer_message = ""
            if with_answer and hits:
                try:
                    answer = generate_answer(question, hits)
                except LocalAnswerUnavailable as exc:
                    answer_message = str(exc)
            return render(
                request,
                conn,
                user,
                module,
                question,
                hits,
                no_confident_match=has_passages and not hits,
                answer=answer,
                answer_message=answer_message,
            )

    def read_upload(material):
        filename = Path((material.filename or "").replace("\\", "/")).name.strip()
        if (
            filename in {"", ".", ".."}
            or len(filename.encode()) > 255
            or any(ord(char) < 32 or ord(char) == 127 for char in filename)
        ):
            raise HTTPException(400, "Choose a valid lecture filename.")
        data = material.file.read(MAX_MATERIAL_BYTES + 1)
        if not data:
            raise HTTPException(400, "The selected lecture file is empty.")
        if len(data) > MAX_MATERIAL_BYTES:
            raise HTTPException(413, "Choose a file under 128 MB.")
        return filename, data

    def decode_material(filename, data, ocr, handwritten):
        slide_titles = {}
        report = OCRReport()
        try:
            unit, pages = extract_material(
                filename,
                data,
                ocr,
                slide_titles=slide_titles,
                ocr_report=report,
                handwritten=handwritten,
            )
        except PDFPageLimitError as exc:
            raise HTTPException(413, str(exc)) from exc
        except OCRSetupError as exc:
            if ocr or handwritten:
                raise HTTPException(400, str(exc)) from exc
            unit, pages = "File", []
        except Exception as exc:  # noqa: BLE001 -- optional decoders use different errors
            logging.getLogger(__name__).warning(
                "Attachment stored without indexing (%s)", type(exc).__name__
            )
            unit, pages = "File", []
        return unit, pages, slide_titles if unit == "Slide" else None, report

    def record_import(conn, doc_id, pages, report):
        conn.execute(
            """INSERT INTO ingestion_info VALUES (?, ?, ?, ?)
               ON CONFLICT(document_id) DO UPDATE SET
               scanned=excluded.scanned, weak=excluded.weak, mode=excluded.mode
               WHERE excluded.mode <> 'off' OR ingestion_info.mode = 'off'""",
            (doc_id, len(report.scanned), len(report.weak), report.mode),
        )
        if any(text.strip() for _, text in pages):
            enqueue(conn, doc_id)

    def save_material(conn, module_id, material, title, ocr, handwritten):
        filename, data = read_upload(material)
        unit, pages, headings, report = decode_material(
            filename, data, ocr, handwritten
        )
        default_title = Path(filename).stem.strip() or filename
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            doc_id = store_pages(
                conn,
                module_id,
                filename,
                data,
                pages,
                backfill=True,
                slide_titles=headings,
            )
            conn.execute(
                """INSERT INTO materials (document_id, title, unit, original)
                   VALUES (?, ?, ?, ?) ON CONFLICT(document_id) DO NOTHING""",
                (doc_id, title or default_title, unit, data),
            )
            if title:
                set_lecture_title(conn, doc_id, title)
            if pages:
                conn.execute(
                    "UPDATE materials SET unit=? WHERE document_id=?", (unit, doc_id)
                )
                conn.execute(
                    "UPDATE documents SET page_count=? WHERE id=?", (len(pages), doc_id)
                )
            record_import(conn, doc_id, pages, report)

    @app.get("/index-progress")
    def index_progress(request: Request, module: str = ""):
        user = current(request)
        if not user:
            raise HTTPException(401)
        with closing(library(user)) as conn:
            return [
                dict(row)
                for row in conn.execute(
                    """SELECT d.id, count(c.id) AS total, count(v.chunk_id) AS indexed,
                              coalesce(j.failed, 0) AS failed,
                              j.document_id IS NOT NULL AS queued
                       FROM documents d JOIN modules m ON m.id=d.module_id
                       LEFT JOIN chunks c ON c.document_id=d.id
                       LEFT JOIN vec_chunks v ON v.chunk_id=c.id
                       LEFT JOIN index_jobs j ON j.document_id=d.id
                       WHERE m.code=? GROUP BY d.id""",
                    (module,),
                )
            ]

    @app.post("/import")
    def upload(
        request: Request,
        module: str = Form(),
        csrf: str = Form(),
        material: Annotated[list[UploadFile], File()] = ...,
        ocr: bool = Form(False),
        handwritten: bool = Form(False),
        title: str = Form(""),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        if len(material) > 30:
            raise HTTPException(413, "Import up to 30 files at a time.")
        with closing(library(user)) as conn:
            row = conn.execute(
                "SELECT id FROM modules WHERE code=?", (module,)
            ).fetchone()
            if not row:
                return render(
                    request, conn, user, module, message="Choose a module.", status=400
                )

            # Honor explicit titles from existing single-file clients.
            custom_title = title.strip() if len(material) == 1 else ""
            errors = []
            failure_status = 400
            for upload_file in material:
                try:
                    save_material(
                        conn, row["id"], upload_file, custom_title, ocr, handwritten
                    )
                except HTTPException as exc:
                    failure_status = exc.status_code
                    name = upload_file.filename or "Unnamed file"
                    errors.append(f"{name}: {exc.detail}")

            if errors:
                imported = len(material) - len(errors)
                message = " ".join(errors)
                if len(material) > 1:
                    message = f"Imported {imported} of {len(material)} files. {message}"
                return render(
                    request,
                    conn,
                    user,
                    module,
                    message=message,
                    status=200 if imported else failure_status,
                )
        return redirect("/", module=module)

    def set_lecture_title(conn, doc_id, title):
        updated = conn.execute(
            "UPDATE materials SET title = ? WHERE document_id = ? AND title <> ?",
            (title, doc_id, title),
        )
        if updated.rowcount:
            conn.execute(
                "DELETE FROM vec_chunks WHERE chunk_id IN "
                "(SELECT id FROM chunks WHERE document_id = ?)",
                (doc_id,),
            )
            enqueue(conn, doc_id)

    @app.post("/files/{doc_id}/rename")
    def rename_lecture(
        request: Request, doc_id: int, title: str = Form(), csrf: str = Form()
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn, conn:
            source = conn.execute(
                """SELECT modules.code FROM materials
                   JOIN documents ON documents.id = materials.document_id
                   JOIN modules ON modules.id = documents.module_id
                   WHERE materials.document_id = ?""",
                (doc_id,),
            ).fetchone()
            if not source:
                raise HTTPException(404, "Lecture unavailable.")
            if not title.strip():
                return render(
                    request,
                    conn,
                    user,
                    source["code"],
                    message="Enter a lecture title.",
                    status=400,
                )
            set_lecture_title(conn, doc_id, title.strip())
        return redirect("/", module=source["code"])

    @app.post("/files/{doc_id}/replace")
    def replace_lecture(
        request: Request,
        doc_id: int,
        csrf: str = Form(),
        material: Annotated[UploadFile | None, File()] = None,
        ocr: bool = Form(False),
        handwritten: bool = Form(False),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn:
            source = conn.execute(
                """SELECT d.filename, d.module_id, d.file_hash, m.original, modules.code
                   FROM documents d JOIN materials m ON m.document_id=d.id
                   JOIN modules ON modules.id=d.module_id WHERE d.id=?""",
                (doc_id,),
            ).fetchone()
            if source is None:
                raise HTTPException(404, "Lecture unavailable.")
            if material is not None and not material.filename:
                material = None
            if material is None and not (ocr or handwritten):
                raise HTTPException(400, "Choose a replacement file or run OCR.")
            filename, data = (
                read_upload(material)
                if material
                else (source["filename"], source["original"])
            )
            unit, pages, headings, report = decode_material(
                filename, data, ocr, handwritten
            )
            digest = hashlib.sha256(data).hexdigest()
            if not pages:
                return render(
                    request,
                    conn,
                    user,
                    source["code"],
                    message="Unable to read the new content. The original lecture is still available.",
                    status=400,
                )
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    changed = conn.execute(
                        """UPDATE documents SET filename=?,file_hash=?,page_count=?
                           WHERE id=? AND file_hash=?""",
                        (filename, digest, len(pages), doc_id, source["file_hash"]),
                    )
                    if changed.rowcount != 1:
                        raise HTTPException(
                            409, "The lecture changed. Reload and try again."
                        )
                    conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
                    insert_passages(conn, doc_id, pages, headings)
                    conn.execute(
                        "UPDATE materials SET original=?,unit=? WHERE document_id=?",
                        (data, unit, doc_id),
                    )
                    conn.execute(
                        "DELETE FROM ingestion_info WHERE document_id=?", (doc_id,)
                    )
                    record_import(conn, doc_id, pages, report)
            except sqlite3.IntegrityError:
                return render(
                    request,
                    conn,
                    user,
                    source["code"],
                    message="This file is already in the module.",
                    status=409,
                )
        return redirect("/", module=source["code"])

    @app.get("/files/{doc_id}/pages/{page_number}")
    def preview_pdf_page(request: Request, doc_id: int, page_number: int):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            row = conn.execute(
                "SELECT original FROM materials WHERE document_id = ? AND unit = 'Page'",
                (doc_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(404, "PDF page unavailable.")
        try:
            with pymupdf.open(stream=row["original"], filetype="pdf") as pdf:
                if not pdf.is_pdf or not 1 <= page_number <= len(pdf):
                    raise HTTPException(404, "PDF page unavailable.")
                png = page_image(pdf[page_number - 1])
        except (pymupdf.FileDataError, ValueError, RuntimeError) as exc:
            raise HTTPException(404, "PDF page unavailable.") from exc
        return Response(
            png,
            media_type="image/png",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get("/files/{doc_id}/slides/{slide_number}")
    def preview_powerpoint_slide(request: Request, doc_id: int, slide_number: int):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            row = conn.execute(
                """SELECT filename, original FROM documents JOIN materials
                   ON document_id = id WHERE id = ? AND unit = 'Slide'""",
                (doc_id,),
            ).fetchone()
        if row is None or Path(row["filename"]).suffix.lower() != ".pptx":
            raise HTTPException(404, "Slide unavailable.")

        _, slides = extract_material(row["filename"], row["original"], False)
        if not 1 <= slide_number <= len(slides):
            raise HTTPException(404, "Slide unavailable.")

        headers = {"Cache-Control": "private, no-store"}
        image = powerpoint_slide_image(row["original"], slide_number)
        if image is not None:
            return Response(image, media_type="image/png", headers=headers)
        return JSONResponse({"text": slides[slide_number - 1][1]}, headers=headers)

    @app.get("/files/{doc_id}")
    def download(request: Request, doc_id: int):
        from urllib.parse import quote

        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            row = conn.execute(
                """SELECT filename,original FROM documents JOIN materials
                ON document_id=id WHERE id=?""",
                (doc_id,),
            ).fetchone()
            if not row:
                raise HTTPException(404)
            return Response(
                row["original"],
                media_type="application/octet-stream",
                headers={
                    "Content-Disposition": "attachment; filename*=UTF-8''"
                    + quote(row["filename"], safe=""),
                    "Cache-Control": "no-store",
                },
            )

    return app


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=8765)
