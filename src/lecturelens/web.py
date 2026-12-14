"""Local LectureLens web interface. Start with python -m lecturelens.web."""

import hashlib
import logging
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import asdict
from datetime import date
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
from lecturelens.services.answers import (
    Answer,
    LocalAnswerUnavailable,
    compound_answer,
    definition_from_passages,
    excerpt_from_matches,
    fallback_keywords,
    generate_answer,
    keyword_excerpts,
)
from lecturelens.services.backup import (
    MAX_MATERIAL_BYTES,
    export_library,
    import_library,
)
from lecturelens.services.document_store import insert_passages, store_pages
from lecturelens.services.handwriting_review import (
    MAX_REVIEW_TEXT,
    record_handwriting,
    review_pages,
    review_text,
    revision,
    save_page_correction,
)
from lecturelens.services.index_queue import enqueue, init_ingestion, run_worker
from lecturelens.services.lecture_files import extract_material, image_pdf
from lecturelens.services.pdf_extractor import (
    OCRReport,
    OCRSetupError,
    PDFPageLimitError,
    configured_page_limit,
)
from lecturelens.services.search import (
    BGE,
    expand_query,
    keyword_passages,
    keyword_terms,
    related_sources,
    search_passages,
)
from lecturelens.services.slide_preview import (
    highlight_page,
    page_image,
    powerpoint_slide_image,
)
from lecturelens.services.structured_answers import structured_claims
from lecturelens.services.workspace import (
    UNFILTERED,
    LectureFilters,
    clear_unused_searches,
    file_type,
    init_workspace,
    media_range,
    media_type,
    record_search,
    remember_page,
    remembered_page,
    result_timestamps,
    search_parameters,
    stored_notes,
    stored_searches,
    timestamp_label,
)

EDUCATION_STATUSES = {
    "school": "School student",
    "undergraduate": "Undergraduate student",
    "postgraduate": "Postgraduate student",
    "educator": "Educator",
    "professional": "Working professional",
    "independent": "Independent learner",
    "other": "Other",
}


def create_app(database: Path = Path("lectures.db"), *, background_indexing=True):
    accounts = Accounts(database.parent / (database.stem + ".accounts"))

    # Tie the background indexer to the FastAPI lifespan so shutdown signals the worker.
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
    templates.globals.update(
        pdf_page_limit=configured_page_limit(), timestamp_label=timestamp_label
    )
    folder = Path(__file__).with_name("templates")

    @app.get("/assets/navbar-logo.jpg", response_class=FileResponse)
    def navbar_logo():
        return FileResponse(
            folder.parent / "assets" / "navbar-logo.jpg", media_type="image/jpeg"
        )

    # Expose the template modification time so open pages can reload after a saved edit.
    @app.get("/preview-version")
    def preview_version():
        return str(max(p.stat().st_mtime_ns for p in folder.iterdir() if p.is_file()))

    def module_list(conn):
        return conn.execute("SELECT * FROM modules ORDER BY name, code").fetchall()

    # Render shared navigation, attach the form token, and keep private pages out of browser caches.
    def page(request, *, conn=None, **values):
        token = request.cookies.get("ll_csrf") or secrets.token_urlsafe(32)
        template = values.pop("template", "study.html")
        if conn is not None and "modules" not in values:
            values["modules"] = module_list(conn)
        html = templates.get_template(template).render(
            csrf=token,
            preview_version=preview_version(),
            refreshable=request.method == "GET",
            page_template=template,
            **values,
        )
        response = HTMLResponse(
            html,
            status_code=values.get("status", 200),
            headers={"Cache-Control": "no-store"},
        )
        response.set_cookie("ll_csrf", token, httponly=True, samesite="strict")
        return response

    # Require a form token matching the browser cookie before changing local data.
    def check(request, csrf):
        actual = request.cookies.get("ll_csrf", "")
        if not actual or not secrets.compare_digest(actual.encode(), csrf.encode()):
            raise HTTPException(403, "Reload the page and try again.")

    def current(request):
        return accounts.user(request.cookies.get("ll_session"))

    # Open the database belonging to the signed-in account and initialize its workspace tables.
    def library(user):
        conn = get_connection(accounts.root / (user["library"] + ".db"))
        init_ingestion(conn)
        init_workspace(conn)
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

    # Share authentication between sign-up and sign-in, then issue the browser session.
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

    # Re-render the profile form with submitted values and field errors if validation fails.
    def profile_page(request, user, details, *, errors=None, updated=False):
        with closing(library(user)) as conn:
            return page(
                request,
                conn=conn,
                template="profile.html",
                user=user,
                details=details,
                today=date.today().isoformat(),
                education_statuses=EDUCATION_STATUSES,
                errors=errors or {},
                updated=updated,
                status=400 if errors else 200,
            )

    @app.get("/profile")
    def view_profile(request: Request, updated: bool = False):
        user = current(request)
        if not user:
            return redirect("/login")
        details = accounts.profile(user["id"])
        return profile_page(
            request, user, dict(details) if details else {}, updated=updated
        )

    @app.post("/profile")
    def edit_profile(
        request: Request,
        csrf: str = Form(),
        first_name: str = Form(""),
        second_name: str = Form(""),
        birthday: str = Form(""),
        education_status: str = Form(""),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        details = {
            "first_name": first_name.strip(),
            "second_name": second_name.strip(),
            "birthday": birthday,
            "education_status": education_status,
        }
        errors = {}
        for key, label in (
            ("first_name", "first name"),
            ("second_name", "second name"),
        ):
            name = details[key]
            if not 1 <= len(name) <= 80 or not name.isprintable():
                errors[key] = f"Enter your {label} using up to 80 characters."
        try:
            parsed = date.fromisoformat(birthday)
            if parsed.isoformat() != birthday or parsed > date.today():
                raise ValueError
        except ValueError:
            errors["birthday"] = "Enter a valid birthday on or before today."
        if education_status not in EDUCATION_STATUSES:
            errors["education_status"] = "Choose an education or study status."
        if errors:
            return profile_page(request, user, details, errors=errors)
        accounts.save_profile(user["id"], **details)
        return redirect("/profile", updated="true")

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
            conn=conn,
            template="settings.html",
            model=model,
            message=message,
            status=status,
        )

    @app.get("/settings")
    def settings(
        request: Request, updated: str = "", restored: int = -1, duplicates: int = -1
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        message = ""
        if updated == "model":
            message = "Model saved. Existing lectures are queued for re-indexing."
        elif min(restored, duplicates) >= 0:
            message = (
                f"Restored {restored} lectures and skipped {duplicates} duplicates."
            )
        with closing(library(user)) as conn:
            return settings_page(request, conn, user, message=message)

    # Store the preferred embedding model and schedule work for existing passages.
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
        return redirect("/settings", updated="model")

    # Stream the current account’s ZIP backup and close its temporary file after delivery.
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

    # Validate and merge a backup into the signed-in library.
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
        return redirect("/settings", restored=added, duplicates=duplicates)

    @app.post("/logout")
    def logout(request: Request, csrf: str = Form()):
        check(request, csrf)
        accounts.logout(request.cookies.get("ll_session", ""))
        response = redirect("/login")
        response.delete_cookie("ll_session")
        response.delete_cookie("ll_csrf")
        return response

    # Prepare module navigation, results, citation metadata, and controls for the study page.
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
        filters=UNFILTERED,
    ):
        modules = module_list(conn)
        active = next((m for m in modules if m["code"] == module), None)
        docs = []
        if active:
            docs = conn.execute(
                """SELECT d.id,d.filename,m.title,m.unit,count(c.id) AS passages,
                       i.scanned, i.weak, i.mode,
                       (SELECT count(*) FROM handwriting_pages h WHERE h.document_id=d.id
                        AND i.mode='handwriting' AND h.weak=1 AND h.corrected=0) AS review_count,
                       EXISTS(SELECT 1 FROM handwriting_pages h WHERE h.document_id=d.id
                              AND h.corrected=1) AS has_corrections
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
                    f"""SELECT d.id, d.filename, d.file_hash, m.title, m.unit, modules.name AS module_name
                    FROM documents d JOIN materials m ON m.document_id = d.id
                    JOIN modules ON modules.id = d.module_id
                    WHERE d.id IN ({placeholders})""",
                    ids,
                )
            }
        # Build filter choices from the whole library even while one module is selected.
        catalogue = conn.execute("""
            SELECT d.id, d.filename, m.title, mod.name AS module_name, mod.code
            FROM documents d JOIN materials m ON m.document_id=d.id
            JOIN modules mod ON mod.id=d.module_id
            ORDER BY mod.name, m.title, d.id
        """).fetchall()
        types = sorted({file_type(doc["filename"]) for doc in catalogue} - {""})
        parameters = (
            search_parameters(question.strip(), module, filters)
            if question.strip()
            else ""
        )
        saved = (
            conn.execute(
                "SELECT id FROM study_searches WHERE parameters=? AND saved_at IS NOT NULL",
                (parameters,),
            ).fetchone()
            if parameters
            else None
        )
        excerpts = (
            [(number, text, None) for number, text in answer.claims]
            if answer and answer.claims
            else keyword_excerpts(question, results or ())
        )
        notes = {}
        for hit in results or ():
            source = sources.get(hit["document_id"])
            if source is not None and source["unit"] in {"Page", "Slide"}:
                notes[hit["id"]] = conn.execute(
                    """SELECT note, bookmarked FROM study_notes
                       WHERE document_id=? AND source_hash=? AND position=?""",
                    (source["id"], source["file_hash"], hit["page_number"]),
                ).fetchone()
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
            excerpts=excerpts,
            by_id=sources,
            catalogue=catalogue,
            file_types=types,
            filters=filters,
            saved_search=saved,
            notes=notes,
            timestamps=result_timestamps(conn, results or (), sources),
            message=message,
            status=status,
        )

    @app.get("/")
    def home(request: Request, module: str = "", notice: str = ""):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            saved = remembered_page(conn, "import", notice)
            message = saved["message"] if saved and saved["module"] == module else ""
            return render(request, conn, user, module, message=message)

    # Create a module and redirect to its lecture panel.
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

    # Collect the account’s saved searches, history, and citation notes.
    @app.get("/study")
    def study(request: Request, updated: str = ""):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            return page(
                request,
                template="workspace.html",
                user=user,
                conn=conn,
                notes=stored_notes(conn),
                saved_searches=stored_searches(conn, saved=True),
                recent_searches=stored_searches(conn, saved=False),
                updated=updated,
            )

    @app.post("/study/searches")
    def save_search(
        request: Request,
        question: str = Form(),
        module: str = Form(""),
        csrf: str = Form(),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        question = question.strip()
        try:
            filters = LectureFilters.read(request.query_params)
        except ValueError as exc:
            raise HTTPException(400, "Choose valid search filters.") from exc
        if not 1 <= len(question) <= 1000:
            raise HTTPException(400, "Enter a question of up to 1,000 characters.")
        with closing(library(user)) as conn:
            record_search(
                conn, question, search_parameters(question, module, filters), save=True
            )
        return redirect("/study", updated="search")

    @app.post("/study/searches/{search_id}/remove")
    def unsave_search(request: Request, search_id: int, csrf: str = Form()):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn, conn:
            conn.execute(
                "UPDATE study_searches SET saved_at=NULL WHERE id=?", (search_id,)
            )
            clear_unused_searches(conn)
        return redirect("/study")

    @app.post("/study/history/clear")
    def clear_history(request: Request, csrf: str = Form()):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        with closing(library(user)) as conn, conn:
            conn.execute("UPDATE study_searches SET searched_at=NULL")
            clear_unused_searches(conn)
        return redirect("/study", updated="history")

    # Identify a note by its document, content hash, and citation position.
    @app.post("/study/notes")
    def update_note(
        request: Request,
        document_id: int = Form(ge=1, le=2**63 - 1),
        position: int = Form(ge=1, le=2**63 - 1),
        source_hash: str = Form(),
        note: str = Form("", max_length=4000),
        bookmarked: bool = Form(False),
        csrf: str = Form(),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        note = note.strip()
        with closing(library(user)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute(
                """SELECT unit FROM study_notes
                   WHERE document_id=? AND source_hash=? AND position=?""",
                (document_id, source_hash, position),
            ).fetchone()
            if not (note or bookmarked):
                conn.execute(
                    "DELETE FROM study_notes WHERE document_id=? AND source_hash=? AND position=?",
                    (document_id, source_hash, position),
                )
            else:
                source = (
                    previous
                    or conn.execute(
                        """SELECT m.unit FROM documents d JOIN materials m ON m.document_id=d.id
                       WHERE d.id=? AND d.file_hash=?
                       AND ((m.unit='Page' AND lower(d.filename) LIKE '%.pdf')
                         OR (m.unit='Slide' AND lower(d.filename) LIKE '%.pptx'))
                         AND EXISTS (SELECT 1 FROM chunks c WHERE c.document_id=d.id
                                     AND c.page_number=?)""",
                        (document_id, source_hash, position),
                    ).fetchone()
                )
                if source is None:
                    raise HTTPException(404, "This citation is no longer available.")
                conn.execute(
                    """INSERT INTO study_notes(document_id,source_hash,position,unit,note,bookmarked)
                       VALUES (?,?,?,?,?,?) ON CONFLICT(document_id,source_hash,position)
                       DO UPDATE SET note=excluded.note, bookmarked=excluded.bookmarked,
                                     updated_at=CURRENT_TIMESTAMP""",
                    (
                        document_id,
                        source_hash,
                        position,
                        source["unit"],
                        note,
                        bookmarked,
                    ),
                )
        return redirect("/study", updated="note")

    # Look up related visual sources and render them with the shared citation viewer.
    @app.get("/study/related/{chunk_id}")
    def related_slides(request: Request, chunk_id: int):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            anchor, suggestions = related_sources(conn, chunk_id)
            if anchor is None:
                raise HTTPException(404, "This result is no longer available.")
            active = conn.execute(
                "SELECT * FROM modules WHERE id=?", (anchor["module_id"],)
            ).fetchone()
            return page(
                request,
                template="related.html",
                user=user,
                conn=conn,
                active=active,
                suggestions=suggestions,
                anchor=anchor,
            )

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

    # Reopen a saved answer on browser navigation and rerun search when a citation disappeared.
    @app.get("/answer")
    def answer_page(request: Request, view: str = ""):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            saved = remembered_page(conn, "answer", view)
            if saved is None:
                return redirect("/")
            question, module = saved["question"], saved["module"]
            filters = LectureFilters.read(saved["filters"])
            hits = []
            for chunk_id in saved["hits"]:
                hit = conn.execute(
                    "SELECT id, document_id, page_number, content FROM chunks WHERE id=?",
                    (chunk_id,),
                ).fetchone()
                if hit is None:
                    return redirect(
                        "/search", question=question, module=module, **filters.params()
                    )
                hits.append(hit)
            answer = saved["answer"]
            return render(
                request,
                conn,
                user,
                module,
                question,
                hits,
                no_confident_match=saved["no_confident_match"],
                answer=Answer(**answer) if answer else None,
                filters=filters,
            )

    # Validate the query and filters before searching this account’s library.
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
            question = question.strip()
            if not 1 <= len(question) <= 1000:
                return render(
                    request,
                    conn,
                    user,
                    module,
                    question,
                    message="Enter a question of up to 1,000 characters.",
                    status=400,
                )
            try:
                filters = LectureFilters.read(request.query_params)
            except ValueError:
                return render(
                    request,
                    conn,
                    user,
                    module,
                    question,
                    message="Choose a valid lecture, file type, and date range.",
                    status=400,
                )
            options = {"filters": filters} if filters.params() else {}
            retrieve = search_passages if with_answer else keyword_passages
            hits = retrieve(conn, module_id, question, **options)
            if not with_answer:
                record_search(
                    conn, question, search_parameters(question, module, filters)
                )
            scope, params = filters.scope(module_id)
            # Distinguish an empty selection from passages that fall below the confidence cutoff.
            has_passages = (
                bool(hits)
                or conn.execute(
                    f"SELECT 1 FROM chunks c JOIN documents d ON d.id=c.document_id WHERE {scope} LIMIT 1",
                    params,
                ).fetchone()
                is not None
            )
            answer = None
            if hits:
                reviewed = {
                    number
                    for number, hit in enumerate(hits, 1)
                    if conn.execute(
                        """SELECT 1 FROM handwriting_pages
                           WHERE document_id=? AND page_number=? AND corrected=1""",
                        (hit["document_id"], hit["page_number"]),
                    ).fetchone()
                }
                claims = structured_claims(question, hits)
                if claims is not None:
                    answer = Answer(claims, 0, source_excerpt=bool(claims))
                else:
                    answer = compound_answer(
                        question, hits, reviewed_positions=reviewed
                    )
                if answer is None:
                    answer = definition_from_passages(
                        question, hits, reviewed_positions=reviewed
                    )
                if answer is None:
                    if with_answer:
                        try:
                            answer = generate_answer(question, hits)
                        except LocalAnswerUnavailable:
                            answer = excerpt_from_matches(
                                question, hits, model_unavailable=True
                            )
                        else:
                            if not answer.claims:
                                answer = excerpt_from_matches(
                                    question, hits, rejected=answer.rejected
                                )
                    else:
                        answer = excerpt_from_matches(question, hits)
            if answer is None or not answer.claims:
                hits = keyword_passages(
                    conn,
                    module_id,
                    " ".join(fallback_keywords(question)),
                    filters=filters,
                    expand=False,
                )
            if with_answer:
                # Keep the generated answer for reload and Back navigation without resubmitting the form.
                view = remember_page(
                    conn,
                    "answer",
                    {
                        "question": question,
                        "module": module,
                        "filters": {
                            key: str(value) for key, value in filters.params().items()
                        },
                        "hits": [hit["id"] for hit in hits],
                        "no_confident_match": has_passages and not hits,
                        "answer": asdict(answer) if answer else None,
                    },
                )
                return redirect("/answer", view=view)
            return render(
                request,
                conn,
                user,
                module,
                question,
                hits,
                no_confident_match=has_passages and not hits,
                answer=answer,
                filters=filters,
            )

    # Validate the filename and limit how many bytes can be read from the upload.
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

    # Extract passages and collect OCR warnings, headings, and media timestamps.
    def decode_material(filename, data, ocr, handwritten, *, keep_embedded=False):
        slide_titles, timestamps = {}, {}
        report = OCRReport()
        try:
            unit, pages = extract_material(
                filename,
                data,
                ocr,
                slide_titles=slide_titles,
                ocr_report=report,
                handwritten=handwritten,
                timestamps=timestamps,
            )
        except PDFPageLimitError as exc:
            raise HTTPException(413, str(exc)) from exc
        except OCRSetupError as exc:
            if keep_embedded and Path(filename).suffix.lower() in {".pdf", ".pptx"}:
                native = decode_material(filename, data, False, False)
                if any(text.strip() for _, text in native[1]):
                    # Keep embedded text searchable when the optional recognizer is unavailable.
                    return native
            if ocr or handwritten:
                raise HTTPException(400, str(exc)) from exc
            return "File", [], None, OCRReport(), {}
        except Exception as exc:  # noqa: BLE001 -- optional decoders use different errors
            # A decoder can fail after recording scanned pages or timestamps.
            logging.getLogger(__name__).warning(
                "Attachment stored without indexing (%s)", type(exc).__name__
            )
            return "File", [], None, OCRReport(), {}
        return (
            unit,
            pages,
            slide_titles if unit == "Slide" else None,
            report,
            timestamps,
        )

    # Persist ingestion details and queue the document’s searchable passages.
    def record_import(conn, doc_id, pages, report, timestamps, *, backfill=False):
        conn.executemany(
            """INSERT INTO media_timestamps(document_id,position,seconds)
                VALUES(?,?,?) ON CONFLICT(document_id,position) DO UPDATE SET seconds=excluded.seconds""",
            [(doc_id, position, seconds) for position, seconds in timestamps.items()],
        )
        record_handwriting(conn, doc_id, pages, report, backfill=backfill)
        corrected = {
            row["page_number"]
            for row in conn.execute(
                "SELECT page_number FROM handwriting_pages WHERE document_id=? AND corrected=1",
                (doc_id,),
            )
        }
        conn.execute(
            """INSERT INTO ingestion_info VALUES (?, ?, ?, ?)
               ON CONFLICT(document_id) DO UPDATE SET
               scanned=excluded.scanned, weak=excluded.weak, mode=excluded.mode
               WHERE excluded.mode <> 'off' OR ingestion_info.mode = 'off'""",
            (
                doc_id,
                len(report.scanned),
                len(set(report.weak) - corrected),
                report.mode,
            ),
        )
        if any(text.strip() for _, text in pages):
            enqueue(conn, doc_id)

    def save_material(conn, module_id, material, title, ocr, handwritten):
        filename, data = read_upload(material)
        unit, pages, headings, report, timestamps = decode_material(
            filename, data, ocr, handwritten, keep_embedded=True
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
                preserve_lines=report.mode == "handwriting",
            )
            inserted = conn.execute(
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
            record_import(
                conn, doc_id, pages, report, timestamps, backfill=not inserted.rowcount
            )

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

    # Import each uploaded lecture independently so failures can be reported by filename.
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
                if imported:
                    notice = remember_page(
                        conn, "import", {"module": module, "message": message}
                    )
                    return redirect("/", module=module, notice=notice)
                return render(
                    request, conn, user, module, message=message, status=failure_status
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

    # Re-extract an existing lecture and retain its document ID when updating its content.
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
            unit, pages, headings, report, timestamps = decode_material(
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
                    # Require the old content hash before writing so a concurrent replacement is detected.
                    changed = conn.execute(
                        """UPDATE documents SET filename=?,file_hash=?,page_count=?
                           WHERE id=? AND file_hash=?""",
                        (filename, digest, len(pages), doc_id, source["file_hash"]),
                    )
                    if changed.rowcount != 1:
                        raise HTTPException(
                            409, "The lecture changed. Reload and try again."
                        )
                    if digest != source["file_hash"]:
                        conn.execute(
                            "DELETE FROM handwriting_pages WHERE document_id=?",
                            (doc_id,),
                        )
                    else:
                        conn.execute(
                            "DELETE FROM handwriting_pages WHERE document_id=? AND corrected=0",
                            (doc_id,),
                        )
                    # A new OCR run on the same original keeps prior manual corrections.
                    corrected = {
                        row["page_number"]
                        for row in conn.execute(
                            "SELECT page_number FROM handwriting_pages WHERE document_id=?",
                            (doc_id,),
                        )
                    }
                    conn.execute(
                        """DELETE FROM chunks WHERE document_id=? AND page_number NOT IN (
                               SELECT page_number FROM handwriting_pages WHERE document_id=?
                           )""",
                        (doc_id, doc_id),
                    )
                    insert_passages(
                        conn,
                        doc_id,
                        [item for item in pages if item[0] not in corrected],
                        headings,
                        preserve_lines=report.mode == "handwriting",
                    )
                    conn.execute(
                        "UPDATE materials SET original=?,unit=? WHERE document_id=?",
                        (data, unit, doc_id),
                    )
                    conn.execute(
                        "DELETE FROM ingestion_info WHERE document_id=?", (doc_id,)
                    )
                    conn.execute(
                        "DELETE FROM media_timestamps WHERE document_id=?", (doc_id,)
                    )
                    record_import(conn, doc_id, pages, report, timestamps)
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

    def handwriting_source(conn, doc_id):
        source = conn.execute(
            """SELECT d.id, d.module_id, d.file_hash, d.page_count, m.original, m.title, m.unit,
                      mod.code, i.mode, i.scanned, i.weak
               FROM documents d JOIN materials m ON m.document_id=d.id
               JOIN modules mod ON mod.id=d.module_id
               JOIN ingestion_info i ON i.document_id=d.id
               WHERE d.id=? AND (i.mode='handwriting' OR EXISTS(
                   SELECT 1 FROM handwriting_pages h WHERE h.document_id=d.id AND h.corrected=1
               ))""",
            (doc_id,),
        ).fetchone()
        if source is None:
            raise HTTPException(
                404, "Handwriting review is unavailable for this lecture."
            )
        try:
            pages = review_pages(conn, source)
        except (pymupdf.FileDataError, ValueError, RuntimeError) as exc:
            raise HTTPException(404, "The original pages are unavailable.") from exc
        return source, pages

    def warning_pages(pages):
        return {
            number: row
            for number, row in pages.items()
            if row and row["weak"] and not row["corrected"]
        }

    def review_editor(
        request, conn, user, source, pages, page_number, *, queue=False, **values
    ):
        warnings = warning_pages(pages)
        return page(
            request,
            conn=conn,
            template="handwriting_review.html",
            user=user,
            source=source,
            pages=warnings if queue else pages,
            page_number=page_number,
            active={"id": source["module_id"]},
            max_review_text=MAX_REVIEW_TEXT,
            queue=queue,
            remaining=len(warnings),
            unlocated_warnings=source["mode"] == "handwriting"
            and (source["weak"] or 0) > len(warnings),
            **values,
        )

    @app.get("/files/{doc_id}/handwriting")
    def open_handwriting_review(
        request: Request,
        doc_id: int,
        page_number: int | None = None,
        saved: bool = False,
        queue: bool = False,
        saved_page: int | None = None,
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            source, pages = handwriting_source(conn, doc_id)
            warnings = warning_pages(pages)
            if queue and page_number not in warnings:
                first = next(iter(warnings), None)
                page_number = next(
                    (number for number in warnings if number > (saved_page or 0)), first
                )
            elif page_number is None:
                unreviewed = [
                    number
                    for number, row in pages.items()
                    if row is None or not row["corrected"]
                ]
                page_number = next(iter(warnings or unreviewed or pages), None)
            if page_number is None:
                return review_editor(
                    request,
                    conn,
                    user,
                    source,
                    pages,
                    None,
                    queue=queue,
                    saved_page=saved_page if queue else None,
                )
            if page_number not in pages:
                raise HTTPException(
                    404, "Handwriting review is unavailable for this page."
                )
            stored = pages[page_number]
            text = review_text(conn, doc_id, page_number, stored)
            return review_editor(
                request,
                conn,
                user,
                source,
                pages,
                page_number,
                text=text,
                revision_token=revision(source, stored, text),
                queue=queue,
                saved_page=saved_page if queue else page_number if saved else None,
            )

    @app.post("/files/{doc_id}/handwriting")
    def correct_handwriting(
        request: Request,
        doc_id: int,
        page_number: int = Form(ge=1, le=2**63 - 1),
        text: str = Form("", max_length=MAX_REVIEW_TEXT),
        revision_token: str = Form(max_length=64),
        csrf: str = Form(),
        queue: bool = Form(False),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        with closing(library(user)) as conn:
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    source, pages = handwriting_source(conn, doc_id)
                    if page_number not in pages:
                        raise HTTPException(
                            404, "Handwriting review is unavailable for this page."
                        )
                    stored = pages[page_number]
                    saved_text = review_text(conn, doc_id, page_number, stored)
                    if revision_token != revision(source, stored, saved_text):
                        return review_editor(
                            request,
                            conn,
                            user,
                            source,
                            pages,
                            page_number,
                            text=text,
                            revision_token=revision_token,
                            queue=queue,
                            status=409,
                            message="This page changed. Reload the saved text before editing again.",
                        )
                    save_page_correction(conn, doc_id, page_number, stored, text)
            except (OSError, RuntimeError, ValueError, sqlite3.OperationalError):
                source, pages = handwriting_source(conn, doc_id)
                return review_editor(
                    request,
                    conn,
                    user,
                    source,
                    pages,
                    page_number,
                    text=text,
                    revision_token=revision_token,
                    queue=queue,
                    status=503,
                    message="The search index could not update. Your draft is below. Try saving again.",
                )
        route = f"/files/{doc_id}/handwriting"
        if queue:
            return redirect(route, queue="true", saved_page=page_number)
        return redirect(route, page_number=page_number, saved="true")

    def preview_match(conn, doc_id, position, match, question):
        if match is None:
            return (), ""
        hit = conn.execute(
            "SELECT content FROM chunks WHERE id=? AND document_id=? AND page_number=?",
            (match, doc_id, position),
        ).fetchone()
        if hit is None:
            return (), ""
        return keyword_terms(expand_query(question[:1000])), hit["content"]

    # Serve a cited PDF page as a visual preview or return its available text.
    @app.get("/files/{doc_id}/pages/{page_number}")
    def preview_pdf_page(
        request: Request,
        doc_id: int,
        page_number: int,
        match: int | None = None,
        q: str = "",
        text_only: bool = False,
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            row = conn.execute(
                """SELECT m.original, m.unit, d.page_count, i.mode FROM materials m
                JOIN documents d ON d.id=m.document_id
                LEFT JOIN ingestion_info i ON i.document_id=m.document_id
                WHERE m.document_id=? AND m.unit IN ('Page', 'Image')""",
                (doc_id,),
            ).fetchone()
            words, passage = preview_match(conn, doc_id, page_number, match, q)
            ocr_text = ""
            if text_only and row:
                stored = conn.execute(
                    """SELECT text FROM handwriting_pages
                       WHERE document_id=? AND page_number=? AND corrected=1""",
                    (doc_id, page_number),
                ).fetchone()
                if stored is not None or row["mode"] in ("printed", "handwriting"):
                    ocr_text = (
                        stored["text"]
                        if stored is not None
                        else review_text(conn, doc_id, page_number, None)
                    )
        if row is None or not 1 <= page_number <= row["page_count"]:
            raise HTTPException(404, "PDF page unavailable.")
        headers = {"Cache-Control": "private, no-store"}
        try:
            is_image = row["unit"] == "Image"
            original = (
                image_pdf(row["original"], page_number)
                if is_image
                else pymupdf.open(stream=row["original"], filetype="pdf")
            )
            with original as pdf:
                number = 0 if is_image else page_number - 1
                if not pdf.is_pdf or number >= len(pdf):
                    raise HTTPException(404, "Source page unavailable.")
                page = pdf[number]
                if text_only:
                    embedded = page.get_text(sort=True).strip()
                    return JSONResponse(
                        {
                            "text": embedded or ocr_text,
                            "ocr": not embedded and bool(ocr_text),
                        },
                        headers=headers,
                    )
                if words or passage:
                    highlight_page(page, words, passage, ocr=row["mode"] == "printed")
                png = page_image(page)
        except (
            OSError,
            EOFError,
            pymupdf.FileDataError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise HTTPException(404, "Source page unavailable.") from exc
        return Response(
            png,
            media_type="image/png",
            headers=headers,
        )

    # Serve the cited PowerPoint slide as an image when possible and expose its extracted text.
    @app.get("/files/{doc_id}/slides/{slide_number}")
    def preview_powerpoint_slide(
        request: Request,
        doc_id: int,
        slide_number: int,
        match: int | None = None,
        q: str = "",
        text_only: bool = False,
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            row = conn.execute(
                """SELECT filename, original FROM documents JOIN materials
                   ON document_id = id WHERE id = ? AND unit = 'Slide'""",
                (doc_id,),
            ).fetchone()
            words, passage = preview_match(conn, doc_id, slide_number, match, q)
            stored_ocr = conn.execute(
                "SELECT text FROM handwriting_pages WHERE document_id=? AND page_number=?",
                (doc_id, slide_number),
            ).fetchone()
            indexed_text = (
                (
                    stored_ocr["text"]
                    if stored_ocr is not None
                    else review_text(conn, doc_id, slide_number, None)
                )
                if row
                else ""
            )
        if row is None or Path(row["filename"]).suffix.lower() != ".pptx":
            raise HTTPException(404, "Slide unavailable.")

        pictures = {slide_number: []}
        _, slides = extract_material(
            row["filename"],
            row["original"],
            False,
            slide_preview_pictures=pictures if not text_only else None,
        )
        if not 1 <= slide_number <= len(slides):
            raise HTTPException(404, "Slide unavailable.")

        headers = {"Cache-Control": "private, no-store"}
        if not text_only:
            options = {"words": words, "passage": passage} if words or passage else {}
            image = powerpoint_slide_image(row["original"], slide_number, **options)
            if image is None and len(pictures[slide_number]) == 1:
                # A single embedded scan can be shown even without LibreOffice.
                try:
                    with image_pdf(pictures[slide_number][0], 1) as pdf:
                        image = page_image(pdf[0])
                except (OSError, EOFError, ValueError, RuntimeError):
                    pass
            if image is not None:
                return Response(image, media_type="image/png", headers=headers)
        return JSONResponse(
            {"text": slides[slide_number - 1][1].strip() or indexed_text},
            headers=headers,
        )

    # Honor byte-range requests so the browser can jump to a cited timestamp.
    @app.get("/files/{doc_id}/media")
    def play_recording(request: Request, doc_id: int):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn, conn:
            conn.execute("BEGIN")
            row = conn.execute(
                """SELECT d.filename, length(m.original) AS size FROM documents d
                   JOIN materials m ON m.document_id=d.id WHERE d.id=? AND m.unit='Segment'""",
                (doc_id,),
            ).fetchone()
            content_type = media_type(row["filename"]) if row else None
            if not content_type:
                raise HTTPException(404, "Recording unavailable.")
            size = row["size"]
            headers = {
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            }
            range_header = request.headers.get("range")
            try:
                start, end = media_range(range_header, size)
            except ValueError:
                return Response(
                    status_code=416,
                    headers={**headers, "Content-Range": f"bytes */{size}"},
                )
            data = conn.execute(
                "SELECT substr(original,?,?) FROM materials WHERE document_id=?",
                (start + 1, end - start + 1, doc_id),
            ).fetchone()[0]
        if range_header:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        return Response(
            data,
            status_code=206 if range_header else 200,
            media_type=content_type,
            headers=headers,
        )

    @app.get("/files/{doc_id}/open")
    def open_document(request: Request, doc_id: int, position: int = 1):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            document = conn.execute(
                """SELECT d.id, d.module_id, d.filename, d.page_count, m.title, m.unit,
                          mod.code
                   FROM documents d JOIN materials m ON m.document_id=d.id
                   JOIN modules mod ON mod.id=d.module_id WHERE d.id=?""",
                (doc_id,),
            ).fetchone()
            if document is None:
                raise HTTPException(404, "Lecture unavailable.")

            unit = document["unit"]
            extension = file_type(document["filename"])
            recording = media_type(document["filename"]) if unit == "Segment" else None
            count = document["page_count"] if unit not in {"File", "Segment"} else 0
            if not 1 <= position <= max(1, count):
                raise HTTPException(404, "Source position unavailable.")

            preview = ""
            if count and (unit == "Image" or (unit == "Page" and extension == "pdf")):
                preview = f"/files/{doc_id}/pages/{position}"
            elif count and unit == "Slide" and extension == "pptx":
                preview = f"/files/{doc_id}/slides/{position}"
            return page(
                request,
                conn=conn,
                template="document_viewer.html",
                user=user,
                active={"id": document["module_id"]},
                document=document,
                count=count,
                position=position,
                preview=preview,
                recording=recording,
                text=review_text(conn, doc_id, position, None) if count else "",
            )

    # Download the original file through the signed-in library’s account boundary.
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
