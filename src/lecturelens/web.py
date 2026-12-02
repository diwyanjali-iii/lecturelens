"""Local LectureLens web interface. Start with python -m lecturelens.web."""

import logging
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from jinja2 import Environment, PackageLoader, select_autoescape
from starlette.middleware.trustedhost import TrustedHostMiddleware

from lecturelens.accounts import Accounts
from lecturelens.db.connection import get_connection, init_db
from lecturelens.services.document_store import store_pages
from lecturelens.services.lecture_files import extract_material
from lecturelens.services.search import search_passages


def create_app(database: Path):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    accounts = Accounts(database.parent / (database.stem + ".accounts"))
    templates = Environment(
        loader=PackageLoader("lecturelens", "templates"), autoescape=select_autoescape()
    )
    folder = Path(__file__).with_name("templates")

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
        return get_connection(accounts.root / (user["library"] + ".db"))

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

    @app.post("/logout")
    def logout(request: Request, csrf: str = Form()):
        check(request, csrf)
        accounts.logout(request.cookies.get("ll_session", ""))
        response = redirect("/login")
        response.delete_cookie("ll_session")
        response.delete_cookie("ll_csrf")
        return response

    def render(
        request, conn, user, module, question="", results=None, message="", status=200
    ):
        modules = conn.execute("SELECT * FROM modules ORDER BY name, code").fetchall()
        active = next((m for m in modules if m["code"] == module), None)
        docs = []
        if active:
            docs = conn.execute(
                """SELECT d.id,d.filename,m.title,m.unit,count(c.id) AS passages
                FROM documents d JOIN materials m ON m.document_id=d.id LEFT JOIN chunks c ON c.document_id=d.id
                WHERE d.module_id=? GROUP BY d.id ORDER BY m.title""",
                (active["id"],),
            ).fetchall()
        return page(
            request,
            user=user,
            modules=modules,
            active=active,
            docs=docs,
            question=question,
            results=results,
            by_id={d["id"]: d for d in docs},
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
    def search(request: Request, module: str, question: str):
        user = current(request)
        if not user:
            return redirect("/login")
        with closing(library(user)) as conn:
            row = conn.execute(
                "SELECT id FROM modules WHERE code=?", (module,)
            ).fetchone()
            if not row or not question.strip():
                return render(
                    request,
                    conn,
                    user,
                    module,
                    message="Choose a module and enter a question.",
                    status=400,
                )
            hits = search_passages(conn, row["id"], question.strip())
            return render(request, conn, user, module, question, hits)

    @app.post("/import")
    def upload(
        request: Request,
        module: str = Form(),
        title: str = Form(),
        csrf: str = Form(),
        material: Annotated[UploadFile, File()] = ...,
        ocr: bool = Form(False),
    ):
        user = current(request)
        if not user:
            return redirect("/login")
        check(request, csrf)
        filename = Path(material.filename or "").name
        title = title.strip()
        with closing(library(user)) as conn:
            row = conn.execute(
                "SELECT id FROM modules WHERE code=?", (module,)
            ).fetchone()
            if not row or not filename or not title:
                return render(
                    request,
                    conn,
                    user,
                    module,
                    message="Choose a module, name the lecture and select a file.",
                    status=400,
                )
            data = material.file.read(128 * 1024**2 + 1)
            if len(data) > 128 * 1024**2:
                return render(
                    request,
                    conn,
                    user,
                    module,
                    message="Choose a file under 128 MB.",
                    status=413,
                )
            try:
                unit, pages = extract_material(filename, data, ocr)
            except Exception as exc:  # noqa: BLE001 -- optional decoders use different exception types
                logging.getLogger(__name__).warning(
                    "Attachment stored without indexing (%s)", type(exc).__name__
                )
                # Keep the original available even if a decoder cannot read it.
                unit, pages = "File", []
            with conn:
                conn.execute("BEGIN")
                doc_id = store_pages(
                    conn, row["id"], filename, data, pages, backfill=True
                )
                conn.execute(
                    """INSERT INTO materials VALUES (?,?,?,?) ON CONFLICT(document_id)
                    DO UPDATE SET title=excluded.title""",
                    (doc_id, title, unit, data),
                )
                if pages:
                    conn.execute(
                        "UPDATE materials SET unit=? WHERE document_id=?",
                        (unit, doc_id),
                    )
                    conn.execute(
                        "UPDATE documents SET page_count=? WHERE id=?",
                        (len(pages), doc_id),
                    )
            return redirect("/", module=module)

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
    uvicorn.run(create_app(Path("lectures.db")), host="127.0.0.1", port=8765)
