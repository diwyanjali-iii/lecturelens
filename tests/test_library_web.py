# Exercises account isolation, import limits, citations, and search states through the web routes.

from io import BytesIO

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook
from pptx import Presentation

from lecturelens.services import search
from lecturelens.services.lecture_files import extract_material
from lecturelens.web import create_app


# Stub search scoring to keep the browser-route tests independent of model downloads.
@pytest.fixture(autouse=True)
def use_deterministic_search(monkeypatch):
    monkeypatch.delenv("LECTURELENS_EMBEDDING_MODEL", raising=False)
    monkeypatch.setattr(search, "_reranker", lambda: None)


def post(client, url, **fields):
    return client.post(url, data={"csrf": client.cookies["ll_csrf"], **fields})


def test_accounts_modules_and_files_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    app = create_app(tmp_path / "library.db")
    with TestClient(app) as client:
        assert client.get("/").url.path == "/login"
        client.get("/signup")
        response = post(
            client, "/signup", username="student", password="sample passphrase"
        )
        assert "Add your first module" in response.text and "ITSA" not in response.text
        for code in ["ALGO", "BIO"]:
            post(client, "/modules", code=code, name=code)
            for filename, data in [
                ("notes.txt", f"{code} example".encode()),
                ("archive.bin", b"\x00\x01"),
            ]:
                response = client.post(
                    "/import",
                    data={
                        "module": code,
                        "title": code + " lecture",
                        "csrf": client.cookies["ll_csrf"],
                    },
                    files={"material": (filename, data)},
                )
                assert response.status_code == 200
            assert "Attachment only" in response.text
        result = client.get("/search", params={"module": "ALGO", "question": "example"})
        assert "ALGO example" in result.text and "BIO example" not in result.text
        assert client.get("/files/2").content == b"\x00\x01"
        post(client, "/logout")
        assert client.get("/files/1").url.path == "/login"
        post(client, "/signup", username="other", password="another passphrase")
        assert client.get("/files/1").status_code == 404
        assert "ALGO lecture" not in client.get("/", params={"module": "ALGO"}).text
        post(client, "/logout")
        assert (
            post(client, "/login", username="student", password="incorrect").status_code
            == 400
        )
        assert (
            post(
                client, "/login", username="student", password="sample passphrase"
            ).status_code
            == 200
        )
        assert "ALGO lecture" in client.get("/", params={"module": "ALGO"}).text

        # Removing an indexed module should clear its files and preserve the other module.
        selected = client.get("/", params={"module": "ALGO"})
        assert 'action="/modules/1/remove"' in selected.text
        assert (
            client.post("/modules/1/remove", data={"csrf": "invalid"}).status_code
            == 403
        )
        removed = post(client, "/modules/1/remove")
        assert removed.url.path == "/" and "ALGO" not in removed.text
        assert client.get("/files/1").status_code == 404
        assert client.get("/files/2").status_code == 404
        assert client.get("/files/3").content == b"BIO example"


def test_office_and_html_extraction():
    doc = Document()
    doc.add_paragraph("Lecture introduction")
    slides = Presentation()
    slide = slides.slides.add_slide(slides.slide_layouts[0])
    slide.shapes.title.text = "Circuits"
    sheet = Workbook()
    sheet.active.append(["Week", "Topic"])
    for filename, item, needle, unit in [
        ("notes.docx", doc, "Lecture introduction", "Document"),
        ("slides.pptx", slides, "Circuits", "Slide"),
        ("table.xlsx", sheet, "Topic", "Sheet"),
    ]:
        data = BytesIO()
        item.save(data)
        label, pages = extract_material(filename, data.getvalue(), False)
        assert label == unit and needle in pages[0][1]
    _, pages = extract_material(
        "notes.html", b"<script>ignore()</script><p>Queues</p>", False
    )
    assert pages == [(1, "Queues")]


def test_open_uploaded_documents_from_lecture_cards(tmp_path, monkeypatch):
    monkeypatch.setattr("lecturelens.web.powerpoint_slide_image", lambda *a, **kw: None)
    with pymupdf.open() as pdf:
        for heading in ("First PDF page", "Second PDF page"):
            pdf.new_page().insert_text((28, 40), heading)
        pdf_bytes = pdf.tobytes()
    deck = Presentation()
    for heading in ("First slide", "Second slide"):
        slide = deck.slides.add_slide(deck.slide_layouts[0])
        slide.shapes.title.text = heading
    pptx = BytesIO()
    deck.save(pptx)

    with TestClient(
        create_app(tmp_path / "library.db", background_indexing=False)
    ) as client:
        assert client.get("/files/1/open").url.path == "/login"
        client.get("/signup")
        post(client, "/signup", username="viewer", password="sample passphrase")
        post(client, "/modules", code="DSA", name="Algorithms")
        for filename, data in (
            ("notes.pdf", pdf_bytes),
            ("intro.pptx", pptx.getvalue()),
            ("reading.txt", b"Second topic\n<img src=x onerror=alert(1)>"),
            ("archive.bin", b"\x00\x01"),
        ):
            uploads = client.post(
                "/import",
                data={"module": "DSA", "csrf": client.cookies["ll_csrf"]},
                files={"material": (filename, data)},
            )
            assert uploads.status_code == 200
        assert 'href="/files/1/open"' in uploads.text
        assert 'href="/files/2/open"' in uploads.text

        first = client.get("/files/1/open")
        assert first.status_code == 200
        assert 'aria-label="Module navigation"' in first.text
        assert 'src="/files/1/pages/1"' in first.text
        assert 'href="?position=2"' in first.text
        second = client.get("/files/1/open?position=2")
        assert 'src="/files/1/pages/2"' in second.text
        assert "Second PDF page" in second.text
        assert "First PDF page" not in second.text
        assert 'href="?position=1"' in second.text
        assert client.get("/files/1/pages/2").headers["content-type"] == "image/png"
        assert client.get("/files/1/open?position=3").status_code == 404
        assert client.get("/files/1").content == pdf_bytes
        assert (
            client.get("/files/1")
            .headers["content-disposition"]
            .startswith("attachment")
        )

        slides = client.get("/files/2/open?position=2")
        assert 'src="/files/2/slides/2"' in slides.text
        assert "Second slide" in slides.text
        assert "First slide" not in slides.text
        assert client.get("/files/2/slides/2").json() == {"text": "Second slide"}
        assert "&lt;img src=x onerror=alert(1)&gt;" in client.get("/files/3/open").text
        assert "Download the original" in client.get("/files/4/open").text

        post(client, "/logout")
        client.get("/signup")
        post(client, "/signup", username="other", password="another passphrase")
        assert client.get("/files/1/open").status_code == 404
        assert client.get("/files/1/pages/2").status_code == 404


def test_pdf_import_keeps_page_100_and_rejects_longer_pdfs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    with (
        TestClient(create_app(tmp_path / "library.db")) as client,
        pymupdf.open() as document,
    ):
        client.get("/signup")
        post(client, "/signup", username="student", password="sample passphrase")
        post(client, "/modules", code="CS", name="Computing")
        for _ in range(99):
            document.new_page()
        document.new_page().insert_text((72, 72), "End of the lecture.")
        fields = {
            "module": "CS",
            "title": "Long lecture",
            "csrf": client.cookies["ll_csrf"],
        }
        response = client.post(
            "/import", data=fields, files={"material": ("full.pdf", document.tobytes())}
        )
        assert response.status_code == 200
        result = client.get(
            "/search", params={"module": "CS", "question": "End of the lecture"}
        )
        assert "Page 100" in result.text and "End of the lecture." in result.text

        document.new_page()
        response = client.post(
            "/import",
            data=fields,
            files={"material": ("too-long.pdf", document.tobytes())},
        )
        assert response.status_code == 413
        assert (
            "This PDF has 101 pages. The limit is 100 pages per PDF." in response.text
        )
        assert client.get("/files/2").status_code == 404

        mixed = client.post(
            "/import",
            data={"module": "CS", "csrf": client.cookies["ll_csrf"]},
            files=[
                ("material", ("too-long.pdf", document.tobytes())),
                (
                    "material",
                    ("study-notes.txt", b"Keep valid files in a mixed batch."),
                ),
            ],
        )
        assert mixed.status_code == 200
        assert "Imported 1 of 2 files." in mixed.text
        assert "too-long.pdf: This PDF has 101 pages." in mixed.text
        assert client.get("/files/2").content == b"Keep valid files in a mixed batch."


# Follow a cited PDF page to its image and text and verify private access.
def test_library_search_previews_the_cited_pdf_page(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    with TestClient(create_app(tmp_path / "library.db")) as client:
        client.get("/signup")
        post(client, "/signup", username="student", password="sample passphrase")
        for code, name in [("A", "Algorithms"), ("S", "Systems")]:
            post(client, "/modules", code=code, name=name)
            with pymupdf.open() as pdf:
                pdf.new_page(width=400, height=200)
                pdf.new_page(width=200, height=400).insert_text(
                    (25, 50), name + " citation"
                )
                upload = client.post(
                    "/import",
                    data={
                        "module": code,
                        "title": code + " lecture",
                        "csrf": client.cookies["ll_csrf"],
                    },
                    files={"material": (code + ".pdf", pdf.tobytes())},
                )
                assert upload.status_code == 200

        results = client.get("/search", params={"question": "citation"})
        assert "Algorithms citation" in results.text
        assert "Systems citation" not in results.text
        assert 'data-citation-url="/files/1/pages/2"' in results.text
        assert 'data-citation-url="/files/2/pages/2"' not in results.text
        assert 'data-citation-title="A lecture · Page 2"' in results.text
        assert 'id="citation-page"' in results.text

        scoped = client.get("/search", params={"question": "citation", "module": "A"})
        assert (
            "Algorithms citation" in scoped.text
            and "Systems citation" not in scoped.text
        )

        systems = client.get("/search", params={"question": "citation", "module": "S"})
        assert (
            "Systems citation" in systems.text
            and "Algorithms citation" not in systems.text
        )
        assert 'data-citation-url="/files/2/pages/2"' in systems.text
        preview = client.get("/files/1/pages/2")
        assert preview.headers["content-type"] == "image/png"
        text = client.get("/files/1/pages/2?text_only=true")
        assert text.json()["ocr"] is False
        assert text.json()["text"].strip() == "Algorithms citation"
        pixmap = pymupdf.Pixmap(preview.content)
        assert (pixmap.width, pixmap.height) == (400, 800)
        assert client.get("/files/1/pages/3").status_code == 404

        post(client, "/logout")
        assert (
            client.get("/files/1/pages/2", follow_redirects=False).headers["location"]
            == "/login"
        )
        client.get("/signup")
        post(client, "/signup", username="other", password="different passphrase")
        assert client.get("/files/1/pages/2").status_code == 404
        assert (
            "Algorithms citation"
            not in client.get("/search", params={"question": "citation"}).text
        )


def test_powerpoint_result_opens_the_cited_slide_in_the_private_library(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    monkeypatch.setattr(
        "lecturelens.web.powerpoint_slide_image", lambda original, number: None
    )
    with TestClient(create_app(tmp_path / "library.db")) as client:
        client.get("/signup")
        post(client, "/signup", username="student", password="sample passphrase")
        post(client, "/modules", code="DSA", name="Algorithms")
        slides = Presentation()
        for title in ["Binary search", "Linear search"]:
            slide = slides.slides.add_slide(slides.slide_layouts[0])
            slide.shapes.title.text = title
        slide.placeholders[1].text = "Compare elements in sequence."
        file = BytesIO()
        slides.save(file)
        upload = client.post(
            "/import",
            data={"module": "DSA", "csrf": client.cookies["ll_csrf"]},
            files={"material": ("Searching.pptx", file.getvalue())},
        )
        assert upload.status_code == 200

        results = client.get(
            "/search", params={"module": "DSA", "question": "Linear search"}
        )
        assert "Open slide" in results.text
        assert 'data-citation-title="Searching · Slide 2"' in results.text
        assert 'data-citation-url="/files/1/slides/2"' in results.text
        url = "/files/1/slides/2"
        preview = client.get(url)
        assert preview.json()["text"] == "Linear search\nCompare elements in sequence."
        assert preview.headers["cache-control"] == "private, no-store"
        assert client.get("/files/1/slides/3").status_code == 404

        post(client, "/logout")
        assert client.get(url, follow_redirects=False).headers["location"] == "/login"
        client.get("/signup")
        post(client, "/signup", username="other", password="another passphrase")
        assert client.get(url).status_code == 404


# Check filename defaults and protect a custom title when the same material is imported again.
def test_batch_upload_uses_filenames_and_preserves_renamed_title(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    with TestClient(create_app(tmp_path / "library.db")) as client:
        client.get("/signup")
        post(client, "/signup", username="student", password="sample passphrase")
        module = post(client, "/modules", code="CS", name="Computing")
        assert 'name="material" multiple' in module.text

        filename = "L1. Introduction to Data Structures  Algorithms.txt"
        files = [
            ("material", (filename, b"Queues preserve insertion order.")),
            ("material", ("L2. Stacks.txt", b"Stacks remove items in reverse order.")),
        ]
        upload = client.post(
            "/import",
            data={"module": "CS", "csrf": client.cookies["ll_csrf"]},
            files=files,
        )
        assert upload.status_code == 200
        assert (
            'data-lecture-title="L1. Introduction to Data Structures  Algorithms"'
            in upload.text
        )
        assert 'data-lecture-title="L2. Stacks"' in upload.text

        assert post(client, "/files/1/rename", title="   ").status_code == 400
        renamed = post(client, "/files/1/rename", title="Queues and Algorithms")
        assert 'data-lecture-title="Queues and Algorithms"' in renamed.text

        reupload = client.post(
            "/import",
            data={"module": "CS", "csrf": client.cookies["ll_csrf"]},
            files=files,
        )
        assert 'data-lecture-title="Queues and Algorithms"' in reupload.text
        assert client.get("/files/3").status_code == 404
        download = client.get("/files/1")
        assert download.content == b"Queues preserve insertion order."
        assert (
            "L1.%20Introduction%20to%20Data%20Structures%20%20Algorithms.txt"
            in download.headers["content-disposition"]
        )

        result = client.get(
            "/search", params={"module": "CS", "question": "What is a queue?"}
        )
        assert "Queues and Algorithms" in result.text and filename in result.text

        post(client, "/logout")
        client.get("/signup")
        post(client, "/signup", username="other", password="different passphrase")
        assert post(client, "/files/1/rename", title="Other account").status_code == 404


def test_search_distinguishes_weak_matches_from_an_empty_module(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )

    class Reranker:
        def predict(self, pairs, **kwargs):
            return [-10.0] * len(pairs)

    monkeypatch.setattr(search, "_reranker", Reranker)
    with TestClient(create_app(tmp_path / "library.db")) as client:
        client.get("/signup")
        post(client, "/signup", username="student", password="sample passphrase")
        post(client, "/modules", code="A", name="Algorithms")
        params = {"module": "A", "question": "How does a telescope focus?"}
        assert (
            "There are no searchable passages"
            in client.get("/search", params=params).text
        )
        client.post(
            "/import",
            data={"module": "A", "csrf": client.cookies["ll_csrf"]},
            files={"material": ("notes.txt", b"A queue serves the oldest item first.")},
        )
        result = client.get("/search", params=params)
        assert result.status_code == 200
        assert "The content is not available" in result.text
        assert "No keywords from this question were found." in result.text
        assert "Related keyword matches" not in result.text
        assert "search-hit rounded" not in result.text
