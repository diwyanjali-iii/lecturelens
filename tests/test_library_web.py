from io import BytesIO

from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook
from pptx import Presentation

from lecturelens.services import search
from lecturelens.services.lecture_files import extract_material
from lecturelens.web import create_app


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
        assert client.post("/modules/1/remove", data={"csrf": "invalid"}).status_code == 403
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
