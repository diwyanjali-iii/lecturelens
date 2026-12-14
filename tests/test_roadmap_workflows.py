# Covers end-to-end study workflows in temporary account libraries with locally generated fixtures.

import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from io import BytesIO
from zipfile import ZipFile

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

from lecturelens import accounts, web
from lecturelens.db.connection import get_connection
from lecturelens.services import handwriting, search
from lecturelens.services.answers import Answer, LocalAnswerUnavailable, verify_claims
from lecturelens.services.evaluate import evaluate, markdown
from lecturelens.services.index_queue import process_one


# Give each test an isolated library and replace model ranking with deterministic results.
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        search, "_encode", lambda texts: [[1.0] + [0.0] * 383 for _ in texts]
    )
    monkeypatch.setattr(search, "_reranker", lambda: None)
    monkeypatch.delenv("LECTURELENS_EMBEDDING_MODEL", raising=False)
    with TestClient(
        web.create_app(tmp_path / "library.db", background_indexing=False)
    ) as test_client:
        yield test_client


def signup(client, username="student"):
    client.get("/signup")
    return post(client, "/signup", username=username, password="temporary passphrase")


def post(client, endpoint, **fields):
    return client.post(endpoint, data={"csrf": client.cookies["ll_csrf"], **fields})


def upload(client, filename, data, **fields):
    return client.post(
        "/import",
        data={"csrf": client.cookies["ll_csrf"], "module": "DSA", **fields},
        files={"material": (filename, data)},
    )


def test_replacement_and_background_index_keep_the_lecture_id(client, tmp_path):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    assert (
        upload(
            client, "queues.txt", b"A queue stores the oldest item first."
        ).status_code
        == 200
    )
    assert (
        upload(
            client, "duplicate.txt", b"A queue stores the oldest item first."
        ).status_code
        == 200
    )

    def progress():
        [job] = client.get("/index-progress?module=DSA").json()
        return job

    assert progress() == {"id": 1, "total": 1, "indexed": 0, "failed": 0, "queued": 1}
    (database,) = [
        p
        for p in (tmp_path / "library.accounts").glob("*.db")
        if p.name != "accounts.db"
    ]
    with closing(get_connection(database)) as conn:
        assert process_one(conn)
        assert not process_one(conn)
    assert progress()["indexed"] == 1
    assert progress()["queued"] == 0

    replacement = b"A priority queue removes the item with the highest priority."
    result = client.post(
        "/files/1/replace",
        data={"csrf": client.cookies["ll_csrf"]},
        files={"material": ("new-queues.txt", replacement)},
    )
    assert result.status_code == 200
    assert progress()["queued"] == 1
    assert progress()["indexed"] == 0
    assert client.get("/files/1").content == replacement
    assert "queues</span>" in client.get("/?module=DSA").text
    assert "highest priority" in client.get("/search?module=DSA&question=queue").text


def test_mixed_upload_searches_native_text_and_handwritten_scans(client, monkeypatch):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    assert 'name="handwritten" value="true" checked' in client.get("/?module=DSA").text
    photo = BytesIO()
    Image.new("RGB", (120, 100), "white").save(photo, format="PNG")
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "A queue retrieves its oldest item first.")
        page.insert_image(pymupdf.Rect(0, 100, 120, 200), stream=photo.getvalue())
        document.new_page().insert_image(
            pymupdf.Rect(0, 0, 120, 100), stream=photo.getvalue()
        )
        pdf = document.tobytes()
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[0])
    slide.shapes.title.text = "Linear Search"
    slide.placeholders[1].text = (
        "Benefits:\nEasy algorithm to understand\nArray can be in any order\n"
        "Disadvantages:\nInefficient for large arrays"
    )
    slide.shapes.add_picture(BytesIO(photo.getvalue()), Inches(1), Inches(5))
    scan = deck.slides.add_slide(deck.slide_layouts[6])
    scan.shapes.add_picture(BytesIO(photo.getvalue()), Inches(1), Inches(1))
    pptx = BytesIO()
    deck.save(pptx)
    readings = iter(
        [
            "Physical topology is the arrangement of devices and cables.",
            "An adjacency matrix records which vertices are connected.",
        ]
    )
    monkeypatch.setattr(
        handwriting,
        "recognize_page",
        lambda page: handwriting.HandwritingResult(next(readings), False),
    )
    monkeypatch.setattr(web, "powerpoint_slide_image", lambda *args, **kwargs: None)
    uploaded = client.post(
        "/import",
        data={
            "module": "DSA",
            "csrf": client.cookies["ll_csrf"],
            "handwritten": "true",
        },
        files=[
            ("material", ("mixed.pdf", pdf)),
            ("material", ("mixed.pptx", pptx.getvalue())),
        ],
    )
    assert uploaded.status_code == 200
    assert next(readings, None) is None
    assert client.get("/files/1").content == pdf
    assert client.get("/files/2").content == pptx.getvalue()
    for question, excerpt, citation in [
        ("What is a queue?", "A queue retrieves", "/files/1/pages/1"),
        ("What is physical topology?", "arrangement of devices", "/files/1/pages/2"),
        (
            "What are the benefits of linear search?",
            "Array can be in any order",
            "/files/2/slides/1",
        ),
        ("What is an adjacency matrix?", "vertices are connected", "/files/2/slides/2"),
    ]:
        result = client.get("/search", params={"question": question})
        assert excerpt in result.text
        assert f'data-citation-url="{citation}"' in result.text
        assert "Inefficient for large arrays" not in result.text
    assert client.get("/files/2/slides/2").headers["content-type"] == "image/png"
    assert client.get("/files/2/slides/2?text_only=true").json() == {
        "text": "An adjacency matrix records which vertices are connected."
    }
    assert "Original slide 2" in client.get("/files/2/handwriting").text
    assert client.get("/files/2/handwriting?page_number=1").status_code == 404


# Connect handwriting OCR warnings to indexed text and the cited page preview.
def test_scanned_page_can_be_reindexed_with_handwriting_ocr(client, monkeypatch):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    image = BytesIO()
    Image.new("RGB", (20, 20), "white").save(image, format="PNG")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_image(
            pymupdf.Rect(0, 0, 100, 100), stream=image.getvalue()
        )
        data = pdf.tobytes()
    assert "OCR available" in upload(client, "scan.pdf", data).text

    monkeypatch.setattr(
        handwriting,
        "recognize_page",
        lambda page: handwriting.HandwritingResult(
            "Queue serves the \ufffd oldest entry first.", True
        ),
    )
    result = post(client, "/files/1/replace", handwritten="true")
    assert result.status_code == 200
    assert "Needs review (1)" in result.text
    assert client.get("/files/1").content == data
    result = client.get("/search?module=DSA&question=Queue")
    assert "Queue serves the oldest entry first." in result.text
    assert 'data-citation-url="/files/1/pages/1"' in result.text
    preview = client.get("/files/1/pages/1?text_only=true")
    assert preview.json() == {
        "text": "Queue serves the oldest entry first.",
        "ocr": True,
    }
    assert client.get("/files/1/pages/2?text_only=true").status_code == 404


def test_handwriting_ocr_separates_tilted_faint_lines(monkeypatch):
    image = Image.new("RGB", (740, 430), (246, 246, 246))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=27)
    for y in (80, 145, 207, 274):
        draw.text(
            (45, y), "Queue serves the oldest item first", font=font, fill=(208,) * 3
        )
    image = image.rotate(9, expand=True, fillcolor=(246,) * 3)
    data = BytesIO()
    image.save(data, format="PNG")
    monkeypatch.setattr(
        handwriting,
        "read_lines",
        lambda lines: [("Queue serves the oldest item first", 0.95)] * len(lines),
    )
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=image.width, height=image.height)
        page.insert_image(page.rect, stream=data.getvalue())
        result = handwriting.recognize_with_trocr(page)
    assert result.text.splitlines() == ["Queue serves the oldest item first"] * 4
    assert result.needs_review is True


def test_backup_restore_is_account_scoped_and_idempotent(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    content = b"A queue serves an item in arrival order."
    upload(client, "queues.txt", content)
    response = client.get("/settings/backup")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    with ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"manifest.json", "materials/1"}
    post(client, "/logout")
    assert (
        client.get("/settings/backup", follow_redirects=False).headers["location"]
        == "/login"
    )
    signup(client, "other student")
    assert client.get("/files/1").status_code == 404

    def restore(blob):
        return client.post(
            "/settings/restore",
            data={"csrf": client.cookies["ll_csrf"]},
            files={"backup": ("lecture-backup.zip", blob)},
        )

    assert restore(b"invalid file").status_code == 400
    assert (
        "Restored 1 lectures and skipped 0 duplicates."
        in restore(response.content).text
    )
    assert client.get("/files/1").content == content
    assert "arrival order" in client.get("/search?module=DSA&question=queue").text
    assert (
        "Restored 0 lectures and skipped 1 duplicates."
        in restore(response.content).text
    )


# Keep verified excerpts inside the selected scope and reject unsupported text.
def test_verified_answer_renders_only_support_from_the_selected_scope(
    client, monkeypatch
):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "queues.txt", b"A queue serves the oldest entry first.")

    generated = []

    def answer(_question, hits):
        generated.append(1)
        return verify_claims(
            {
                "claims": [
                    {"source": 1, "text": "A queue serves the oldest entry first."},
                    {"source": 1, "text": "Invented explanation."},
                    {"source": 2, "text": "A queue serves the oldest entry first."},
                ]
            },
            hits,
        )

    monkeypatch.setattr(web, "generate_answer", answer)
    fields = {"module": "DSA", "question": "What does a queue serve?"}
    assert client.post("/answer", data={**fields, "csrf": "invalid"}).status_code == 403
    submission = client.post(
        "/answer",
        data={**fields, "csrf": client.cookies["ll_csrf"]},
        follow_redirects=False,
    )
    assert submission.status_code == 303
    location = submission.headers["Location"]
    assert location.startswith("/answer?view=")
    result = client.get(location)
    assert client.get(location).text == result.text
    assert generated == [1]
    assert "Cited answer" in result.text
    assert "Unverified claims were omitted (2)." in result.text
    assert "Invented explanation" not in result.text
    assert '<details class="answer-source">' in result.text
    assert 'aria-label="Module navigation"' in result.text

    post(client, "/logout")
    signup(client, "other-student")
    assert client.get(location, follow_redirects=False).headers["Location"] == "/"


def test_module_sidebar_is_shared_across_signed_in_pages(client):
    login = client.get("/login").text
    assert 'aria-label="Module navigation"' not in login
    assert '<a class="skip-link" href="#main-content">' in login
    assert '<main id="main-content" tabindex="-1"' in login
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "notes.txt", b"A queue serves the oldest entry first.")

    for path in (
        "/",
        "/study",
        "/settings",
        "/profile",
        "/search?question=queue",
        "/study/related/1",
    ):
        html = client.get(path).text
        assert html.count('<a class="skip-link" href="#main-content">') == 1
        assert html.count('<main id="main-content" tabindex="-1"') == 1
        assert html.count('aria-label="Module navigation"') == 1
        assert "Algorithms" in html
        assert 'id="new-module-button"' in html
        assert 'id="new-module"' in html
    assert 'href="/study" aria-current="page"' in client.get("/study").text

    update = client.post(
        "/settings/model",
        data={"embedding": "minilm", "csrf": client.cookies["ll_csrf"]},
        follow_redirects=False,
    )
    assert update.status_code == 303
    assert "Model saved." in client.get(update.headers["Location"]).text


def test_cited_answer_shows_best_matching_excerpt_when_ollama_is_unavailable(
    client, monkeypatch
):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "queues.txt", b"A queue serves the oldest entry first.")

    def unavailable(_question, _hits):
        raise LocalAnswerUnavailable("Connection refused")

    monkeypatch.setattr(web, "generate_answer", unavailable)
    result = post(client, "/answer", module="DSA", question="What does a queue serve?")
    assert result.status_code == 200
    cited_answer = result.text.split('aria-label="Cited answer">', 1)[1].split(
        "</section>", 1
    )[0]
    assert "Local AI is unavailable." in cited_answer
    assert "A queue serves the oldest entry first." in cited_answer
    assert '<details class="answer-source">' in cited_answer


def test_account_menu_and_private_profile(client):
    assert (
        client.get("/profile", follow_redirects=False).headers["location"] == "/login"
    )
    assert 'id="account-menu"' not in client.get("/login").text
    signup(client, "learner")
    landing = client.get("/")
    assert 'aria-label="Module navigation"' in landing.text
    menu = landing.text.split('<details id="account-menu"', 1)[1].split(
        "</details>", 1
    )[0]
    assert 'href="/profile"' in menu
    assert 'href="/settings"' in menu
    assert 'action="/logout"' in menu

    details = {
        "first_name": "  Amaya  ",
        "second_name": "Jayasinghe",
        "birthday": "2004-02-29",
        "education_status": "undergraduate",
    }
    assert client.post("/profile", data={**details, "csrf": "wrong"}).status_code == 403
    assert post(client, "/profile").status_code == 400
    saved = post(client, "/profile", **details)
    assert saved.url.path == "/profile"
    assert "Profile saved." in saved.text
    assert 'value="Amaya"' in saved.text
    assert 'value="Jayasinghe"' in saved.text
    assert 'value="2004-02-29"' in saved.text
    assert 'value="undergraduate" selected' in saved.text

    revised = post(client, "/profile", **{**details, "second_name": "Silva"})
    assert 'value="Silva"' in revised.text
    assert ">AS</span>" in client.get("/").text
    invalid = post(
        client,
        "/profile",
        **{
            **details,
            "first_name": "Changed",
            "birthday": (date.today() + timedelta(days=1)).isoformat(),
            "education_status": "unknown",
        },
    )
    assert invalid.status_code == 400
    assert 'value="Changed"' in invalid.text
    assert 'aria-describedby="birthday-error"' in invalid.text
    assert 'aria-describedby="education-status-error"' in invalid.text
    assert 'value="Amaya"' in client.get("/profile").text
    assert "2004-02-29" not in client.get("/settings").text

    post(client, "/logout")
    signup(client, "another-learner")
    assert "Amaya" not in client.get("/profile").text
    assert "2004-02-29" not in client.get("/profile").text


def test_old_password_is_upgraded_and_repeated_logins_get_rate_limited(
    client, tmp_path
):
    assert signup(client).status_code == 200
    post(client, "/logout")
    password = "temporary passphrase"
    db_path = tmp_path / "library.accounts" / "accounts.db"
    salt = b"0" * 16
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            "UPDATE users SET salt=?,digest=?",
            (salt, accounts.Accounts.digest(password, salt)),
        )
    client.get("/login")
    assert post(client, "/login", username="student", password=password).url.path == "/"
    with closing(sqlite3.connect(db_path)) as db:
        assert (
            db.execute("SELECT digest FROM users")
            .fetchone()[0]
            .startswith(b"$argon2id")
        )
    post(client, "/logout")
    for _ in range(accounts.ACCOUNT_ATTEMPT_LIMIT):
        assert (
            post(
                client, "/login", username="student", password="wrong password"
            ).status_code
            == 400
        )
    limited = post(client, "/login", username="STUDENT", password=password)
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) > 0


def test_evaluation_matches_document_and_citation(tmp_path, monkeypatch):
    def vectors(texts):
        return [
            [1.0, 0.0] + [0.0] * 382
            if "queue" in text.lower()
            else [0.0, 1.0] + [0.0] * 382
            for text in texts
        ]

    monkeypatch.setattr(search, "_encode", vectors)
    monkeypatch.setattr(search, "_reranker", lambda: None)
    first, second = tmp_path / "queues.txt", tmp_path / "networking.txt"
    first.write_text("A queue retains insertion order.")
    second.write_text("Networks transmit signals.")
    cases = [
        {
            "question": "What is a queue?",
            "module": "DSA",
            "file": first.name,
            "position": 1,
        }
    ]
    report = evaluate(
        [{"module": "DSA", "path": first}, {"module": "WEB", "path": second}],
        cases,
        (False, True),
    )
    assert len(report) == 4
    assert all(
        item["recall1"] == item["recall5"] == item["mrr"] == 1
        for item in report.values()
    )
    assert "1.000 → 1.000" in markdown(report, report)


def pdf_bytes(*pages):
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((50, 50), text)
        return pdf.tobytes()


# Check that saved query links preserve their module and lecture filters.
def test_workspace_filters_and_saved_searches(client, tmp_path, monkeypatch):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "first.PDF", pdf_bytes("First algorithm passage"))
    upload(client, "second.pdf", pdf_bytes("Second algorithm passage"))
    upload(client, "notes.txt", b"An algorithm described elsewhere.")
    with (
        sqlite3.connect(
            next(
                path
                for path in (tmp_path / "library.accounts").glob("*.db")
                if path.name != "accounts.db"
            )
        ) as db,
        db,
    ):
        db.execute("UPDATE documents SET uploaded_at='2026-12-01 23:59:59' WHERE id=1")
        db.execute("UPDATE documents SET uploaded_at='2026-12-02 00:00:00' WHERE id=2")

    filters = {
        "lecture": 1,
        "file_type": "pdf",
        "uploaded_from": "2026-12-01",
        "uploaded_through": "2026-12-01",
    }
    search_url = "/search?question=algorithm&module=DSA&lecture=1&file_type=pdf"
    response = client.get(
        "/search", params={"question": "algorithm", "module": "DSA", **filters}
    )
    assert "First algorithm passage" in response.text
    assert "Second algorithm passage" not in response.text
    assert 'data-copy-citation="Algorithms – first, p. 1"' in response.text
    assert (
        client.get(
            "/search",
            params={"question": "algorithm", "lecture": 3, "file_type": "pdf"},
        ).text.find("No searchable passages match these filters.")
        != -1
    )
    assert (
        client.get(
            "/search", params={"question": "algorithm", "uploaded_from": "invalid"}
        ).status_code
        == 400
    )

    query = response.request.url.query.decode().split("&", 2)[2]
    assert (
        post(
            client, "/study/searches?" + query, question="algorithm", module="DSA"
        ).status_code
        == 200
    )
    study = client.get("/study")
    assert search_url.replace("&", "&amp;") in study.text
    assert "Clear history" in study.text
    assert post(client, "/study/history/clear").status_code == 200
    study = client.get("/study")
    assert "No recent searches yet." in study.text
    assert search_url.replace("&", "&amp;") in study.text

    # Answer generation must rerun the same filtered search.

    def cited_answer(question, hits):
        assert [hit["document_id"] for hit in hits] == [1]
        return Answer([(1, hits[0]["content"])], 0)

    monkeypatch.setattr(web, "generate_answer", cited_answer)
    assert (
        "First algorithm passage"
        in post(client, "/answer?" + query, question="algorithm", module="DSA").text
    )


def test_highlight_and_related_sources_use_the_cited_page(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "queue.pdf", pdf_bytes("A queue retrieves the first item."))
    upload(
        client,
        "list.pdf",
        pdf_bytes("A list has a first item.", "Another list passage."),
    )
    response = client.get("/search", params={"question": "queue", "lecture": 1})

    hit = int(re.search(r'data-match="(\d+)"', response.text)[1])
    plain = client.get("/files/1/pages/1").content
    highlighted = client.get("/files/1/pages/1", params={"match": hit, "q": "queue"})
    assert highlighted.headers["content-type"] == "image/png"
    assert highlighted.content != plain
    wrong_match = client.get(
        "/files/1/pages/1", params={"match": hit + 1, "q": "queue"}
    )
    assert wrong_match.content == plain

    related = client.get(f"/study/related/{hit}").text
    assert "/files/2/pages/1" in related and "/files/2/pages/2" in related
    assert "/files/1/pages/1" not in related


def test_bookmarks_are_private_and_move_with_backup(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    original = pdf_bytes("Study this queue.")
    upload(client, "queue.pdf", original)
    fields = {
        "document_id": 1,
        "position": 1,
        "source_hash": hashlib.sha256(original).hexdigest(),
        "note": "Remember to check the head.",
        "bookmarked": "true",
    }
    assert (
        client.post("/study/notes", data={**fields, "csrf": "bad"}).status_code == 403
    )
    assert post(client, "/study/notes", **{**fields, "position": 2}).status_code == 404
    assert "Remember to check the head." in post(client, "/study/notes", **fields).text
    post(client, "/study/searches?lecture=1", question="queues", module="DSA")
    assert (
        client.post(
            "/files/1/replace",
            data={"csrf": client.cookies["ll_csrf"]},
            files={"material": ("revised.pdf", pdf_bytes("A different version."))},
        ).status_code
        == 200
    )
    assert "Source replaced" in client.get("/study").text
    backup = client.get("/settings/backup").content

    post(client, "/logout")
    signup(client, "another-student")
    assert "Remember to check the head." not in client.get("/study").text
    assert post(client, "/study/notes", **fields).status_code == 404
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "other.txt", b"A different lecture before import.")
    restored = client.post(
        "/settings/restore",
        data={"csrf": client.cookies["ll_csrf"]},
        files={"backup": ("lecturelens.zip", BytesIO(backup))},
    )
    assert restored.status_code == 200
    study = client.get("/study").text
    assert "Remember to check the head." in study
    assert "Source replaced" in study
    assert "module=DSA&amp;lecture=2" in study


# Verify both exact playback offsets and the fallback for older recordings.
def test_recording_links_seek_exact_and_legacy_timestamps(
    client, tmp_path, monkeypatch
):

    def extract(filename, data, ocr, **options):
        options["timestamps"][1] = 67.25
        return "Segment", [(1, "[1:07] Review the queue in this recording.")]

    monkeypatch.setattr(web, "extract_material", extract)
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    data = b"recording bytes"
    upload(client, "lecture.wav", data)
    results = client.get("/search", params={"question": "queue"}).text
    assert 'data-media-start="67.25"' in results and "Play from 1:07" in results

    part = client.get("/files/1/media", headers={"Range": "bytes=1-4"})
    assert part.status_code == 206 and part.content == data[1:5]
    assert part.headers["Content-Range"] == f"bytes 1-4/{len(data)}"
    assert part.headers["content-type"] == "audio/wav"
    assert (
        client.get("/files/1/media", headers={"Range": "bytes=99-"}).status_code == 416
    )

    with (
        sqlite3.connect(
            next(
                path
                for path in (tmp_path / "library.accounts").glob("*.db")
                if path.name != "accounts.db"
            )
        ) as db,
        db,
    ):
        db.execute("DELETE FROM media_timestamps")
    assert (
        'data-media-start="67"'
        in client.get("/search", params={"question": "queue"}).text
    )
    post(client, "/logout")
    signup(client, "other")
    assert client.get("/files/1/media").status_code == 404


def review_revision(client, page_number=1):
    editor = client.get(f"/files/1/handwriting?page_number={page_number}")
    assert editor.status_code == 200
    return re.search(r'name="revision_token" value="([^"]+)"', editor.text)[1]


def test_handwriting_editor_indexes_only_the_corrected_pdf_page(
    client, monkeypatch, tmp_path
):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    image = BytesIO()
    Image.new("RGB", (20, 20), "white").save(image, format="PNG")
    with pymupdf.open() as pdf:
        for _ in range(3):
            page = pdf.new_page()
            page.insert_image(pymupdf.Rect(0, 0, 100, 100), stream=image.getvalue())
        pdf.new_page().insert_text((30, 40), "Digitally authored page.")
        data = pdf.tobytes()

    monkeypatch.setattr(
        handwriting,
        "recognize_page",
        lambda page: handwriting.HandwritingResult(
            ["Oxidaton summary.\nSecond line.", "Neighbor passage.", "Other passage."][
                page.number
            ],
            page.number == 0,
        ),
    )
    result = upload(client, "handwritten.pdf", data, handwritten="true")
    assert "Review handwriting" in result.text
    editor = client.get("/files/1/handwriting").text
    assert "OCR text for page 1" in editor
    assert 'src="/files/1/pages/1"' in editor
    assert "Oxidaton summary.\nSecond line." in editor
    assert client.get("/files/1/handwriting?page_number=4").status_code == 404
    assert client.get("/files/1/handwriting?page_number=5").status_code == 404
    page_image = client.get("/files/1/pages/1").content
    client.get("/search?module=DSA&question=summary")
    source_hash = hashlib.sha256(data).hexdigest()
    post(
        client,
        "/study/notes",
        document_id=1,
        position=1,
        source_hash=source_hash,
        note="Read again",
        bookmarked="true",
    )
    (database,) = [
        p
        for p in (tmp_path / "library.accounts").glob("*.db")
        if p.name != "accounts.db"
    ]
    with closing(get_connection(database)) as conn, conn:
        conn.execute(
            "DELETE FROM vec_chunks WHERE chunk_id IN (SELECT id FROM chunks WHERE page_number=3)"
        )
        siblings = (
            "SELECT c.id, c.page_number, c.content, v.embedding FROM chunks c LEFT JOIN vec_chunks v"
            " ON v.chunk_id=c.id WHERE c.page_number != 1 ORDER BY c.id"
        )
        unchanged = [tuple(row) for row in conn.execute(siblings)]

    encoded = []

    def encode(texts):
        encoded.extend(texts)
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(search, "_encode", encode)
    rev = review_revision(client)
    new_text = "Oxidation corrected.\nKeep this line break."
    result = post(
        client, "/files/1/handwriting", page_number=1, text=new_text, revision_token=rev
    )
    assert result.status_code == 200
    assert "Page 1 saved and ready to search." in result.text
    assert new_text in result.text
    assert encoded == ["handwritten\nOxidation corrected.\nKeep this line break."]
    assert (
        post(
            client,
            "/files/1/handwriting",
            page_number=1,
            text="Stale draft",
            revision_token=rev,
        ).status_code
        == 409
    )
    with closing(get_connection(database)) as conn:
        assert [tuple(row) for row in conn.execute(siblings)] == unchanged
        assert (
            conn.execute(
                "SELECT count(*) FROM passage_fts WHERE passage_fts MATCH 'oxidation'"
            ).fetchone()[0]
            == 1
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM passage_fts WHERE passage_fts MATCH 'oxidaton'"
            ).fetchone()[0]
            == 0
        )

    assert client.get("/files/1").content == data
    assert client.get("/files/1/pages/1").content == page_image
    assert client.get("/files/1/pages/1?text_only=true").json()["text"] == new_text
    assert "Read again" in client.get("/study").text
    assert 'data-citation-url="/files/1/pages/1"' in client.get("/study").text
    assert "needs review" not in client.get("/?module=DSA").text
    assert (
        'data-citation-url="/files/1/pages/1"'
        in client.get("/search?module=DSA&question=oxidation").text
    )
    post(client, "/files/1/replace", handwritten="true")
    assert client.get("/files/1/pages/1?text_only=true").json()["text"] == new_text


def test_handwriting_queue_advances_through_flagged_pages(client, monkeypatch):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    image = BytesIO()
    Image.new("RGB", (80, 50), "white").save(image, format="PNG")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 40), "Digitally authored lecture introduction.")
        for _ in range(3):
            pdf.new_page().insert_image(
                pymupdf.Rect(0, 0, 160, 100), stream=image.getvalue()
            )
        original = pdf.tobytes()

    def recognize(page):
        return {
            1: handwriting.HandwritingResult(
                "Borderless table row: Oxidaton · iron.", True
            ),
            2: handwriting.HandwritingResult(
                "An accurately read handwritten note.", False
            ),
            3: handwriting.HandwritingResult(
                "Revise the second handwritten example.", True
            ),
        }[page.number]

    monkeypatch.setattr(handwriting, "recognize_page", recognize)
    result = upload(client, "mixed.pdf", original, handwritten="true")
    assert 'href="/files/1/handwriting?queue=true"' in result.text
    assert "Needs review (2)" in result.text

    queue = client.get("/files/1/handwriting?queue=true")
    assert queue.status_code == 200
    assert "2 flagged pages remaining" in queue.text
    assert "OCR text for page 2" in queue.text
    options = re.search(r'<select id="review-page".*?</select>', queue.text, re.DOTALL)[
        0
    ]
    assert re.findall(r'<option value="(\d+)"', options) == ["2", "4"]
    assert "Save and review next" in queue.text

    revision = review_revision(client, 2)
    saved = post(
        client,
        "/files/1/handwriting",
        page_number=2,
        text="Oxidation · iron.",
        revision_token=revision,
        queue="true",
    )
    assert "Page 2 saved and ready to search." in saved.text
    assert "1 flagged page remaining" in saved.text
    assert "OCR text for page 4" in saved.text
    assert "Needs review (1)" in client.get("/?module=DSA").text
    search_result = client.get("/search?module=DSA&question=oxidation")
    assert "Oxidation · iron." in search_result.text
    assert 'data-citation-url="/files/1/pages/2"' in search_result.text
    assert client.get("/files/1").content == original

    stale = post(
        client,
        "/files/1/handwriting",
        page_number=2,
        text="Draft to keep.",
        revision_token=revision,
        queue="true",
    )
    assert stale.status_code == 409
    assert "Draft to keep." in stale.text
    assert "Needs review (1)" in client.get("/?module=DSA").text

    finished = post(
        client,
        "/files/1/handwriting",
        page_number=4,
        text="Second handwritten example corrected.",
        revision_token=review_revision(client, 4),
        queue="true",
    )
    assert "Page 4 saved and ready to search." in finished.text
    assert "0 flagged pages remaining" in finished.text
    assert "Save and review next" not in finished.text
    assert "Needs review (" not in client.get("/?module=DSA").text
    assert (
        "OCR text for page 3" in client.get("/files/1/handwriting?page_number=3").text
    )


def test_handwriting_editor_handles_legacy_images_and_backup(
    client, monkeypatch, tmp_path
):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    image = BytesIO()
    first = Image.new("RGB", (32, 32), "white")
    second = Image.new("RGB", (32, 32), "lightblue")
    first.save(image, format="TIFF", save_all=True, append_images=[second])
    original = image.getvalue()
    monkeypatch.setattr(
        handwriting,
        "recognize_page",
        lambda page: handwriting.HandwritingResult("Old image text.", True),
    )
    assert (
        "Review handwriting"
        in upload(client, "notebook.tiff", original, handwritten="true").text
    )
    (database,) = [
        p
        for p in (tmp_path / "library.accounts").glob("*.db")
        if p.name != "accounts.db"
    ]
    with closing(get_connection(database)) as conn, conn:
        conn.execute("DELETE FROM handwriting_pages")
    assert (
        'href="/files/1/handwriting?queue=true"' not in client.get("/?module=DSA").text
    )
    assert (
        "An earlier import recorded some warnings"
        in client.get("/files/1/handwriting").text
    )
    rev = review_revision(client, 2)
    assert client.get("/files/1/pages/2").headers["content-type"] == "image/png"
    assert (
        client.get("/files/1/pages/1").content != client.get("/files/1/pages/2").content
    )

    def unavailable(_texts):
        raise RuntimeError("Model unavailable")

    with monkeypatch.context() as context:
        context.setattr(search, "_encode", unavailable)
        failed = post(
            client,
            "/files/1/handwriting",
            page_number=2,
            text="Draft kept here.",
            revision_token=rev,
        )
    assert failed.status_code == 503
    assert "Draft kept here." in failed.text
    assert (
        client.get("/files/1/pages/2?text_only=true").json()["text"]
        == "Old image text."
    )
    fixed = "Corrected image.\nKeeps formatting."
    result = post(
        client, "/files/1/handwriting", page_number=2, text=fixed, revision_token=rev
    )
    assert "Page 2 saved and ready to search." in result.text
    backup = client.get("/settings/backup").content
    post(client, "/logout")
    signup(client, "other student")
    assert client.get("/files/1/handwriting").status_code == 404
    assert client.get("/files/1/pages/2").status_code == 404

    restored = client.post(
        "/settings/restore",
        data={"csrf": client.cookies["ll_csrf"]},
        files={"backup": ("lecture-backup.zip", backup)},
    )
    assert restored.status_code == 200
    assert client.get("/files/1").content == original
    assert fixed in client.get("/files/1/handwriting?page_number=2").text
    assert client.get("/files/1/pages/2?text_only=true").json()["text"] == fixed


def test_handwriting_batch_keeps_uploading_after_a_page_decoder_fails(
    client, monkeypatch
):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")

    def photo(color):
        buffer = BytesIO()
        Image.new("RGB", (30, 30), color).save(buffer, format="PNG")
        return buffer.getvalue()

    photos = [photo(color) for color in ("white", "lightblue", "lightyellow")]
    outcomes = iter(("First handwritten notes.", None, "Last handwritten notes."))

    def recognize(_page):
        text = next(outcomes)
        if text is None:
            # The PDF importer has already marked this page as scanned.
            raise NotImplementedError("OCR model cannot read this page")
        return handwriting.HandwritingResult(text, False)

    monkeypatch.setattr(handwriting, "recognize_page", recognize)
    result = client.post(
        "/import",
        data={
            "csrf": client.cookies["ll_csrf"],
            "module": "DSA",
            "handwritten": "true",
        },
        files=[
            ("material", (f"Notes {number}.png", photo, "image/png"))
            for number, photo in enumerate(photos, 1)
        ],
    )

    assert result.status_code == 200
    assert "Attachment only" in result.text
    assert "Review handwriting for Notes 2" not in result.text
    for number, original in enumerate(photos, 1):
        assert client.get(f"/files/{number}").content == original
    assert client.get("/files/2/handwriting").status_code == 404
    for number, expected in (
        (1, "First handwritten notes."),
        (3, "Last handwritten notes."),
    ):
        assert client.get(f"/files/{number}/handwriting").status_code == 200
        assert (
            client.get(f"/files/{number}/pages/1?text_only=true").json()["text"]
            == expected
        )


def test_definition_cites_the_exact_ocr_lines_from_the_right_source(
    client, monkeypatch
):
    from lecturelens.services.answers import definition_from_passages

    question = "What is physical topology?"
    notes = [
        {"content": "Network topology includes several ways of connecting computers."},
        {
            "content": "- Physical topology → Physical arrangement of\ndevices & cables\n"
            "- Logical topology → How data flows between devices."
        },
    ]
    answer = definition_from_passages(question, notes)
    assert answer.claims == (
        (2, "Physical topology → Physical arrangement of devices & cables"),
    )
    assert definition_from_passages(question, notes[:1]) is None
    duplicate = {
        "content": "Physical topology → Physical arrangement of devices ki cables"
    }
    answer = definition_from_passages(
        question, [duplicate, notes[1]], reviewed_positions={2}
    )
    assert answer.claims[0][0] == 2

    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(
        client,
        "topology.txt",
        b"Physical topology is the physical arrangement of devices and cables. Logical topology describes how data flows.",
    )

    def unavailable(*args):
        pytest.fail("An explicit definition should not require the local model")

    monkeypatch.setattr(web, "generate_answer", unavailable)
    response = post(client, "/answer", module="DSA", question=question)
    assert response.status_code == 200
    answer = response.text.split('aria-label="Cited answer">', 1)[1].split(
        "</section>", 1
    )[0]
    assert (
        "Physical topology is the physical arrangement of devices and cables." in answer
    )
    assert "Logical topology" not in answer


def test_search_shows_only_the_answer_and_its_citation(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(
        client,
        "topology.txt",
        b"Physical topology is the physical arrangement of devices and cables. "
        b"Logical topology describes how data flows. This extra material is only a source passage.",
    )

    response = client.get("/search?module=DSA&question=what+is+physical+topology")
    assert response.status_code == 200
    answer = response.text.split('aria-label="Cited answer">', 1)[1].split(
        "</section>", 1
    )[0]
    assert (
        "Physical topology is the physical arrangement of devices and cables." in answer
    )
    assert "Logical topology" not in answer
    assert '<details class="answer-source">' in answer
    assert '<details id="matching-passages">' not in response.text
    assert "This extra material is only a source passage." not in response.text

    upload(
        client,
        "hardware.txt",
        b"A router has a battery compartment. A network switch connects neighboring devices.",
    )
    upload(
        client,
        "interfaces.txt",
        b"Router interfaces forward packets between networks. Other lecture content.",
    )
    matching = client.get(
        "/search", params={"module": "DSA", "question": "router interface"}
    )
    assert "Router interfaces forward packets between networks." in matching.text
    assert "A router has a battery compartment." not in matching.text
    assert "Other lecture content." not in matching.text
    unrelated = client.get(
        "/search", params={"module": "DSA", "question": "planetary topology"}
    )
    assert "The content is not available" in unrelated.text
    assert "Related keyword matches" in unrelated.text
    assert 'font-semibold">topology</h4>' in unrelated.text
    assert "This extra material is only a source passage." not in unrelated.text


def test_search_answers_both_parts_or_shows_scoped_keyword_excerpts(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(
        client,
        "overview.pdf",
        pdf_bytes("Linear search small arrays unsorted arrays. Search about sorting."),
    )
    upload(
        client,
        "details.pdf",
        pdf_bytes(
            "Linear Search Benefits: Array can be in any order. "
            "Disadvantages: It can be slow on a long list."
        ),
    )
    question = (
        "Can I use linear search on an unsorted array, and what is its main drawback?"
    )
    result = client.get("/search", params={"module": "DSA", "question": question})
    answer = result.text.split('aria-label="Cited answer">', 1)[1].split("</section>")[
        0
    ]
    assert "Array can be in any order" in answer
    assert "It can be slow on a long list." in answer
    assert answer.count('data-citation-url="/files/2/pages/1"') == 2
    paired_labels = client.get(
        "/search",
        params={
            "module": "DSA",
            "question": "What are the benefits and drawbacks of linear search?",
        },
    )
    assert "Array can be in any order" in paired_labels.text
    assert "It can be slow on a long list." in paired_labels.text
    assert 'aria-label="Cited answer"' in paired_labels.text

    limited = client.get(
        "/search", params={"module": "DSA", "question": question, "lecture": 1}
    )
    assert "The content is not available" in limited.text
    assert "Linear search small arrays unsorted arrays." in limited.text
    assert "Search about sorting." not in limited.text
    assert 'data-citation-url="/files/2/pages/1"' not in limited.text


def test_compound_answer_requires_compared_amount_and_correct_subject():
    from lecturelens.services.answers import compound_answer

    question = (
        "What ordering does binary search require, "
        "and how much of the remaining array does it discard per comparison?"
    )
    evidence = [
        {
            "content": "Linear search examines all elements. Sorting requires a sorted array."
        },
        {
            "content": "Binary Search Algorithm May only be used on a sorted array. "
            "Eliminates one half of the elements after each comparison."
        },
    ]
    answer = compound_answer(question, evidence)
    assert answer.claims == (
        (2, "May only be used on a sorted array"),
        (2, "Eliminates one half of the elements after each comparison"),
    )
    assert not compound_answer(question.replace("binary", "linear"), evidence).claims
    evidence[1]["content"] = evidence[1]["content"].replace(
        " after each comparison", ""
    )
    assert not compound_answer(question, evidence).claims
    assert not compound_answer(
        "What are the benefits and drawbacks of linear search?",
        [
            {
                "content": "Linear Search Benefits: easy to use Binary Search Disadvantages: requires sorted data."
            }
        ],
    ).claims

    definitions = [
        {"content": "Latency is the time to complete a transfer."},
        {"content": "Throughput is the amount transferred per second."},
    ]
    assert compound_answer(
        "What is latency, and what is throughput?", definitions
    ).claims == (
        (1, "Latency is the time to complete a transfer."),
        (2, "Throughput is the amount transferred per second."),
    )


def test_unanswered_question_shows_only_cited_keyword_matches(client, monkeypatch):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(
        client,
        "processor.pdf",
        pdf_bytes("The CPU executes instructions. This sentence is unrelated."),
    )
    upload(
        client,
        "design.pdf",
        pdf_bytes("Architecture specifies the computer's instruction set."),
    )
    upload(client, "unrelated.pdf", pdf_bytes("Spare parts are in stock."))
    params = {"module": "DSA", "question": "CPU Architecture parts?"}
    response = client.get("/search", params=params)
    assert response.status_code == 200
    assert re.search(
        r'<div[^>]+role="status">\s*<strong[^>]*>'
        r"The content is not available in the selected references\.</strong>\s*</div>",
        response.text,
    )
    assert "Related keyword matches" in response.text
    assert 'font-semibold">CPU</h4>' in response.text
    assert 'font-semibold">Architecture</h4>' in response.text
    assert ">parts</h4>" not in response.text
    assert 'data-citation-url="/files/1/pages/1"' in response.text
    assert 'data-citation-url="/files/2/pages/1"' in response.text
    assert "The CPU executes instructions." in response.text
    assert "This sentence is unrelated." not in response.text
    assert "Spare parts are in stock." not in response.text

    filtered = client.get("/search", params={**params, "lecture": 2})
    assert 'font-semibold">Architecture</h4>' in filtered.text
    assert "The CPU executes instructions." not in filtered.text
    assert 'data-citation-url="/files/1/pages/1"' not in filtered.text

    # The cited-answer route can still show keyword matches after semantic retrieval declines.
    monkeypatch.setattr(web, "search_passages", lambda *args, **kwargs: [])
    saved = post(client, "/answer", **params)
    assert "The content is not available" in saved.text
    assert 'font-semibold">CPU</h4>' in saved.text
    assert 'data-citation-url="/files/2/pages/1"' in saved.text

    upload(
        client,
        "storage.pdf",
        pdf_bytes("The benefits of local storage include faster access to files."),
    )
    benefits = client.get(
        "/search",
        params={
            "module": "DSA",
            "question": "What are the benefits of imaginary hardware?",
        },
    )
    assert "The content is not available" in benefits.text
    assert 'font-semibold">benefits</h4>' in benefits.text
    assert (
        "The benefits of local storage include faster access to files." in benefits.text
    )
    assert 'data-citation-url="/files/4/pages/1"' in benefits.text


def test_search_cites_paired_weights_and_keeps_grading_schemes_separate(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(
        client,
        "grading-a.pdf",
        pdf_bytes(
            "Course overview.", "Assessment grading: Assignment : 40% - Exam : 60%"
        ),
    )
    upload(client, "grading-b.pdf", pdf_bytes("Assignment : 25% - Exam : 75%"))
    question = "How much are the assignment and exam worth?"
    scope = {"module": "DSA", "question": question}
    result = client.get("/search", params={**scope, "lecture": 1})
    assert "Assignment: 40% · Exam: 60%" in result.text
    assert 'data-citation-url="/files/1/pages/2"' in result.text
    assert "The content is not available" in client.get("/search", params=scope).text
    unsupported = client.get(
        "/search",
        params={
            **scope,
            "question": "How much are the assignment and viva worth?",
            "lecture": 1,
        },
    )
    assert "The content is not available" in unsupported.text


def test_search_explains_the_read_increment_return_sequence_on_a_slide(client):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Removing an element"
    slide.placeholders[
        1
    ].text = "int dequeue() { int item = que.q[que.front]; que.front++; return item; }"
    buffer = BytesIO()
    deck.save(buffer)
    upload(client, "queue.pptx", buffer.getvalue())
    question = "After dequeue, which queue index moves and which item is returned?"
    result = client.get("/search", params={"module": "DSA", "question": question})
    assert "The front index advances by one (que.front++)." in result.text
    assert "The item at the previous index is returned (return item)." in result.text
    assert 'data-citation-url="/files/1/slides/1"' in result.text
    wrong_operation = client.get(
        "/search",
        params={"module": "DSA", "question": question.replace("dequeue", "enqueue")},
    )
    assert "The content is not available" in wrong_operation.text


def test_code_explanation_requires_returning_the_saved_item():
    from lecturelens.services.structured_answers import structured_claims

    question = "In popFront, which index advances and what value is returned?"
    code = "int popFront() { int saved = items[head]; head += 1; return saved; }"
    (claim,) = structured_claims(question, [{"content": code}])
    assert "head += 1" in claim[1]
    assert "return saved" in claim[1]
    assert not structured_claims(
        question, [{"content": code.replace("return saved", "return head")}]
    )
    assert not structured_claims(
        question, [{"content": code.replace("head += 1", "saved += 1")}]
    )
