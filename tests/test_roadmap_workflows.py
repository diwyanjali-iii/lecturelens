import sqlite3
from contextlib import closing
from io import BytesIO
from zipfile import ZipFile

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lecturelens import accounts, web
from lecturelens.db.connection import get_connection
from lecturelens.services import handwriting, search
from lecturelens.services.answers import verify_claims
from lecturelens.services.evaluate import evaluate, markdown
from lecturelens.services.index_queue import process_one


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
        handwriting, "recognize_page", lambda page: "Queue \ufffd notes"
    )
    result = post(client, "/files/1/replace", handwritten="true")
    assert result.status_code == 200
    assert "1 OCR page needs review" in result.text
    assert client.get("/files/1").content == data
    result = client.get("/search?module=DSA&question=Queue")
    assert "Queue notes" in result.text
    assert 'data-citation-url="/files/1/pages/1"' in result.text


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


def test_verified_answer_renders_only_support_from_the_selected_scope(
    client, monkeypatch
):
    signup(client)
    post(client, "/modules", code="DSA", name="Algorithms")
    upload(client, "queues.txt", b"A queue serves the oldest entry first.")

    def answer(_question, hits):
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
    result = post(client, "/answer", **fields)
    assert "Cited answer" in result.text
    assert "Unverified claims were omitted (2)." in result.text
    assert "Invented explanation" not in result.text
    assert 'href="#hit-1"' in result.text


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
