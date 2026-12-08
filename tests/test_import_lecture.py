# Tests the PDF import command with temporary libraries and generated PDFs.

from contextlib import closing

import pymupdf
import pytest

from lecturelens.db.connection import get_connection
from lecturelens.services.import_lecture import main


def test_import_command_creates_module_and_reuses_document(tmp_path, capsys):
    pdf = tmp_path / "Lecture one.pdf"
    database = tmp_path / "library.db"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Queues store items in arrival order.")
        doc.save(pdf)

    args = [str(database), "CS101", str(pdf)]
    main([*args, "--module-name", "Algorithms"])
    main(args)
    assert "Lecture one.pdf | Pages: 1 | Passages: 1" in capsys.readouterr().out
    with closing(get_connection(database)) as conn:
        assert conn.execute("SELECT name FROM modules").fetchone()[0] == "Algorithms"
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1


# A failed PDF import should leave no newly created module behind.
def test_invalid_pdf_leaves_no_new_module(tmp_path):
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"")
    database = tmp_path / "library.db"
    with pytest.raises(SystemExit) as failure:
        main([str(database), "CS101", str(pdf)])
    assert failure.value.code == 1
    with closing(get_connection(database)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM modules").fetchone()[0] == 0
