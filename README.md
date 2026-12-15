# 📚 LectureLens

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-local%20web%20app-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-FTS5%20%2B%20sqlite--vec-003B57?logo=sqlite&logoColor=white)
![macOS](https://img.shields.io/badge/macOS-tested%20on%20Apple%20Silicon-22272E?logo=apple&logoColor=white)

**Find an answer in your lectures and open the source it came from.**

LectureLens is a local study workspace for lecture slides, PDFs, handwritten notes, and recordings. Organize material by module, search with a question, and verify a result against the original page, slide, or timestamp. Uploaded files and the search index stay on your computer.

---

## Contents

1. [Implementation matrix](#implementation-matrix)
2. [System architecture](#system-architecture)
3. [Core features](#core-features)
4. [Technology stack](#technology-stack)
5. [Library data model](#library-data-model)
6. [Getting started](#getting-started)
7. [Demo walkthrough](#demo-walkthrough)
8. [Verification](#verification)
9. [Project walkthrough questions](#project-walkthrough-questions)
10. [Optional setup and troubleshooting](#optional-setup-and-troubleshooting)

## Implementation matrix

| Capability | LectureLens implementation | Where to look |
| --- | --- | --- |
| Local accounts and modules | Each account manages its own library, with profile details and a module sidebar. | [Account storage](src/lecturelens/accounts.py) · [Web routes](src/lecturelens/web.py) |
| Batch import and indexing | Import multiple files together, skip duplicates within a module, and track indexing on each lecture card. | [File extraction](src/lecturelens/services/lecture_files.py) · [Index queue](src/lecturelens/services/index_queue.py) |
| Cited search | Find a short answer or see separate, cited excerpts for matching words. Filter by module, lecture, file type, and upload date. | [Search](src/lecturelens/services/search.py) · [Answer excerpts](src/lecturelens/services/answers.py) |
| Handwriting OCR and review | Read image-only pages and slides, order aligned table cells by row, and correct OCR text beside the original. | [OCR](src/lecturelens/services/handwriting.py) · [Reading order](src/lecturelens/services/handwriting_layout.py) · [Review](src/lecturelens/services/handwriting_review.py) |
| In-app document viewer | Open an upload from its lecture card, move through pages or slides, read available text, or download the original. | [Document viewer](src/lecturelens/templates/document_viewer.html) |
| Study workspace and backup | Keep bookmarks, notes, and saved searches. Export or restore a ZIP with the uploaded files and saved study records. | [Study records](src/lecturelens/services/workspace.py) · [Backup and restore](src/lecturelens/services/backup.py) |

## System architecture

```mermaid
flowchart TD
    Browser["Browser · library, search, and document viewer"]
    App["FastAPI · accounts, uploads, search, and previews"]
    Extract["Extract embedded text, run OCR, or transcribe audio"]
    Index["Create passages with page, slide, or time references"]
    Store[("Per-account SQLite · originals, passages, and study records")]
    Keyword["FTS5 keyword search · answers and related excerpts"]
    Semantic["sqlite-vec · related sources and hybrid retrieval"]
    Preview["Original page, slide, or recording preview"]

    Browser --> App
    App -->|Upload| Extract
    Extract --> Index --> Store
    App -->|Search| Keyword
    Store --> Keyword
    Store --> Semantic
    Keyword -->|Cited result| Browser
    Semantic -->|Related sources| Browser
    App -->|Open source| Preview
    Store --> Preview --> Browser
```

1. **Read the source.** Extract embedded text from PDFs and PowerPoint decks. Image-only pages and slides can go through OCR. Recording transcripts include playback timestamps.
2. **Build the index.** Store short passages with their source location. SQLite FTS5 indexes text, and the background worker builds embeddings for semantic retrieval.
3. **Return evidence.** The main Search box matches words in the selected references. Direct answers and related excerpts include links to their sources.

## Core features

### Search and verify

Ask within one module or select **All modules**. Expand a citation to open the source. If the selected material lacks a direct answer, LectureLens shows an unavailable notice and places matching excerpts under their own keyword headings.

### Open documents and review handwriting

Choose **Open document** on a lecture card and browse with **Previous**, **Next**, or the page or slide number field. **Download original** retrieves the uploaded file. PowerPoint visual rendering uses LibreOffice when available, with extracted text available as a fallback when the slide has readable text.

Choose **Review handwriting** to compare the scan with editable OCR text. Saving a correction updates search for that page or slide and keeps its original citation. **Needs review** identifies pages that may need a closer look.

### Organize study material

Use **Bookmark or note** to keep a source for later. **My study space** collects your bookmarks, notes, and saved searches. **Settings** includes model selection and library backup and restore.

## Technology stack

| Layer | Tools |
| --- | --- |
| Web application | Python 3.12, FastAPI, Uvicorn |
| Interface | Jinja2, Tailwind CSS, browser JavaScript |
| Local storage and retrieval | SQLite, FTS5, sqlite-vec |
| Semantic retrieval | MiniLM, optional BGE Small, optional cross-encoder reranking |
| Documents and previews | PyMuPDF, python-pptx, LibreOffice for visual PPTX rendering |
| OCR and recordings | Apple Vision, TrOCR, Tesseract, Faster Whisper |
| Development checks | uv, pytest, Ruff, GitHub Actions |

## Library data model

Account and session records live in a separate account database. Each library database keeps the uploaded originals, source locations, extracted text, search indexes, and study records.

```mermaid
erDiagram
    MODULES ||--o{ DOCUMENTS : contains
    DOCUMENTS ||--|| MATERIALS : stores
    DOCUMENTS ||--o{ CHUNKS : splits_into
    DOCUMENTS ||--o{ HANDWRITING_PAGES : reviews
    DOCUMENTS ||--o{ STUDY_NOTES : annotates
    CHUNKS ||--o| VEC_CHUNKS : embeds
```

`chunks.page_number` records the cited position. It can refer to a PDF page, PowerPoint slide, sheet, or recording segment. Recording times are stored separately in `media_timestamps`. [Database schema](src/lecturelens/db/connection.py) · [Workspace tables](src/lecturelens/services/workspace.py)

## Getting started

The setup below was tested on Apple Silicon macOS. You need access to the repository and an internet connection for the initial package and model downloads.

```bash
git clone https://github.com/diwyanjali-iii/lecturelens.git
cd lecturelens
./scripts/setup
```

Open [LectureLens on your computer](http://127.0.0.1:8765/) and choose **Create an account**.

After setup, double-click **Open LectureLens.command** in Finder. The launcher starts LectureLens in the background when needed and opens it in your default browser. You can close the launcher's Terminal window after the site opens. If startup fails, see the error shown by the launcher and the logs in `~/Library/Logs/LectureLens/`.

To run it in the foreground instead, use this command from the project folder.

```bash
uv run --locked python -m lecturelens.web
```

The setup script can bootstrap uv when it is missing. See [Optional setup and troubleshooting](#optional-setup-and-troubleshooting) for manual installation, OCR language data, and additional models.

## Demo walkthrough

1. Create a module named **Algorithms** with code `CS101`.
2. Save `A queue removes items in the order they arrived.` in a plain-text file named `queues.txt`.
3. Upload the file and ask **What is a queue?** Expand the citation to verify the answer.
4. Upload a PDF or PowerPoint deck. On its lecture card, choose **Open document** and navigate to a different page or slide.
5. Import a scan with handwriting OCR enabled. Select **Review handwriting**, correct a line, save it, and search for the corrected wording.

## Verification

| Check | Recorded result |
| --- | --- |
| Automated suite | 78 tests passed. Ruff reported no issues. |
| Cited search | In a 32-question evaluation, complete answers with correct citations rose from 9 to 14 of 21 answerable questions. All 11 unsupported questions were marked unavailable. |
| Gridless handwritten tables | On six controlled layouts assembled from annotated GNHK handwriting, word error fell from 80.0% to 42.3% with Apple Vision and from 76.9% to 53.8% with TrOCR. |
| OCR processing and review warnings | Total warm extraction time was 2.59 → 2.60 s with Apple Vision and 6.24 → 5.95 s with TrOCR. Both engines flagged all six layouts before and after. |
| Viewer | Brave checks covered PDF page navigation and the PowerPoint text fallback, including a narrow-screen layout check. |

```bash
uv run --locked ruff check src tests
uv run --locked pytest -q
uv run --locked python -m lecturelens.services.evaluate --demo
```

See the [automated check workflow](.github/workflows/checks.yml) and the [GNHK handwriting dataset](https://github.com/GoodNotes/GNHK-dataset).

## Project walkthrough questions

### How can someone verify an answer?

Each result carries a citation that opens the original page, slide, or recording at the relevant position.

### When does OCR run?

LectureLens reads embedded text directly. When handwriting OCR is enabled, it can recognize image-only pages and slides. Printed-text OCR is available separately.

### What changes when someone corrects OCR text?

LectureLens updates the searchable passages and embeddings for the corrected page or slide. The original upload and source location stay available.

### What runs locally?

The web server, account libraries, search index, and recognition models run on your computer. Initial setup downloads the dependencies and models.

## Optional setup and troubleshooting

<details>
<summary>Manual setup and PyCharm</summary>

Run the following from the repository folder with uv installed. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv python install 3.12
uv sync --locked --python 3.12
uv run --locked python -c 'from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")'
uv run --locked python -m lecturelens.web
```

In PyCharm, open the repository folder and select `.venv/bin/python` as the interpreter. To restart automatically when Python source changes, launch Uvicorn in reload mode.

```bash
uv run --locked python -m uvicorn lecturelens.web:create_app --factory --app-dir src --reload --reload-dir src --port 8765
```

</details>

<details>
<summary>OCR, PowerPoint previews, and recordings</summary>

- **PowerPoint previews.** Install LibreOffice for full slide rendering. [LibreOffice downloads](https://www.libreoffice.org/download/download-libreoffice/)
- **Handwriting OCR.** Apple Vision uses the macOS Command Line Tools. To cache the TrOCR fallback, run the following.

  ```bash
  uv run --locked python -c 'from lecturelens.services.handwriting import MODEL; from huggingface_hub import snapshot_download; snapshot_download(MODEL, allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"])'
  ```

- **Printed scans.** Install the English Tesseract language data. In the upload form, turn off **Read handwriting on image-only pages and slides** and select **Use printed-text OCR if handwriting OCR is off**.

  ```bash
  mkdir -p "$HOME/.local/share/lecturelens/tessdata"
  curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata \
    -o "$HOME/.local/share/lecturelens/tessdata/eng.traineddata"
  ```

  If you use `TESSDATA_PREFIX`, point it to the directory containing `eng.traineddata`.

- **Recordings.** Cache Whisper Base once before importing audio or video.

  ```bash
  uv run --locked python -c 'from faster_whisper import WhisperModel; WhisperModel("base", device="cpu", compute_type="int8")'
  ```

</details>

<details>
<summary>Embedding models and custom evaluation</summary>

To use BGE Small for semantic retrieval, cache it and select it in **Settings** or launch with `LECTURELENS_EMBEDDING_MODEL=bge` before saving a preference. Changing models rebuilds the vector index the next time LectureLens needs it.

```bash
uv run --locked python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("BAAI/bge-small-en-v1.5")'
```

Run the evaluation on your own manifest or compare it with a previous run.

```bash
uv run --locked python -m lecturelens.services.evaluate cases.json --ocr both --json-out current.json
uv run --locked python -m lecturelens.services.evaluate cases.json --baseline current.json
```

Use paths relative to the manifest. For CSV cases, use `--cases questions.csv` with `module,file,position,question` columns.

```json
{
  "sources": [{"module": "DSA", "path": "notes/queues.pdf"}],
  "cases": [{"module": "DSA", "file": "queues.pdf", "position": 3, "question": "How does a FIFO queue remove items?"}]
}
```

</details>

- **Port 8765 is in use.** If LectureLens is already running, open the [local app](http://127.0.0.1:8765/).
- **An embedding model is missing.** Cache it while online under the same macOS account used to run LectureLens.
- **SQLite extension fails to load.** Recreate the environment with uv’s managed Python 3.12 and the locked dependencies.
- **A PDF exceeds the page limit.** Set `LECTURELENS_PDF_PAGE_LIMIT` when launching the app. The default is 100 pages and the maximum is 1,000.
