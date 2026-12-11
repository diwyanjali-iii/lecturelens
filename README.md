# LectureLens

LectureLens is a local study app that searches your lecture materials and cites the sources it finds. Create an account on your computer, organize lectures into modules, and ask a question within one module or across your library. Open cited PDF pages and PowerPoint slides directly from search results.

## Quick start on macOS

From an existing checkout, run `./scripts/setup` to sync Python packages, cache the search models, and start LectureLens. If uv is unavailable, the script bootstraps it with Python 3 and pip. The first run needs an internet connection.


These steps were tested on an Apple Silicon Mac with Python 3.12. Run each command block in **Terminal**. The first setup needs internet access for the tools, dependencies and model. Once those are cached, the app can run locally.

### 1. Install the tools

Run `git --version`. If macOS prompts you to install its developer tools, complete the installation before continuing. LectureLens uses **uv** to install Python and manage the project's packages. Check whether it is installed with `uv --version`. If the command is missing, use the [official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/), then reopen Terminal.

### 2. Download the project and create its environment

```bash
git clone https://github.com/diwyanjali-iii/lecturelens.git
cd lecturelens
uv python install 3.12
uv sync --locked --python 3.12
```

If you already cloned this project, open Terminal in the folder containing `pyproject.toml` and run the last two commands. For a private repository, GitHub Desktop can clone it after you sign in with an account that has access.

The sync command creates a folder called `.venv` with the exact package versions from `uv.lock`. The remaining commands use that environment through `uv run`.

### 3. Cache the search models once

```bash
uv run python -c 'from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")'
```

The main **Search** box uses keyword matches. Related sources use embeddings, with MiniLM as the default. The search evaluation combines embeddings and keyword matches and can rerank results with the cross-encoder. The models run locally after setup.

To compare BGE embeddings, cache the alternative model and start the app with `LECTURELENS_EMBEDDING_MODEL=bge`:

```bash
uv run python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("BAAI/bge-small-en-v1.5")'
LECTURELENS_EMBEDDING_MODEL=bge uv run python -m lecturelens.web
```

Switching embedding models rebuilds the vector index the next time LectureLens needs it.

### 4. Launch LectureLens

```bash
uv run python -m lecturelens.web
```

Keep Terminal open and visit [the local LectureLens app](http://127.0.0.1:8765/) in Brave or another browser. Choose **Create an account** on your first visit. This account belongs to your local installation. Press **Control+C** in Terminal to stop the app. To use it again, return to the project folder and repeat the launch command.

### 5. Try a first search

1. Create a plain-text file named `queues.txt` containing the sentence “A queue removes items in the order they arrived.”
2. In LectureLens, add a module named **Algorithms** with the code **CS101**.
3. Select the module, open **Upload lectures**, attach the file, and choose **Import files**. You can select multiple files at once. Each title comes from its filename without the extension. Use **Rename** on a lecture card to change its title.
4. Ask **What is a queue?** Look for the saved sentence and its source file in the result. To search more than one module, select **All modules**. Expand a PDF or PowerPoint citation to open the cited page or slide.

## Optional setup for PowerPoint, images, and recordings

**PowerPoint slides.** Install LibreOffice for full visual previews of cited PPTX slides. LectureLens looks for the macOS application or the `soffice` command. If neither is available, the preview can show extracted text or display an image-only slide with a single embedded image. [LibreOffice downloads](https://www.libreoffice.org/download/download-libreoffice/)

**Printed-text OCR.** To read printed text in scans, install the English Tesseract language data. On macOS, run the following commands.

```bash
mkdir -p "$HOME/.local/share/lecturelens/tessdata"
curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata \
  -o "$HOME/.local/share/lecturelens/tessdata/eng.traineddata"
```

When importing a print scan, turn off **Read handwriting on image-only pages and slides** and select **Use printed-text OCR if handwriting OCR is off**. If you already use `TESSDATA_PREFIX`, it should point to the directory containing `eng.traineddata`.

**Audio and video:** Cache the Whisper Base speech model before importing recordings:

```bash
uv run python -c 'from faster_whisper import WhisperModel; WhisperModel("base", device="cpu", compute_type="int8")'
```

PDF imports support up to 100 pages per file. LectureLens also extracts text from common documents, slide decks and spreadsheets. Files without extractable content are kept as downloadable attachments.

## Answers, importing, and backups

- **Search** shows a short, cited answer when the selected references support one. When the answer is unavailable, each matching keyword can have its own card with a short cited excerpt. Expand a citation to open the source, copy the citation, or download the file.
- **Upload lectures** reads the source files and queues embeddings in the background. Progress appears on the lecture cards. **Replace or run OCR** can re-index a lecture from a replacement file or run OCR on its existing scan, preserving the lecture title.
- LectureLens reads embedded text directly from PDF pages and PPTX slides. Handwriting OCR is enabled by default for image-only pages, image-only slides with embedded pictures, and standalone images. On macOS with the Command Line Tools installed, handwriting OCR uses Apple Vision locally. LectureLens falls back to TrOCR when Vision is unavailable or finds no usable lines. To use the TrOCR fallback, cache the model once.

  ```bash
  uv run python -c 'from lecturelens.services.handwriting import MODEL; from huggingface_hub import snapshot_download; snapshot_download(MODEL, allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"])'
  ```

- **Review handwriting** shows the source beside editable OCR text. Saving updates search for that page or slide and preserves the original upload and citation.
- Set `LECTURELENS_PDF_PAGE_LIMIT` when launching the app to change the 100-page default, up to 1,000 pages.
- **Settings** switches between cached embedding models. Use **Download backup** to save a ZIP with your modules, original files and indexed passages. **Restore backup** merges it into the signed-in library and skips duplicates by file hash.

## Evaluate search quality

Run a small sample evaluation, or supply your own manifest. The evaluator creates a disposable library, measures exact citations within the module and across all modules, and prints a Markdown table. OCR applies to scanned PDF pages.

```bash
uv run python -m lecturelens.services.evaluate --demo
uv run python -m lecturelens.services.evaluate cases.json --ocr both --json-out current.json
uv run python -m lecturelens.services.evaluate cases.json --baseline current.json
```

Use paths relative to the manifest. CSV cases are also accepted with `--cases questions.csv` and columns `module,file,position,question`.

```json
{
  "sources": [{"module": "DSA", "path": "notes/queues.pdf"}],
  "cases": [{"module": "DSA", "file": "queues.pdf", "position": 3, "question": "How does a FIFO queue remove items?"}]
}
```

## Study workspace

- Open **Filters** below the question box to narrow search by lecture, file type, or upload date. **Save search** keeps the question, module, and filters together.
- Use **Bookmark or note** on a PDF page or PowerPoint slide. Open **My study space** to revisit your notes, bookmarks, saved searches, and 30 most recent distinct searches. Clearing history keeps saved searches.
- **View source**, **Open page**, and **Open slide** highlight matching text when the preview can locate it. **Related slides** finds similar slides and PDF pages in the same module. **Copy citation** copies the lecture and source location.
- Choose **Play from** on a transcription result to open the recording at its cited time. Older recordings use their original minute-and-second markers. Playback also depends on the browser's support for the recording's media format.
- Library backups include notes, bookmarks, saved searches, and recording timestamps. Recent search history stays in the account.

## Working in PyCharm

Open the cloned project folder. In PyCharm's Python interpreter settings, select the existing interpreter at `.venv/bin/python`. Run this from the project root in PyCharm’s Terminal to restart the server automatically when Python files change.

```bash
uv run python -m uvicorn lecturelens.web:create_app --factory --app-dir src --reload --reload-dir src --port 8765
```

Open [LectureLens](http://127.0.0.1:8765/) in your browser. Saving edits to `src/lecturelens/templates/study.html` or `theme.css` refreshes the browser preview automatically. After saving Python changes, refresh the browser to see the restarted app.

## Tests and troubleshooting

```bash
uv run pytest -q
```

- **Address already in use:** An app is using port 8765. If LectureLens is already running, open its local browser address.
- **Search model missing:** Run step 3 while online under the same macOS account you use to start the app.
- **SQLite extension error:** Repeat step 2 with uv's managed Python 3.12. LectureLens loads the sqlite-vec extension.
