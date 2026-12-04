# LectureLens

LectureLens is a local study app for searching lecture materials by meaning. Create an account on your computer, organize lectures into modules, then ask a question to retrieve passages with their source filenames and locations. Search within one module or across your entire library. Open cited PDF pages and PowerPoint slides directly from search results.

## Quick start on macOS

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

### 3. Cache the search model once

```bash
uv run python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")'
```

Wait for the command to finish. The app loads MiniLM from this computer's model cache when you search.

### 4. Launch LectureLens

```bash
uv run python -m lecturelens.web
```

Keep Terminal open and visit [the local LectureLens app](http://127.0.0.1:8765/) in Brave or another browser. Choose **Create an account** on your first visit. This account belongs to your local installation. Press **Control+C** in Terminal to stop the app. To use it again, return to the project folder and repeat the launch command.

### 5. Try a first search

1. Create a plain-text file named `queues.txt` containing the sentence “A queue removes items in the order they arrived.”
2. In LectureLens, add a module named **Algorithms** with the code **CS101**.
3. Select the module, open **Upload lectures**, attach the file, and choose **Import files**. You can select multiple files at once. Each title comes from its filename without the extension. Use **Rename** on a lecture card to change its title.
4. Ask **Which data structure is first in, first out?** Look for the saved sentence and its source file in the result. To search more than one module, select **All modules**. Choose **Open page** on a PDF result or **Open slide** on a PowerPoint result to see its cited location.

## Optional setup for PowerPoint, images, and recordings

**PowerPoint slides:** Install [LibreOffice](https://www.libreoffice.org/download/download-libreoffice/) for a visual preview of cited PPTX slides. LectureLens looks for the macOS application or the `soffice` command. When rendering is unavailable, **Open slide** shows the cited slide's extracted text.

**English OCR:** To read text in images and image-only PDF slides, install the English Tesseract language data. On macOS:

```bash
mkdir -p "$HOME/.local/share/lecturelens/tessdata"
curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata \
  -o "$HOME/.local/share/lecturelens/tessdata/eng.traineddata"
```

Select **Read image-only PDF pages** when importing a scanned PDF. If you already use `TESSDATA_PREFIX`, it should point to the directory containing `eng.traineddata`.

**Audio and video:** Cache the Whisper Base speech model before importing recordings:

```bash
uv run python -c 'from faster_whisper import WhisperModel; WhisperModel("base", device="cpu", compute_type="int8")'
```

PDF imports support up to 100 pages per file. LectureLens also extracts text from common documents, slide decks and spreadsheets. Files without extractable content are kept as downloadable attachments.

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
