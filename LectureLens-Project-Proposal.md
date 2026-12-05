# Artificial Intelligence & Machine Learning

## 1. LectureLens — Original project proposal

**Updated 5 December 2026.** The development version supports batch imports, hybrid search across a private lecture library, in-app PDF and PowerPoint citation previews, and locally generated answers checked against the cited passages. Flashcard drafting and Anki export remain proposed study features.

1. **Project name:** LectureLens
2. **Real-world problem:** Students accumulate dozens of 60-slide PDFs per module, making exact keyword search (Cmd+F) useless when you remember a *concept* rather than the lecturer's exact phrasing. Manually converting slides into revision cards is also slow.
3. **Proposed solution:** A privacy-first, offline-capable local web app that indexes lecture PDFs into semantic vector embeddings using Apple Silicon GPU acceleration (MPS), answers natural-language concept searches with exact slide citations, and exports generated Q&A decks directly to Anki.
4. **Originally proposed features:**

   - PDF slide & handout ingestion with page-number preservation.
   - Local semantic search across all modules using vector similarity.
   - Side-by-side slide snippet viewer with source file and page citation.
   - Rule/template + keyword-assisted flashcard drafting exported as `.apkg` Anki decks.

5. **Recommended technologies, frameworks, and libraries:** Python, PyMuPDF, sentence-transformers (all-MiniLM-L6-v2 with PyTorch mps), pysqlite3-binary + sqlite-vec, genanki, FastAPI, Jinja2, HTML/CSS.
6. **Difficulty level:** Intermediate
7. **Estimated development time:** 3–4 weeks
8. **Skills developed:** Vector embeddings, Apple Silicon MPS acceleration, embedded vector SQL (sqlite-vec), document chunking, local-first web architecture.
9. **GitHub portfolio value: 9.5 / 10**
10. **Originally proposed improvements:** Local language models for practice-question generation and OCR for scanned notes. The current app uses Ollama for cited answers, Tesseract for printed text, and optional Microsoft TrOCR for handwriting.
11. **Related applications:** *Anki* and *RemNote* support study workflows, while *ChatPDF* offers document search. LectureLens focuses on searching a private lecture library on the student’s device and verifying the results against the cited page.

## 2. Current implementation — machine learning and semantic search

LectureLens runs its search models locally after download. **MiniLM** (`sentence-transformers/all-MiniLM-L6-v2`) is the default embedding model. **BGE Small** (`BAAI/bge-small-en-v1.5`) is available in Settings once cached.

1. **Prepare the lecture.** PyMuPDF extracts PDF text page by page. Tesseract can read printed scans, and optional Microsoft TrOCR handles horizontal, single-column handwriting. Whisper Base transcribes audio and video into timestamped segments. Short PowerPoint slides stay in one passage, and longer material is split while preserving source positions.
2. **Index the passages.** The lecture title and available slide heading give the models context. The app stores normalized 384-dimensional embeddings in SQLite with `sqlite-vec`. A background queue indexes new and replaced lectures, and SQLite FTS5 indexes text for keyword search.
3. **Rank matching evidence.** A small glossary adds relevant terms to some queries, such as “guard condition” for a UML question about square brackets. LectureLens combines vector similarity with BM25 keyword rankings using reciprocal rank fusion. A cached MiniLM cross-encoder reranks up to 20 candidates for the web search. Search shows **No confident match** when the available ranking model finds weak evidence.
4. **Display and check the evidence.** Results carry the module, lecture title, filename, and source position. **View source** shows the cited PDF page beside the passage on desktop and below it on smaller screens. **Open page** and **Open slide** open larger previews. LibreOffice renders PowerPoint slides where available, with extracted slide text as a fallback.
5. **Build a cited answer.** The optional Ollama workflow uses a local Qwen model by default. It selects short excerpts from the retrieved passages and displays them with citations only after confirming that the text appears in the cited source. The app flags excluded statements.

## 3. Current application

- **Private study library.** Students create a local account, add or remove modules, and organize uploaded files under named lectures.
- **Lecture imports.** Upload several files at once. Titles default to the filename without its extension and can be edited with **Rename**. The lecture cards show indexing progress. **Replace or run OCR** refreshes a lecture in place, and file hashes prevent duplicate uploads within a module. The PDF limit defaults to 100 pages and can be configured up to 1,000. Files without extractable text remain available as attachments.
- **Search workspace.** The module sidebar, central search panel, and lecture panel make it possible to move between questions and sources. Starter questions use the same semantic search as typed questions.
- **Interface and settings.** FastAPI serves Jinja templates styled with Tailwind CSS. The module heading uses the same Inter styling as **Ask your lectures**, and the navbar logo adapts to light and dark mode. Settings offers model selection and ZIP backup or restore for the signed-in library.
- **Account and upload safeguards.** Argon2id password hashing, request verification for form submissions, sign-in rate limits, and upload limits protect the local workspace.

## 4. Verification

- **Automated tests.** All **30** local tests passed. New coverage includes file replacement, backup restore, account password upgrades, answer citation checks, and repeatable evaluation.
- **Search validation.** In the two-question follow-up, the DSA slide ranked first with either OCR setting. The ITSA PDF page ranked first with OCR enabled and fell outside the top five with OCR disabled. Both scopes produced the same results. [Validation history](LectureLens-Next-Stages.md)
- **Manual checks.** The local Ollama workflow returned a verified passage. Handwriting recognition was exercised on a sample scan. Keyboard navigation and contrast were checked on selected controls.
- **Project checks.** A GitHub Actions workflow and one-command setup script are configured in the development version.

## 5. Optional extensions

The original study features remain open, including editable flashcards, Anki export, quizzes, and spaced repetition. Text highlighting, bookmarks, and other workspace improvements are listed in the [feature roadmap](LectureLens-Future-Functionalities.md).
