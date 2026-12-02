# Artificial Intelligence & Machine Learning

## 1. LectureLens — Offline Semantic Lecture Search & Flashcard Generator

1. **Project name:** LectureLens
2. **Real-world problem:** Students accumulate dozens of 60-slide PDFs per module, making exact keyword search (Cmd+F) useless when you remember a *concept* rather than the lecturer's exact phrasing. Manually converting slides into revision cards is also slow.
3. **Proposed solution:** A privacy-first, offline-capable local web app that indexes lecture PDFs into semantic vector embeddings using Apple Silicon GPU acceleration (MPS), answers natural-language concept searches with exact slide citations, and exports generated Q&A decks directly to Anki.
4. **Core features:**

   - PDF slide & handout ingestion with page-number preservation.
   - Local semantic search across all modules using vector similarity.
   - Side-by-side slide snippet viewer with source file and page citation.
   - Rule/template + keyword-assisted flashcard drafting exported as `.apkg` Anki decks.

5. **Recommended technologies, frameworks, and libraries:** Python, PyMuPDF, sentence-transformers (all-MiniLM-L6-v2 with PyTorch mps), pysqlite3-binary + sqlite-vec, genanki, FastAPI, Jinja2, HTML/CSS.
6. **Difficulty level:** Intermediate
7. **Estimated development time:** 3–4 weeks
8. **Skills developed:** Vector embeddings, Apple Silicon MPS acceleration, embedded vector SQL (sqlite-vec), document chunking, local-first web architecture.
9. **GitHub portfolio value: 9.5 / 10**
10. **Potential future improvements:** Connect a local quantized LLM via Ollama or Apple's MLX for automated question synthesis; add OCR (tesseract) for scanned handwritten notes.
11. **Similar existing applications & differentiation:** *Anki*, *RemNote*, and cloud AI wrappers like *ChatPDF*. Unlike cloud tools, LectureLens runs **100% locally with zero API fees or data leakage**, indexes across *all* modules in SQLite, and exports native `.apkg` files directly via genanki.

## 2. Current implementation — machine learning and semantic search

LectureLens uses the pretrained **`sentence-transformers/all-MiniLM-L6-v2`** model to retrieve passages by meaning. The model runs locally. On the development Mac, PyTorch used Apple Silicon GPU acceleration through Metal Performance Shaders (MPS).

1. **Prepare the lecture.** For a PDF, PyMuPDF extracts text page by page. LectureLens splits each page into passages of up to 120 words and keeps the original page number. Tesseract OCR can recover text from image-only slides. For audio and video recordings, Whisper Base transcribes speech into timestamped segments.
2. **Index the passages.** On the first search in a module, MiniLM converts each passage into an *embedding*, a vector of 384 numbers that represents its meaning. LectureLens normalizes these vectors to unit length and stores them in SQLite using `sqlite-vec`. Subsequent searches reuse the saved vectors and index newly added passages.
3. **Rank passages for a question.** MiniLM encodes the question in the same way. LectureLens computes the Euclidean (L2) distance between the question vector and each passage vector in the selected module. Smaller distances rank first.
4. **Display the evidence.** Search returns the original passage text alongside its lecture title, filename, and source location so the student can check the result.

For example, the question “Which data structure is first in, first out?” retrieved “A queue serves elements in the order in which they arrived.” The model connected the two descriptions even though the passage did not use the phrase “first in, first out.”
