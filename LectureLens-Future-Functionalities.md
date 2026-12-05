# LectureLens — Suggested Future Functionalities

**Prepared 4 December 2026 · Updated 5 December 2026**

Struck-through items are implemented in the development version. Open items and follow-up validation remain readable below.

The 4 December baseline identified three retrieval problems.

- PowerPoint ranking put the expected slide **first for 3 of 6** questions and in the **top 5 for 5 of 6**.
- The UML "guard" slide fell outside the top 5 until the question used the word "guard" (vocabulary mismatch).
- In the OCR experiment, cleaning the text of pages 13 and 17 did **not** make page 13 rank first. The earlier ranking still favoured a less relevant page after OCR cleanup.

---

## 1. Improve retrieval quality (highest priority)

### 1.1 ~~Hybrid search (vector + keyword)~~

Search combines `sqlite-vec` with SQLite **FTS5** and **BM25** keyword ranking. **Reciprocal Rank Fusion (RRF)** merges the two ranked lists.

```python
def rrf(rank_lists, k=60):
    """Merge several ranked lists of passage IDs into one."""
    scores = {}
    for ranks in rank_lists:                 # e.g. [vector_ids, fts_ids]
        for pos, pid in enumerate(ranks, start=1):
            scores[pid] = scores.get(pid, 0) + 1 / (k + pos)
    return sorted(scores, key=scores.get, reverse=True)
```

**Acceptance test:** the UML guard question (original phrasing) reaches the top 5.

### 1.2 ~~Cross-encoder reranking~~

The web workspace rescores up to 20 results from hybrid search with `cross-encoder/ms-marco-MiniLM-L-6-v2`. The model reads the question and passage together.

**Acceptance test:** Recall@1 improves on the DSA searching questions.

### 1.3 ~~Context-aware chunking~~

- ~~Add available slide headings and lecture titles to the text used by the search models.~~
- ~~Keep short PowerPoint slides together and carry their headings into longer passages.~~

### 1.4 Query expansion and better embeddings

- ~~Add glossary expansion, including “condition in square brackets” → “guard condition”.~~
- ~~Make BGE Small available alongside MiniLM in Settings.~~ Both models gave the same ranks in the two-question follow-up.
- Run both models on the full lecture question set to compare ranking and confidence thresholds.

### 1.5 ~~“No confident match” threshold~~

Show a message instead of weak results when the best distance (or reranker score) is below a confidence cutoff.

---

## 2. ~~Repeatable evaluation harness~~

The evaluation script accepts a JSON manifest with questions or a separate CSV question list. It reports Recall@1, Recall@5, and MRR@5 as a Markdown table, with JSON output for repeat comparisons. [Validation results](LectureLens-Next-Stages.md#repeatable-evaluation--5-december-2026)

- **Input:** a file (CSV/JSON) of `question → expected (file, page/slide)`.
- **Metrics:**
  - **Recall@5:** is the expected citation in the top 5?
  - **MRR** (Mean Reciprocal Rank): average of `1 / rank` of the expected citation.
- **Modes:** within a module and across **All modules**; OCR on and off.
- **Output:** a results table you can paste into the docs, with before/after numbers per experiment.

```python
def evaluate(cases, search, k=5):
    hits, rr = 0, 0.0
    for q, expected in cases:
        results = search(q)[:k]
        ranks = [i for i, r in enumerate(results, 1) if r.citation == expected]
        if ranks:
            hits += 1
            rr += 1 / ranks[0]
    n = len(cases)
    return {"recall@k": hits / n, "mrr": rr / n}
```

**Why it matters:** it lets you measure every other change, and it is a strong portfolio item.

---

## 3. Study features (from the original proposal)

| Feature | Description | Acceptance test |
| --- | --- | --- |
| Flashcard drafting and review (Stage 4) | Draft editable Q&A from definitions, keywords, and labelled facts. Keep the source citation; student chooses which cards to save. | Generate drafts from a sample lecture, edit one answer, save it, verify against the cited passage. |
| Anki export (Stage 5) | Export reviewed cards as `.apkg` using `genanki`, with lecture and source location on the answer side. | Import into Anki; check card count, fronts, backs, citations. |
| Multiple-choice quiz mode | Generate questions from a lecture and show the answer's source slide. | Every question links to a verified citation. |
| Lecture summary and key-terms glossary | Per-lecture summary with a citation on each term. | Each glossary term opens its cited page. |
| Built-in spaced repetition | Implement the **SM-2** algorithm so Anki is optional. | Review scheduling matches SM-2 reference intervals. |

---

## 4. ~~Answer layer with citations (RAG)~~

1. ~~Retrieve the highest-ranked passages.~~
2. ~~Use local Ollama to select short, cited excerpts.~~
3. ~~Check that each excerpt appears in its cited passage. Flag excluded statements.~~

---

## 5. Workspace and usability

- **Highlight matching text** on the previewed page using PyMuPDF bounding boxes.
- **Filters** by lecture, file type, or date.
- **Bookmarks and personal notes** attached to a cited page or slide.
- **Search history** and saved searches.
- **Related slides** links from any result.
- **Copy citation** (e.g. "ITSA – CPU Architecture, p. 9").
- **Jump to timestamp** for Whisper-transcribed audio/video, using stored timestamps.

---

## 6. Ingestion robustness

- ~~Background indexing queue with progress on the lecture cards.~~
- ~~Re-index through **Replace or run OCR** and skip duplicate uploads by file hash.~~
- ~~Flag image-only and low-text OCR pages, offer OCR, and remove stray control characters.~~
- ~~Add optional handwriting recognition for horizontal, single-column notes.~~ Tested on a sample scan. A benchmark with representative handwritten notes remains open.
- ~~Make the PDF page limit configurable.~~ The default is 100 pages and the maximum is 1,000.

---

## 7. Engineering and security

- ~~Add Argon2id passwords, CSRF protection, login rate limiting, and filename, size, and batch limits for uploads.~~ Files with unsupported or unreadable content can be retained as attachments.
- ~~Export and restore the signed-in library using a ZIP backup.~~
- ~~Configure GitHub Actions to run lint, tests, and the public sample citation evaluation on pushes and pull requests.~~
- ~~Add one-command setup and a model switcher in Settings.~~
- ~~Check keyboard navigation and contrast in both themes on the updated controls.~~ A full workspace accessibility review remains open.

---

## Remaining work

| Priority | Work |
| --- | --- |
| 1 | Repeat the ranking comparison on the full set of real PowerPoint and PDF questions. Compare MiniLM and BGE Small using the same questions. |
| 2 | Develop editable flashcards and Anki export if the study-card workflow is restored. |
| 3 | Add matching-text highlights, filters, bookmarks, and the other workspace features in section 5. |
| 4 | Test handwriting recognition on representative notes and extend the accessibility review across the workspace. |

## Metrics to track

| Metric | 4 December baseline | 5 December follow-up |
| --- | --- | --- |
| PowerPoint Recall@1 | 3 of 6 | Binary-search slide ranked first in the two-question follow-up |
| PowerPoint Recall@5 | 5 of 6 | Binary-search slide reached the top five in both scopes |
| ITSA PDF Recall@1 | 4 of 5 | OCR question ranked first with OCR enabled |
| ITSA OCR question (page 13) | Rank 2 with OCR, outside top five with OCR disabled | Rank 1 with OCR, outside top five with OCR disabled |
| Local automated tests passing | 20 | 30 |

The two-question follow-up uses a smaller library. See the [validation record](LectureLens-Next-Stages.md) for the exact citations and the comparison conditions.
